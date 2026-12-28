#!/usr/bin/env python3
"""Build homograph.bin (FHOM v3: directional prev/next/strong cues + Bloom filter)
from homograph_bundle.json (backward-compatible with homograph_editor-v4.html JSON).
"""
import argparse
import json
import struct
from pathlib import Path

NO_CUE = 0xFFFF


def fnv1a_32(data: bytes) -> int:
    h = 2166136261
    for b in data:
        h ^= b
        h = (h * 16777619) & 0xFFFFFFFF
    return h


def normalize_fa_cue_text(text: str) -> str:
    """Normalize cue tokens identically to fa_hm_clean_token() in fa_g2p.h."""
    if not text:
        return ""
    s = text.replace("\u0627\u064b", "\u0627").replace("\u064b", "\u0627")
    s = s.replace("\u200c", "")
    out_chars = []
    for ch in s:
        o = ord(ch)
        if 0x064B <= o <= 0x0652:
            continue
        if o in (0x0623, 0x0625):
            out_chars.append("\u0627")
        elif o == 0x0624:
            out_chars.append("\u0648")
        elif o == 0x0629:
            out_chars.append("\u0647")
        elif o == 0x0621:
            continue
        else:
            out_chars.append(ch)
    cleaned = "".join(out_chars)
    seen = set()
    toks = []
    for tok in cleaned.split():
        if tok not in seen:
            seen.add(tok)
            toks.append(tok)
    return " ".join(toks)


def normalize_cue_id(raw_id: object) -> str:
    if raw_id is None:
        raise ValueError("Cue item is missing 'id'.")
    s = str(raw_id).strip()
    if not s:
        raise ValueError("Cue item has empty 'id'.")
    return s


def parse_cues(raw_cues: object) -> tuple[list[str], dict[str, int]]:
    cue_texts: list[str] = []
    id_to_idx: dict[str, int] = {}

    if isinstance(raw_cues, dict):
        for k, v in raw_cues.items():
            cid = normalize_cue_id(k)
            if cid in id_to_idx:
                raise ValueError(f"Duplicate cue id: {cid}")
            txt = "" if v is None else (str(v.get("text", "")) if isinstance(v, dict) else str(v))
            id_to_idx[cid] = len(cue_texts)
            cue_texts.append(txt)
        return cue_texts, id_to_idx

    if not isinstance(raw_cues, list):
        raise ValueError("'cues' must be a list or dict.")

    for idx, item in enumerate(raw_cues):
        if isinstance(item, dict):
            cid = normalize_cue_id(item.get("id"))
            if cid in id_to_idx:
                raise ValueError(f"Duplicate cue id: {cid}")
            txt = "" if item.get("text") is None else str(item.get("text"))
            id_to_idx[cid] = len(cue_texts)
            cue_texts.append(txt)
        else:
            cid = str(idx)
            if cid in id_to_idx:
                raise ValueError(f"Duplicate cue id: {cid}")
            txt = "" if item is None else str(item)
            id_to_idx[cid] = len(cue_texts)
            cue_texts.append(txt)

    return cue_texts, id_to_idx


def resolve_cue_ref(ref: object, id_to_idx: dict[str, int], context: str) -> int:
    if ref is None:
        return NO_CUE
    key = str(ref).strip()
    if key == "":
        return NO_CUE
    if key not in id_to_idx:
        raise ValueError(f"Unresolved cue reference '{key}' in {context}")
    return id_to_idx[key]


def resolve_opt_cue_ref(ref: object, id_to_idx: dict[str, int], context: str) -> int:
    if ref is None or str(ref).strip() == "":
        return NO_CUE
    return resolve_cue_ref(ref, id_to_idx, context)


def pack_homograph(bundle_path: Path, out_path: Path) -> None:
    bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
    if not isinstance(bundle, dict):
        raise ValueError(f"{bundle_path}: expected a JSON object")

    cue_texts, id_to_idx = parse_cues(bundle.get("cues") or [])
    entries = bundle.get("entries") or []
    lexicon = bundle.get("lexicon") or {}

    sorted_entries = sorted(entries, key=lambda e: str(e["key"]).encode("utf-8"))

    pool = bytearray()
    pool_map: dict[bytes, int] = {}

    def intern(s: str) -> int:
        b = s.replace("\x00", "").encode("utf-8") + b"\x00"
        off = pool_map.get(b)
        if off is not None:
            return off
        off = len(pool)
        pool.extend(b)
        pool_map[b] = off
        return off

    cues_tbl = bytearray()
    for txt in cue_texts:
        cues_tbl.extend(struct.pack("<I", intern(normalize_fa_cue_text(txt))))

    dedup_map = {}
    for e in sorted_entries:
        raw_k = str(e["key"])
        if any(p in raw_k for p in ("،", ",", ".", "؛", ";", "!", "؟", "?")):
            raise ValueError(f"Homograph entry key contains punctuation: {raw_k!r}")
        clean_k = raw_k.replace("\u200c", "")
        if clean_k not in dedup_map or "\u200c" not in raw_k:
            dedup_map[clean_k] = (clean_k, e)
    final_entries = sorted(dedup_map.values(), key=lambda x: x[0].encode("utf-8"))

    bloom = bytearray(512)
    for clean_k, _ in final_entries:
        hv = fnv1a_32(clean_k.encode("utf-8"))
        b1 = hv & 4095
        b2 = ((hv >> 12) ^ (hv >> 24)) & 4095
        bloom[b1 >> 3] |= (1 << (b1 & 7))
        bloom[b2 >> 3] |= (1 << (b2 & 7))

    # FHOM v3 entry: 60 bytes = 36B v2 prefix + prev_cues[4] + next_cues[4] + strong_cues[4]
    entries_tbl = bytearray()
    dir_cnt = 0
    for ekey, e in final_entries:
        k_off = intern(ekey)
        r_list = e.get("r") or []
        r_offs, r_cues, p_cues, n_cues, s_cues = [], [], [], [], []
        has_dir = False
        for idx in range(4):
            if idx < len(r_list):
                item = r_list[idx]
                ipa_val = item.get("ipa")
                if ipa_val is None:
                    r_offs.append(0xFFFFFFFF)
                    r_cues.append(NO_CUE)
                    p_cues.append(NO_CUE)
                    n_cues.append(NO_CUE)
                    s_cues.append(NO_CUE)
                else:
                    r_offs.append(intern(str(ipa_val)))
                    raw_ref = item["cue_id"] if "cue_id" in item else item.get("cue_ref")
                    rc = resolve_cue_ref(raw_ref, id_to_idx, f"entry '{ekey}' r[{idx}]")
                    pc = resolve_opt_cue_ref(item.get("prev_cue_id"), id_to_idx, f"entry '{ekey}' r[{idx}].prev")
                    nc = resolve_opt_cue_ref(item.get("next_cue_id"), id_to_idx, f"entry '{ekey}' r[{idx}].next")
                    sc = resolve_opt_cue_ref(item.get("strong_cue_id"), id_to_idx, f"entry '{ekey}' r[{idx}].strong")
                    # Guard against accidental cue_id=0 ('ابر') leak into unrelated entries
                    if ekey != "ابر" and (rc == 0 or pc == 0 or nc == 0 or sc == 0):
                        raise ValueError(f"Accidental cue_id=0 ('ابر') reference in entry '{ekey}' r[{idx}]")
                    r_cues.append(rc)
                    if pc != NO_CUE or nc != NO_CUE or sc != NO_CUE:
                        has_dir = True
                    p_cues.append(pc)
                    n_cues.append(nc)
                    s_cues.append(sc)
            else:
                r_offs.append(0xFFFFFFFF)
                r_cues.append(NO_CUE)
                p_cues.append(NO_CUE)
                n_cues.append(NO_CUE)
                s_cues.append(NO_CUE)
        if has_dir:
            dir_cnt += 1

        entries_tbl.extend(struct.pack(
            "<IBBBB4I4HI4H4H4H",
            k_off,
            int(e.get("rule_id", 0)) & 0xFF,
            int(e.get("n_read", len(r_list))) & 0xFF,
            int(e.get("default_r", 255)) & 0xFF,
            int(e.get("verb_mask", 0)) & 0xFF,
            r_offs[0], r_offs[1], r_offs[2], r_offs[3],
            r_cues[0], r_cues[1], r_cues[2], r_cues[3],
            0,
            p_cues[0], p_cues[1], p_cues[2], p_cues[3],
            n_cues[0], n_cues[1], n_cues[2], n_cues[3],
            s_cues[0], s_cues[1], s_cues[2], s_cues[3],
        ))

    lex_records = []
    for k, v in lexicon.items():
        ks = str(k)
        if isinstance(v, list):
            lex_records.append((ks, normalize_fa_cue_text(" ".join(str(x) for x in v)), 0))
        elif ks.startswith("cue_id_"):
            resolved_idx = resolve_cue_ref(v, id_to_idx, f"lexicon '{ks}'")
            lex_records.append((ks, str(resolved_idx), 2))
        elif isinstance(v, bool) or isinstance(v, int):
            lex_records.append((ks, str(int(v)), 2))
        else:
            lex_records.append((ks, normalize_fa_cue_text(str(v)), 1))
    lex_records.sort(key=lambda x: x[0].encode("utf-8"))

    lex_tbl = bytearray()
    for name, val_s, kind in lex_records:
        lex_tbl.extend(struct.pack("<III", intern(name), intern(val_s), kind))

    hdr_size = 40
    cues_off = hdr_size
    entries_off = cues_off + len(cues_tbl)
    lex_off = entries_off + len(entries_tbl)
    bloom_off = lex_off + len(lex_tbl)
    pool_off = bloom_off + len(bloom)

    hdr = struct.pack(
        "<4s9I", b"FHOM", 3, len(cue_texts), len(final_entries), len(lex_records),
        cues_off, entries_off, lex_off, bloom_off, pool_off,
    )
    blob = hdr + cues_tbl + entries_tbl + lex_tbl + bloom + pool
    out_path.write_bytes(blob)
    print(
        f"OK: {out_path} ({len(blob) / 1024:.1f} KB) | FHOM v3 | "
        f"cues={len(cue_texts)} entries={len(final_entries)} dir_entries={dir_cnt} lex={len(lex_records)}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Build homograph.bin (FHOM v3) from homograph_bundle.json")
    parser.add_argument("--in", dest="inp", type=Path, default=Path("homograph_bundle.json"))
    parser.add_argument("--out", type=Path, default=Path("homograph.bin"))
    args = parser.parse_args()
    pack_homograph(args.inp, args.out)


if __name__ == "__main__":
    main()
