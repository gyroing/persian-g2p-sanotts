#!/usr/bin/env python3
import argparse
import json
import struct
from pathlib import Path

VALID_EN_IPA = set("abdefhijklmnoopqrstuvwxzæðŋɑɔəɛɝɡɪɫɹʃʊʌʒˈˌθː ")

# EHOM v2 pos_tag codes (per reading)
EN_POS_SEM  = 0
EN_POS_NOUN = 1
EN_POS_VERB = 2
EN_POS_ADJ  = 3
EN_POS_PAST = 4
EN_POS_CAP  = 5

EN_HFLAG_CAP_PREF = 0x01

CAP_PROPER_KEYS = {
    "polish", "august", "job", "mobile", "reading", "bologna", "celtic",
    "nice", "lima", "tanger", "rodeo", "ravel", "nestle", "her", "jesus",
    "hades", "ares", "herb", "gene", "mark", "frank", "bill", "pat", "sue",
}


def validate_ipa(key: str, val: str) -> None:
    bad = [ch for ch in val if ch not in VALID_EN_IPA]
    if bad:
        raise ValueError(f"Invalid IPA char(s) {bad!r} in homograph {key!r}: {val!r}")


def infer_pos_tag(key: str, label: str, cue_id: int, all_labels: list[str]) -> int:
    lb = (label or "").strip().lower()
    if key in CAP_PROPER_KEYS and any(
        w in lb for w in ("ethnicity", "language", "month", "biblical", "city", "sports team", "given name", "composer", "nestl")
    ):
        return EN_POS_CAP
    if lb in ("past tense", "past tense verb", "vbn", "dive"):
        return EN_POS_PAST
    if lb in ("v", "verb", "present tense verb"):
        return EN_POS_VERB
    if lb in ("adj", "adjective", "old"):
        return EN_POS_ADJ
    if lb in ("n", "noun", "adjective-noun", "bird / river"):
        return EN_POS_NOUN
    if lb == "noun-verb" and any(x in ("past tense", "past tense verb", "vbn") for x in all_labels):
        return EN_POS_NOUN
    if lb == "other":
        # Contrasts with 'v' or 'n' or 'adj'
        if "v" in all_labels or "verb" in all_labels:
            if key.endswith("ed"):
                return EN_POS_ADJ
            return EN_POS_NOUN
        if "adj" in all_labels:
            return EN_POS_NOUN
        if "n" in all_labels:
            return EN_POS_ADJ
    if cue_id in (0, 78, 79):
        return EN_POS_NOUN
    if cue_id in (1, 77):
        return EN_POS_VERB
    if cue_id in (2, 80):
        return EN_POS_ADJ
    if cue_id in (3, 81):
        return EN_POS_PAST
    return EN_POS_SEM


def pack_en_homograph(in_path: Path, out_path: Path) -> None:
    obj = json.loads(in_path.read_text(encoding="utf-8"))
    cues_sorted = sorted(obj.get("cues") or [], key=lambda c: int(c["id"]))
    for idx, c in enumerate(cues_sorted):
        if int(c["id"]) != idx:
            raise ValueError(f"Non-contiguous cue ID at {idx}: {c['id']}")

    pool, pool_map = bytearray(), {}

    def intern(s: str) -> int:
        b = s.replace("\x00", "").encode("utf-8")
        if b in pool_map:
            return pool_map[b]
        off = len(pool)
        pool.extend(b)
        pool.append(0)
        pool_map[b] = off
        return off

    cue_tbl = bytearray()
    for c in cues_sorted:
        cue_tbl.extend(struct.pack("<I", intern(str(c.get("text", "")).strip().lower())))

    entries_sorted = sorted(obj.get("entries") or [], key=lambda e: str(e["key"]).strip().lower().encode("utf-8"))
    ent_tbl = bytearray()
    for e in entries_sorted:
        key = str(e["key"]).strip().lower()
        reads = e.get("r") or []
        n_read = min(len(reads), 3)
        default_r = int(e.get("default_r", 0))
        if default_r >= n_read:
            default_r = 0
        ipas = [0, 0, 0]
        cids = [0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF]
        ptags = [0, 0, 0]
        all_labels = [str(r.get("label", "")).strip().lower() for r in reads[:n_read]]
        for j in range(n_read):
            ipa = str(reads[j].get("ipa", "")).strip()
            validate_ipa(key, ipa)
            ipas[j] = intern(ipa)
            cids[j] = int(reads[j].get("cue_id", 0xFFFFFFFF))
            ptags[j] = infer_pos_tag(key, str(reads[j].get("label", "")), cids[j], all_labels)
        flags = EN_HFLAG_CAP_PREF if EN_POS_CAP in ptags else 0
        # EHOM v2 entry: 36 bytes = <IHHIIIIII4B
        ent_tbl.extend(struct.pack(
            "<IHHIIIIII4B",
            intern(key), n_read, default_r,
            ipas[0], cids[0], ipas[1], cids[1], ipas[2], cids[2],
            ptags[0], ptags[1], ptags[2], flags,
        ))

    hdr = struct.pack("<4s4I", b"EHOM", 2, len(entries_sorted), len(cues_sorted), len(pool))
    blob = hdr + ent_tbl + cue_tbl + pool
    out_path.write_bytes(blob)
    print(f"OK: {out_path} ({len(blob)/1024:.1f} KB) | EHOM v2 | entries={len(entries_sorted)} cues={len(cues_sorted)}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--in", dest="inp", type=Path, default=Path("en_homograph_bundle.json"))
    p.add_argument("--out", type=Path, default=Path("en_homograph.bin"))
    a = p.parse_args()
    pack_en_homograph(a.inp, a.out)


if __name__ == "__main__":
    main()
