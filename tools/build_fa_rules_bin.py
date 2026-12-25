#!/usr/bin/env python3
import argparse
import json
import struct
from pathlib import Path


def pack_g2p_rules(rules_path: Path, out_path: Path) -> None:
    cfg = json.loads(rules_path.read_text(encoding="utf-8"))
    if not isinstance(cfg, dict):
        raise ValueError(f"{rules_path}: expected a JSON object")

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

    def pack_str_offs(items: list[str]) -> bytearray:
        ba = bytearray()
        for it in items:
            ba.extend(struct.pack("<I", intern(it)))
        return ba

    comp_prefs = [str(x) for x in (cfg.get("compound_prefixes") or []) if str(x)]
    zwnj_prefs = [str(x) for x in (cfg.get("zwnj_vav_prefixes") or []) if str(x)]
    zwnj_sufs  = [str(x) for x in (cfg.get("zwnj_vav_suffix_prefixes") or []) if str(x)]
    nom_clit   = [str(x) for x in (cfg.get("nominal_clitics") or []) if str(x)]
    roman_ctx  = [str(x) for x in (cfg.get("roman_context_words") or []) if str(x)]
    post_rep   = cfg.get("post_ipa_replacements") or []
    pre_rep    = cfg.get("pre_replacements") or []
    currencies = cfg.get("currencies") or []
    ye_cfg     = cfg.get("ye_clitic") or {}

    sym_cfg    = cfg.get("symbols") or {}
    sym_items  = []
    for item in (sym_cfg.get("map") or []):
        ch = str(item["char"])
        if len(ch) != 1:
            raise ValueError(f"symbols.map char must be single codepoint: {ch!r}")
        sym_items.append((ord(ch), str(item["text"])))
    sym_items.sort(key=lambda x: x[0])

    lat_cfg    = cfg.get("latin_rules") or {}
    lat_multi  = [(str(x["en"]), str(x["fa"])) for x in (lat_cfg.get("multigraphs") or [])]
    lat_single = [(ord(str(x["ch"])), str(x["fa"])) for x in (lat_cfg.get("singles") or [])]
    lat_suf    = [(str(x["en"]), str(x["fa"])) for x in (lat_cfg.get("suffixes") or [])]

    clitics_raw = cfg.get("attached_clitics") or []
    clitics_sorted = sorted(((str(c["suf"]).encode("utf-8"), c) for c in clitics_raw), key=lambda x: x[0])

    # Build flat key-value table for all number words, ordinals, latin tokens, letter names, special words
    kv: dict[str, str] = {}
    nw = cfg.get("number_words") or {}
    for k, v in nw.items():
        if isinstance(v, str):
            kv[f"num.{k}"] = v
    for i, w in enumerate(nw.get("ones") or []):     kv[f"num.ones.{i}"]     = str(w)
    for i, w in enumerate(nw.get("teens") or []):    kv[f"num.teens.{i}"]    = str(w)
    for i, w in enumerate(nw.get("tens") or []):     kv[f"num.tens.{i}"]     = str(w)
    for i, w in enumerate(nw.get("hundreds") or []): kv[f"num.hundreds.{i}"] = str(w)
    for i, w in enumerate(nw.get("scales") or []):   kv[f"num.scale.{i}"]    = str(w)
    for i, w in enumerate(nw.get("frac_units") or []): kv[f"num.frac.{i}"]   = str(w)
    for i, w in enumerate(nw.get("months_jalali") or []):    kv[f"num.m_fa.{i}"] = str(w)
    for i, w in enumerate(nw.get("months_gregorian") or []): kv[f"num.m_en.{i}"] = str(w)

    ord_cfg = nw.get("ordinal") or {}
    for k, v in ord_cfg.items():
        kv[f"ord.{k}"] = str(v)

    for k, v in sym_cfg.items():
        if isinstance(v, str):
            kv[f"sym.{k}"] = v

    for i, w in enumerate(lat_cfg.get("letter_names") or []):
        kv[f"lat.letter.{i}"] = str(w)
    for k, v in (lat_cfg.get("tokens") or {}).items():
        kv[f"lat.tok.{k}"] = str(v)

    sp = cfg.get("special_words") or {}
    for k, v in sp.items():
        if isinstance(v, list):
            kv[f"sp.{k}"] = " ".join(str(x) for x in v)
        else:
            kv[f"sp.{k}"] = str(v)

    kv_sorted = sorted(kv.items(), key=lambda x: x[0].encode("utf-8"))

    comp_tbl = pack_str_offs(comp_prefs)
    zpre_tbl = pack_str_offs(zwnj_prefs)
    zsuf_tbl = pack_str_offs(zwnj_sufs)
    nom_tbl  = pack_str_offs(nom_clit)
    rom_tbl  = pack_str_offs(roman_ctx)

    cl_tbl = bytearray()
    for _, c in clitics_sorted:
        cl_tbl.extend(struct.pack(
            "<5IB3x",
            intern(str(c["suf"])),
            intern(str(c["cons"])),
            intern(str(c["a"])),
            intern(str(c["ui"])),
            intern(str(c["sh"])),
            int(c.get("stress_mode", 0)) & 0xFF,
        ))

    post_tbl = bytearray()
    for item in post_rep:
        post_tbl.extend(struct.pack("<II", intern(str(item["from"])), intern(str(item["to"]))))

    pre_tbl = bytearray()
    for item in pre_rep:
        pre_tbl.extend(struct.pack("<II", intern(str(item["from"])), intern(str(item["to"]))))

    curr_tbl = bytearray()
    for item in currencies:
        curr_tbl.extend(struct.pack("<II", intern(str(item["sym"])), intern(str(item["text"]))))

    sym_tbl = bytearray()
    for cp, txt in sym_items:
        sym_tbl.extend(struct.pack("<II", cp, intern(txt)))

    lat_m_tbl = bytearray()
    for en_s, fa_s in lat_multi:
        lat_m_tbl.extend(struct.pack("<II", intern(en_s), intern(fa_s)))

    lat_s_tbl = bytearray()
    for ch_code, fa_s in lat_single:
        lat_s_tbl.extend(struct.pack("<II", ch_code, intern(fa_s)))

    lat_suf_tbl = bytearray()
    for en_s, fa_s in lat_suf:
        lat_suf_tbl.extend(struct.pack("<II", intern(en_s), intern(fa_s)))

    kv_tbl = bytearray()
    for k, v in kv_sorted:
        kv_tbl.extend(struct.pack("<II", intern(k), intern(v)))

    ye_tbl = struct.pack(
        "<5IB3x",
        intern(str(ye_cfg.get("cons", "i\u02D0"))),
        intern(str(ye_cfg.get("vowel_a", "je"))),
        intern(str(ye_cfg.get("vowel_ui_ye", "i\u02D0"))),
        intern(str(ye_cfg.get("vowel_ui_other", "je"))),
        intern(str(ye_cfg.get("silent_h", "je"))),
        int(ye_cfg.get("stress_mode", 0)) & 0xFF,
    )

    # Header: 128 bytes (<4s31I)
    hdr_size    = 128
    comp_off    = hdr_size
    zpre_off    = comp_off + len(comp_tbl)
    zsuf_off    = zpre_off + len(zpre_tbl)
    nom_off     = zsuf_off + len(zsuf_tbl)
    rom_off     = nom_off + len(nom_tbl)
    cl_off      = rom_off + len(rom_tbl)
    post_off    = cl_off + len(cl_tbl)
    pre_off     = post_off + len(post_tbl)
    curr_off    = pre_off + len(pre_tbl)
    sym_off     = curr_off + len(curr_tbl)
    lat_m_off   = sym_off + len(sym_tbl)
    lat_s_off   = lat_m_off + len(lat_m_tbl)
    lat_suf_off = lat_s_off + len(lat_s_tbl)
    kv_off      = lat_suf_off + len(lat_suf_tbl)
    ye_off      = kv_off + len(kv_tbl)
    pool_off    = ye_off + len(ye_tbl)

    hdr = struct.pack(
        "<4s31I",
        b"FG2P", 2,
        len(comp_prefs), len(zwnj_prefs), len(zwnj_sufs), len(nom_clit), len(roman_ctx),
        len(clitics_sorted), len(post_rep), len(pre_rep), len(currencies),
        len(sym_items), len(lat_multi), len(lat_single), len(lat_suf), len(kv_sorted),
        comp_off, zpre_off, zsuf_off, nom_off, rom_off,
        cl_off, post_off, pre_off, curr_off,
        sym_off, lat_m_off, lat_s_off, lat_suf_off, kv_off, ye_off, pool_off,
    )

    blob = (
        hdr + comp_tbl + zpre_tbl + zsuf_tbl + nom_tbl + rom_tbl +
        cl_tbl + post_tbl + pre_tbl + curr_tbl + sym_tbl +
        lat_m_tbl + lat_s_tbl + lat_suf_tbl + kv_tbl + ye_tbl + pool
    )
    out_path.write_bytes(blob)
    print(
        f"OK: {out_path} ({len(blob) / 1024:.1f} KB) | "
        f"clitics={len(clitics_sorted)} pre={len(pre_rep)} sym={len(sym_items)} kv={len(kv_sorted)}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Build fa_rules.bin (FG2P v2) from data/fa_rules.json")
    parser.add_argument("--in", dest="inp", type=Path, default=Path("data/fa_rules.json"))
    parser.add_argument("--out", type=Path, default=Path("dbmo/fa_rules.bin"))
    args = parser.parse_args()
    pack_g2p_rules(args.inp, args.out)


if __name__ == "__main__":
    main()
