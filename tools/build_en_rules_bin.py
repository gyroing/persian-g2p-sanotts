#!/usr/bin/env python3
"""Build en_rules.bin from en_rules.json (pure Python stdlib, zero external deps).
Supports both:
  - ERUL v2 (CMU-Flite style 26-letter CART LTS JSON)
  - ERUL v1 (legacy initials/suffixes/multigraphs JSON)
"""
import argparse
import json
import struct
from pathlib import Path

VALID_EN_IPA = set("abdefhijklmnoopqrstuvwxzæðŋɑɔəɛɝɡɪɫɹʃʊʌʒˈˌθː ")


def validate_ipa(sec: str, key: str, val: str) -> None:
    bad = [ch for ch in val if ch not in VALID_EN_IPA]
    if bad:
        raise ValueError(f"Invalid IPA char(s) {bad!r} in [{sec}] {key!r}: {val!r}")


def pack_erul_v2(obj: dict, out_path: Path) -> None:
    roots = [int(x) for x in obj["roots"]]
    nodes = obj["nodes"]
    syms = [str(s) for s in obj["syms"]]
    if len(roots) != 26:
        raise ValueError(f"Expected 26 tree roots, got {len(roots)}")

    pool = bytearray()
    sym_offs = []
    for s in syms:
        sym_offs.append(len(pool))
        pool.extend(s.replace("\x00", "").encode("utf-8") + b"\x00")

    hdr = struct.pack("<4s5I", b"ERUL", 2, 26, len(nodes), len(syms), len(pool))
    roots_tbl = struct.pack("<26I", *roots)
    nodes_tbl = bytearray()
    for feat, val, yi, ni in nodes:
        nodes_tbl.extend(struct.pack("<BBHH", int(feat), int(val), int(yi), int(ni)))
    syms_tbl = struct.pack(f"<{len(sym_offs)}I", *sym_offs)

    blob = hdr + roots_tbl + nodes_tbl + syms_tbl + pool
    out_path.write_bytes(blob)
    print(f"OK: {out_path} ({len(blob)/1024:.1f} KB) | ERUL v2 (CART LTS) | trees=26 nodes={len(nodes)} syms={len(syms)}")


def pack_erul_v1(obj: dict, out_path: Path) -> None:
    def parse_list(name: str):
        out = []
        for item in (obj.get(name) or []):
            en = str(item.get("en", "")).strip().lower()
            ipa = str(item.get("ipa", "")).strip()
            if en and ipa:
                validate_ipa(name, en, ipa)
                out.append((en, ipa))
        out.sort(key=lambda x: (-len(x[0]), x[0]))
        return out

    inits = parse_list("initials")
    sufs = parse_list("suffixes")
    mgs = parse_list("multigraphs")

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

    def pack_pairs(pairs):
        tbl = bytearray()
        for k, v in pairs:
            tbl.extend(struct.pack("<II", intern(k), intern(v)))
        return tbl

    init_tbl = pack_pairs(inits)
    suf_tbl = pack_pairs(sufs)
    mg_tbl = pack_pairs(mgs)
    hdr = struct.pack("<4s5I", b"ERUL", 1, len(inits), len(sufs), len(mgs), len(pool))
    blob = hdr + init_tbl + suf_tbl + mg_tbl + pool
    out_path.write_bytes(blob)
    print(f"OK: {out_path} ({len(blob)/1024:.1f} KB) | ERUL v1 | init={len(inits)} suf={len(sufs)} mg={len(mgs)}")


def pack_en_rules(in_path: Path, out_path: Path) -> None:
    obj = json.loads(in_path.read_text(encoding="utf-8"))
    if obj.get("version") == 2 and "nodes" in obj and "roots" in obj:
        pack_erul_v2(obj, out_path)
    else:
        pack_erul_v1(obj, out_path)


def main() -> None:
    p = argparse.ArgumentParser(description="Build en_rules.bin (ERUL v1/v2) from en_rules.json")
    p.add_argument("--in", dest="inp", type=Path, default=Path("en_rules.json"))
    p.add_argument("--out", type=Path, default=Path("en_rules.bin"))
    a = p.parse_args()
    pack_en_rules(a.inp, a.out)


if __name__ == "__main__":
    main()
