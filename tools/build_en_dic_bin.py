#!/usr/bin/env python3
import argparse, json, struct
from pathlib import Path

VALID_EN_IPA = set("abdefhijklmnoopqrstuvwxzæðŋɑɔəɛɝɡɪɫɹʃʊʌʒˈˌθː ")

def validate_ipa(section: str, key: str, val: str) -> None:
    bad = [ch for ch in val if ch not in VALID_EN_IPA]
    if bad:
        raise ValueError(f"Invalid IPA char(s) {bad!r} in [{section}] {key!r}: {val!r}")

def pack_en_dic(in_path: Path, out_path: Path, homograph_path: Path | None) -> None:
    obj = json.loads(in_path.read_text(encoding="utf-8"))
    exact_map, lower_map = {}, {}
    abb_cnt = 0
    for k, v in (obj.get("abb") or {}).items():
        ks, vs = str(k).strip(), str(v).strip()
        if ks and vs:
            validate_ipa("abb", ks, vs); exact_map[ks] = vs; abb_cnt += 1
    for k, v in (obj.get("exact") or {}).items():
        ks, vs = str(k).strip(), str(v).strip()
        if ks and vs:
            validate_ipa("exact", ks, vs); exact_map[ks] = vs
    for k, v in (obj.get("lower") or {}).items():
        ks, vs = str(k).strip().lower(), str(v).strip()
        if ks and vs:
            validate_ipa("lower", ks, vs); lower_map[ks] = vs
    if homograph_path is None:
        for cand in (in_path.parent / "en_homograph_bundle.json", Path("en_homograph_bundle.json")):
            if cand.exists() and cand.resolve() != in_path.resolve():
                homograph_path = cand; break
    bg_cnt = 0
    if homograph_path and homograph_path.exists():
        hb = json.loads(homograph_path.read_text(encoding="utf-8"))
        for k, v in (hb.get("bigrams") or {}).items():
            ks, vs = str(k).strip().lower(), str(v).strip()
            if ks and vs:
                validate_ipa("bigrams", ks, vs); lower_map[ks] = vs; bg_cnt += 1

    pool, pool_map = bytearray(), {}
    def intern(s: str) -> int:
        b = s.replace("\x00", "").encode("utf-8")
        if b in pool_map: return pool_map[b]
        off = len(pool); pool.extend(b); pool.append(0); pool_map[b] = off; return off

    ex_s = sorted(((k.encode("utf-8"), k, v) for k, v in exact_map.items()), key=lambda x: x[0])
    lo_s = sorted(((k.encode("utf-8"), k, v) for k, v in lower_map.items()), key=lambda x: x[0])
    ex_tbl = bytearray()
    for _, k, v in ex_s: ex_tbl.extend(struct.pack("<II", intern(k), intern(v)))
    lo_tbl = bytearray()
    for _, k, v in lo_s: lo_tbl.extend(struct.pack("<II", intern(k), intern(v)))
    header = struct.pack("<4sIIII", b"LDIC", 1, len(ex_s), len(lo_s), len(pool))
    blob = header + ex_tbl + lo_tbl + pool
    out_path.write_bytes(blob)
    print(f"OK: {out_path} ({len(blob)/1024:.1f} KB) | LDIC v1 | abb={abb_cnt} exact={len(ex_s)} lower={len(lo_s)} bigrams={bg_cnt}")

def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--in", dest="inp", type=Path, default=Path("en_dic.json"))
    p.add_argument("--homograph", type=Path, default=None)
    p.add_argument("--out", type=Path, default=Path("en_dic.bin"))
    a = p.parse_args()
    pack_en_dic(a.inp, a.out, a.homograph)

if __name__ == "__main__":
    main()
