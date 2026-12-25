#!/usr/bin/env python3
import argparse
import json
import struct
from pathlib import Path


def load_json(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a JSON object")
    return data


def pack_dic(dic_path: Path, out_path: Path, homograph_path: Path | None) -> None:
    raw = load_json(dic_path)
    words: dict[str, str] = {
        str(k): ("" if v is None else str(v))
        for k, v in raw.items()
        if isinstance(v, (str, type(None)))
    }

    bg_added = 0
    bg_updated = 0
    if homograph_path is not None:
        if not homograph_path.exists():
            raise FileNotFoundError(f"Homograph bundle not found: {homograph_path}")
    else:
        for cand in (dic_path.parent / "homograph_bundle.json", Path("homograph_bundle.json")):
            if cand.exists() and cand.resolve() != dic_path.resolve():
                homograph_path = cand
                break

    ent_added = 0
    if homograph_path and homograph_path.exists():
        hb = load_json(homograph_path)
        bigrams = hb.get("bigrams")
        if isinstance(bigrams, dict):
            for k, v in bigrams.items():
                ks = str(k)
                vs = "" if v is None else str(v)
                if ks in words:
                    bg_updated += 1
                else:
                    bg_added += 1
                words[ks] = vs
            print(f"Merged bigrams from {homograph_path}: +{bg_added} new, {bg_updated} override")

        # هر مدخل هوموگراف باید در جدول واژه‌ها باشد؛ وگرنه واج‌نویس هرگز به resolver نمی‌رسد
        # و واژه با G2P پشتیبان (که هیچ‌یک از قرائت‌های جدول نیست) تلفظ می‌شود.
        # قرائت پیش‌فرض (default_r یا r[0]) به‌عنوان مقدار اولیه درج می‌شود و resolver آن را بازنویسی می‌کند.
        for e in hb.get("entries") or []:
            key = str(e.get("key", ""))
            if not key or key in words:
                continue
            reads = e.get("r") or []
            idx = e.get("default_r", 255)
            if not (isinstance(idx, int) and 0 <= idx < len(reads)):
                idx = 0
            ipa = reads[idx].get("ipa") if idx < len(reads) else None
            if ipa:
                words[key] = str(ipa)
                ent_added += 1
        print(f"Homograph entries added to dictionary (were missing): {ent_added}")

    pool = bytearray()
    pool_map: dict[bytes, int] = {}

    def intern(s: str) -> int:
        b = s.replace("\x00", "").encode("utf-8")
        off = pool_map.get(b)
        if off is not None:
            return off
        off = len(pool)
        pool.extend(b)
        pool.append(0)
        pool_map[b] = off
        return off

    items = sorted(
        ((k.replace("\x00", "").encode("utf-8"), k, v) for k, v in words.items()),
        key=lambda x: x[0],
    )

    word_tbl = bytearray()
    for _, k, v in items:
        word_tbl.extend(struct.pack("<II", intern(k), intern(v)))

    header = struct.pack("<4sIII", b"DFAB", 2, len(items), len(pool))
    blob = header + word_tbl + pool
    out_path.write_bytes(blob)
    for _, k, v in items:
        if "|" in v and not (v.endswith("|ez") or v.endswith("|adj")):
            raise ValueError(f"Invalid tag in dic entry {k!r}: {v!r}")
    ez_cnt = sum(1 for _, _, v in items if v.endswith("|ez"))
    adj_cnt = sum(1 for _, _, v in items if v.endswith("|adj"))
    print(f"OK: {out_path} ({len(blob) / 1024:.1f} KB) | words={len(items)} ez={ez_cnt} adj={adj_cnt} pool={len(pool)}B")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build dic_fa.bin (DFAB v2) from dic.json and homograph_bundle.json")
    parser.add_argument("--in", dest="inp", type=Path, default=Path("dic.json"))
    parser.add_argument("--homograph", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=Path("dic_fa.bin"))
    args = parser.parse_args()
    pack_dic(args.inp, args.out, args.homograph)


if __name__ == "__main__":
    main()
