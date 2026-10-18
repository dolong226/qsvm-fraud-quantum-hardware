"""Raw chip results in git: every runs/{qi,sqc,quafu}/<run>/**/results.jsonl is stored as results.jsonl.gz
(the JSON count tables compress about 7x; one uncompressed run is over GitHub's 100 MB file limit).

  venv-quafu/Scripts/python scripts/pack_chip_data.py            # write / refresh the .gz copies
  venv-quafu/Scripts/python scripts/pack_chip_data.py --unpack   # after a clone: restore results.jsonl

Packing reads only complete lines, so a run that is still writing its file can be packed (a snapshot).
"""

import argparse
import gzip

from encoding import ROOT

DIRS = ("runs/qi", "runs/sqc", "runs/quafu")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--unpack", action="store_true")
    args = p.parse_args()
    for d in DIRS:
        base = ROOT / d
        if not base.exists():
            continue
        if args.unpack:
            for gz in sorted(base.rglob("results.jsonl.gz")):
                out = gz.with_suffix("")
                if out.exists():
                    print("keep", out.relative_to(ROOT))
                    continue
                out.write_bytes(gzip.decompress(gz.read_bytes()))
                print("unpacked", out.relative_to(ROOT))
            continue
        for src in sorted(base.rglob("results.jsonl")):
            data = src.read_bytes()
            data = data[: data.rfind(b"\n") + 1]               # complete lines only
            gz = src.with_name("results.jsonl.gz")
            if gz.exists() and gzip.decompress(gz.read_bytes()) == data:
                continue
            gz.write_bytes(gzip.compress(data, compresslevel=9, mtime=0))
            print(f"packed {src.relative_to(ROOT)}: {data.count(b'\n')} lines, {gz.stat().st_size / 2**20:.1f} MB")


if __name__ == "__main__":
    main()
