"""How far the locked-design chip runs are: per run and per part, which rows have all three bases measured.

A row counts only when its X, Y and Z circuits all came back; the evaluation drops the others. Runs of the
same rows (several accounts, both ends) are combined as eval_chip_trained.py does.

  venv-quafu/Scripts/python scripts/chip_status.py
  venv-quafu/Scripts/python scripts/chip_status.py --missing train   # prints rows still missing; exit 0 if none
"""

import argparse
import json
import math
import sys

import pandas as pd

from encoding import ROOT

QI = ROOT / "runs/qi"
GROUPS = {   # part: (runs, file listing every row the part needs)
    "train": (["tuna17-locked-train-w2", "tuna17-locked-train-w2-p2", "tuna17-locked-train-w2-p2r"],
              QI / "tuna17-locked-train-w2/samples_all.csv"),
    # re-measurement of the 50 part-2 rows of calibration window 100 (below the drift limit); final evaluation waits for it
    "redo": (["tuna17-locked-train-w2-redo100"], QI / "tuna17-locked-train-w2-redo100/samples.csv"),
    "valid": (["tuna17-locked-valid500-w2"], ROOT / "runs/samples/valid500_v1.csv"),
    "test": (sorted(p.name for p in QI.glob("tuna17-locked-test500-w2*")), ROOT / "runs/samples/test500_v1.csv"),
}


def run_status(run):
    d = QI / run
    samples = pd.read_csv(d / "samples.csv") if (d / "samples.csv").exists() else pd.DataFrame(columns=["record_id"])
    keys = set()
    if (d / "results.jsonl").exists():
        for line in (d / "results.jsonl").read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:   # a line still being written (or copied in)
                continue
            if r["ok"]:
                keys.add(r["key"])
    full = {str(i) for i in samples["record_id"] if all(f"{i}|{b}" in keys for b in "XYZ")}
    planned = 3 * len(samples) + 2 * math.ceil(len(samples) / 50) + 1
    pending = len(list((d / "jobs").glob("*.qpy"))) if (d / "jobs").exists() else 0
    return {"run": run, "circuits": f"{len(keys)}/{planned}", "rows_full": f"{len(full)}/{len(samples)}",
            "batches_waiting": pending}, full


def missing(part):
    runs, wanted_file = GROUPS[part]
    wanted = set(pd.read_csv(wanted_file)["record_id"].astype(str))
    have = set()
    for run in runs:
        if (QI / run).exists():
            have |= run_status(run)[1]
    return len(wanted - have)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--missing", choices=list(GROUPS), help="only print how many rows of this part are still missing")
    args = p.parse_args()
    if args.missing:
        m = missing(args.missing)
        print(m)
        sys.exit(0 if m == 0 else 1)
    for part, (runs, wanted_file) in GROUPS.items():
        wanted = pd.read_csv(wanted_file)
        wanted = wanted.assign(record_id=wanted["record_id"].astype(str))
        rows, union = [], set()
        for run in runs:
            if (QI / run).exists():
                s, full = run_status(run)
                rows.append(s)
                union |= full
        print(f"\n== {part}")
        if rows:
            print(pd.DataFrame(rows).to_string(index=False))
        got = wanted[wanted["record_id"].isin(union)]
        print(f"rows with all three bases, all runs together: {len(got)}/{len(wanted)} "
              f"(fraud {int(got['Class'].sum())}/{int(wanted['Class'].sum())})")


if __name__ == "__main__":
    main()
