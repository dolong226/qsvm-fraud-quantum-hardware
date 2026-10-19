"""End-to-end hardware evaluation of the locked design (plan: runs/locked_design.json, chip_evaluation_plan).

The QSVM is trained on features MEASURED on the chip for the train rows, and scores valid rows also
measured on the chip. The same pipeline on noiseless features of the same rows is the reference; the
classical models train on the same rows. Hyperparameters: one-standard-error rule on time-forward folds
of each model's own train features. Valid rows are weighted (weight column) to stand for valid.csv.

  venv-quafu/Scripts/python scripts/eval_chip_trained.py \
      --train-run runs/qi/tuna17-locked-train-w2 --valid-run runs/qi/tuna17-locked-valid500-w2

Without --valid-run (valid rows not measured yet) the chip-trained model scores the noiseless features of
the full valid.csv. That run is labelled a code check, not a result: train and score features differ.

Test (level B of test_plan, once): the same with the chip run of runs/samples/test500_v1.csv
  venv-quafu/Scripts/python scripts/eval_chip_trained.py --part test \
      --valid-run runs/qi/tuna17-locked-test500-w2 --out runs/test/chip_trained_test.csv
"""

from pathlib import Path
import argparse
import json

import numpy as np
import pandas as pd

from classical_baseline import MODELS, SIMPLER, cv_pick, forward_folds, read_part, score, weighted_metrics
from compare_seeds import _cv_w, metrics
from encoding import FEATURES, ROOT, angles
from eval_hw_valid import _bag, chip_matrix, paired_boot
from kernel_lab import SPECS, analytic_one_layer, fit_and_score

LOCK = json.loads((ROOT / "runs/locked_design.json").read_text(encoding="utf-8"))
SPEC = LOCK["design"]["spec_name"]


def chip_rows(run_dir, part_df, n, corrected):
    """Chip features of the run's rows that have all three bases, joined with their data rows."""
    samples = pd.read_csv(run_dir / "samples.csv")
    x, kept = chip_matrix(run_dir, samples["record_id"].astype(str), n, corrected)
    rows = (samples.assign(record_id=samples["record_id"].astype(str)).set_index("record_id").loc[kept]
            [["weight"]].reset_index())
    df = part_df.assign(record_id=part_df["record_id"].astype(str))
    rows = rows.merge(df, on="record_id", validate="1:1", how="left")
    return x, rows, set(samples["record_id"].astype(str))


def merged_rows(runs, part_df, n, corrected):
    """chip_rows over several runs of the same circuits; a row measured in several runs is taken from the first."""
    parts, planned = [], set()
    for r in runs:
        if not (ROOT / r / "results.jsonl").exists():
            print(f"{r}: no results yet, skipped")
            continue
        x, rows, ids = chip_rows(ROOT / r, part_df, n, corrected)
        planned |= ids
        print(f"{r}: {len(rows)} rows with all three bases")
        parts.append((x, rows))
    x = np.vstack([x for x, _ in parts])
    rows = pd.concat([rows for _, rows in parts], ignore_index=True)
    first = ~rows["record_id"].duplicated().to_numpy()
    return x[first], rows[first].reset_index(drop=True), planned


def qsvm(xt, yt, times, xv, rule, bags, seed=0):
    folds = forward_folds(times)
    pick = fit_and_score(xt, yt, _cv_w(yt), xt[:10], yt[:10], np.ones(10), folds=folds, rule=rule)
    g, c = pick["gamma_rel"], pick["C"]
    return _bag(xt, yt, xv, g, c, bags, seed), f"gamma_rel={g} C={c}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--train-run", type=Path, nargs="+",
                   default=[Path("runs/qi/tuna17-locked-train-w2"), Path("runs/qi/tuna17-locked-train-w2-redo100"),
                            Path("runs/qi/tuna17-locked-train-w2-p2"), Path("runs/qi/tuna17-locked-train-w2-p2r")],
                   help="one or more runs of the same circuits (e.g. measured in parallel by two team accounts, p2r "
                        "being part 2 measured from the other end); each run keeps its own readout calibration; a "
                        "row measured in several runs is taken from the first (redo100 re-measures the 50 part-2 rows "
                        "of a calibration window below the drift limit, so it comes before p2)")
    p.add_argument("--exclude-rows", type=Path,
                   help="CSV with a record_id column: these train rows are left out (sensitivity runs only)")
    p.add_argument("--valid-run", type=Path, nargs="+",
                   help="chip run(s) of the rows that are scored (several runs: as --train-run)")
    p.add_argument("--part", choices=["valid", "test"], default="valid",
                   help="part the scored rows come from; test only with its chip run (runs/locked_design.json, test_plan)")
    p.add_argument("--bags", type=int, default=25)
    p.add_argument("--select", choices=["1se", "best"], default="1se")
    p.add_argument("--raw", action="store_true", help="chip features without readout correction")
    p.add_argument("--out", default="runs/eval_chip_trained.csv")
    args = p.parse_args()
    sp = SPECS[SPEC]
    n = sp["n"]
    cfgs = [json.loads((ROOT / r / "config.json").read_text(encoding="utf-8")) for r in args.train_run
            if (ROOT / r / "config.json").exists()]
    if any((c["chain"], c["encoding"]) != (cfgs[0]["chain"], cfgs[0]["encoding"]) for c in cfgs):
        raise ValueError("train runs differ in chain or encoding")
    enc = cfgs[0]["encoding"]
    if args.part == "test" and not args.valid_run:
        raise SystemExit("--part test needs the chip run of the test sample (--valid-run)")
    for r in args.valid_run or []:
        vc = json.loads((ROOT / r / "config.json").read_text(encoding="utf-8"))
        if (vc["chain"], vc["encoding"]) != (cfgs[0]["chain"], cfgs[0]["encoding"]):
            raise ValueError(f"{r} differs from the train runs in chain or encoding")
    train_full, valid_full = read_part("time_split", "train"), read_part("time_split", args.part)   # with record_id

    xt_chip, tr, planned = merged_rows(args.train_run, train_full, n, corrected=not args.raw)
    if args.exclude_rows:
        drop = set(pd.read_csv(args.exclude_rows)["record_id"].astype(str))
        keep = ~tr["record_id"].astype(str).isin(drop).to_numpy()
        xt_chip, tr = xt_chip[keep], tr[keep].reset_index(drop=True)
        print(f"--exclude-rows: {int((~keep).sum())} train rows left out")
    yt, times = tr["Class"].to_numpy(), tr["Time"].to_numpy()
    xt_ideal = analytic_one_layer(angles(tr, enc), sp)
    print(f"train rows with all three bases on the chip: {len(tr)} of {len(planned)} ({int(yt.sum())} fraud)")

    if args.valid_run:
        xv_chip, va, vplanned = merged_rows(args.valid_run, valid_full, n, corrected=not args.raw)
        label = "result"
        print(f"{args.part} rows on the chip: {len(va)} of {len(vplanned)} ({int(va['Class'].sum())} fraud)")
    else:
        va = valid_full.assign(weight=1.0)
        xv_chip = None
        label = "code check (valid not measured: chip-trained model scores noiseless valid features)"
        print("no --valid-run:", label)
    yv, wv = va["Class"].to_numpy(), va["weight"].to_numpy()
    xv_ideal = analytic_one_layer(angles(va, enc), sp)

    scores, params = {}, {}
    scores["QSVM chip"], params["QSVM chip"] = qsvm(xt_chip, yt, times, xv_chip if xv_chip is not None else xv_ideal,
                                                   args.select, args.bags)
    scores["QSVM ideal"], params["QSVM ideal"] = qsvm(xt_ideal, yt, times, xv_ideal, args.select, args.bags)
    med = train_full[FEATURES].median()
    iqr = train_full[FEATURES].quantile(0.75) - train_full[FEATURES].quantile(0.25)
    robust = lambda df: ((df[FEATURES] - med) / iqr).to_numpy()
    folds = forward_folds(times)
    for name, tf in (("random_forest", robust), ("logistic", lambda df: 2 * np.arctan(robust(df))),
                     ("svm_rbf", lambda df: 2 * np.arctan(robust(df) / 2))):
        make, grid = MODELS[name]
        x = tf(tr)
        prm, _ = cv_pick(make, grid, x, yt, folds=folds, rule=args.select, simpler=SIMPLER[name])
        scores[name], params[name] = score(make(prm, x).fit(x, yt), tf(va)), str(prm)

    rows = []
    for name, s in scores.items():
        m = weighted_metrics(yv, s, wv, n_boot=200) if args.valid_run else metrics(yv, s)
        rows.append({"model": name, "params": params[name], "label": label, **m})
    df = pd.DataFrame(rows)
    print(df.to_string(index=False))
    lo, mid, hi = paired_boot(yv, wv, scores["QSVM chip"], scores["QSVM ideal"])
    print(f"QSVM chip - ideal, weighted AP: {mid:+.3f} [{lo:+.3f}, {hi:+.3f}] (paired bootstrap, 2,000)")
    # the same paired bootstrap against each classical model, for "on par with classical within the error"
    vs = {}
    for o in ("logistic", "svm_rbf", "random_forest"):
        lo2, mid2, hi2 = paired_boot(yv, wv, scores["QSVM chip"], scores[o])
        vs[o] = f"{mid2:+.3f} [{lo2:+.3f}, {hi2:+.3f}]"
        print(f"QSVM chip - {o}, weighted AP: {vs[o]} (paired bootstrap, 2,000)")
    df.assign(chip_minus_ideal=f"{mid:+.3f} [{lo:+.3f}, {hi:+.3f}]",
              qsvm_chip_minus_this=df["model"].map(vs)).to_csv(ROOT / args.out, index=False)


if __name__ == "__main__":
    main()
