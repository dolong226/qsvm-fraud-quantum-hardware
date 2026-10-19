"""Test set, level A of runs/locked_design.json test_plan: noiseless QSVM and the classical models on the full test.csv.

Same protocol as the valid tables (proposal_metrics.py, economic_eval.py, bootstrap_ci.py), nothing chosen
again: per seed 0-9 all 360 train fraud + 2,160 legitimate train rows, hyperparameters by the one-standard-
error rule on time-forward folds of train, locked QSVM bagged x25; scored once on the full test.csv.
Reports AP, ROC-AUC, operating metrics at N = 50 / 100, fraud amount in the first N alerts, and the pooled
paired bootstrap of (classical - QSVM) AP. Level B (chip) is eval_chip_trained.py --part test.

Runs once: if runs/test/level_a_s0-9.csv exists the script stops, unless --rerun "<reason>" is given; the
reason is appended to runs/test/RERUNS.md and both versions are kept.

  venv-quafu/Scripts/python scripts/eval_test.py --jobs 3
"""

import argparse
from datetime import datetime

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import average_precision_score

from classical_baseline import read_part
from economic_eval import money
from encoding import FEATURES, ROOT, fit_encoding
from eval_hw_valid import SPEC
from kernel_lab import SPECS
from proposal_metrics import one_seed

OUT = ROOT / "runs/test"
CACHE = ROOT / "runs/cache/scores_v3_test"
OTHERS = ("svm_linear", "random_forest", "logistic", "xgboost", "svm_rbf", "svm_poly")


def boot_ci(y, seeds, cache, n_boot=200):
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    rng = np.random.default_rng(0)
    draws = [np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]) for _ in range(n_boot)]
    rows = []
    for other in OTHERS:
        d = []
        for s in seeds:
            q, o = np.load(cache / f"seed{s}_qsvm.npy"), np.load(cache / f"seed{s}_{other}.npy")
            d += [average_precision_score(y[i], o[i]) - average_precision_score(y[i], q[i]) for i in draws]
        d = np.array(d)
        lo, hi = np.percentile(d, [2.5, 97.5])
        rows.append({"model": other, "ap_minus_qsvm_mean": d.mean(), "ci_lo": lo, "ci_hi": hi})
    return pd.DataFrame(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, default=10)
    p.add_argument("--bags", type=int, default=25)
    p.add_argument("--jobs", type=int, default=3)
    p.add_argument("--rerun", help="reason for scoring test again (logged; the first version is kept)")
    args = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    tag = ""
    if (OUT / "level_a_s0-9.csv").exists():
        if not args.rerun:
            raise SystemExit("test level A was already scored; give --rerun \"<reason>\" to score again")
        tag = f"_rerun{datetime.now():%Y%m%d%H%M}"
        with open(OUT / "RERUNS.md", "a", encoding="utf-8") as f:
            f.write(f"- {datetime.now():%d/%m %H:%M} level A again ({tag}): {args.rerun}\n")
    cache = CACHE if not tag else CACHE.with_name(CACHE.name + tag)

    train_full, test = read_part("time_split", "train"), read_part("time_split", "test")
    sp = SPECS[SPEC]
    enc = fit_encoding(ROOT / "data/mlg-ulb/modeling/time_split/train.csv", sp["scale"], sp["order"], sp["n"],
                       sp["layers"], sp["equator"], sp["weight_power"])
    q1, q3 = train_full[FEATURES].quantile(0.25), train_full[FEATURES].quantile(0.75)
    stats = (train_full[FEATURES].median(), q3 - q1)
    seeds = range(args.seeds)
    rows = Parallel(n_jobs=args.jobs)(delayed(one_seed)(s, train_full, test, enc, stats, args.bags, cache)
                                      for s in seeds)
    df = pd.DataFrame([r for rr in rows for r in rr])
    df.to_csv(OUT / f"level_a_s0-9{tag}.csv", index=False)

    y, amount = test["Class"].to_numpy(), test["Amount"].to_numpy()
    names = {m: m.split(" ")[0].lower() for m in df["model"].unique()}
    mon = pd.DataFrame([{"seed": s, "model": m, **money(y, amount, np.load(cache / f"seed{s}_{f}.npy"))}
                        for s in seeds for m, f in names.items()])
    mon.to_csv(OUT / f"level_a_money{tag}.csv", index=False)
    ci = boot_ci(y, seeds, cache)
    ci.to_csv(OUT / f"level_a_ci{tag}.csv", index=False)

    print(f"test.csv: {len(y)} rows, {int(y.sum())} fraud, total fraud Amount {amount[y == 1].sum():.2f}")
    cols = ["ap", "auc", "precision@100", "recall@100", "false_alarm_rate@100"]
    print(df.groupby("model")[cols].agg(["mean", "std"]).sort_values(("ap", "mean"), ascending=False).round(4).to_string())
    m = mon.groupby("model")[["caught_count@50", "caught_amount@50", "caught_count@100", "caught_amount@100",
                              "share@100"]].mean()
    print("\nfraud in the first N alerts (mean over seeds):")
    print(m.round(3).to_string())
    print("\nAP difference, model - QSVM, pooled paired bootstrap (95%):")
    print(ci.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
