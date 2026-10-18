"""Money view of the same models: how much fraud amount sits in the first N alerts.

Defined before looking at the results:
  caught_amount@N  sum of Amount over fraud rows among the N highest-scored transactions
  share@N          caught_amount@N / total fraud Amount in the evaluation set
  net@N(c)         caught_amount@N - N * c, c = cost of reviewing one alert (an assumption,
                   reported as a parameter; it is not a measured figure)
Amount is in the dataset's own currency unit; the ULB description does not state it.

Models and rows as ensembles.py with 360 fraud + 2160 legitimate train rows per seed:
QSVM = locked design (runs/locked_design.json), 25 bootstrap members rank-averaged, noiseless
features; random forest, logistic, SVM-RBF tuned on the same time-forward folds.
Scored on the full valid.csv. The test set is not used.

  venv-quafu/Scripts/python scripts/economic_eval.py --seeds 5
"""

import argparse

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from classical_baseline import MODELS, SIMPLER, cv_pick, forward_folds, read_part, score
from compare_seeds import _cv_w
from eval_hw_valid import SPEC, _bag
from encoding import FEATURES, ROOT, angles, fit_encoding
from kernel_lab import SPECS, analytic_one_layer, fit_and_score

ALERTS = (50, 100, 200)
REVIEW_COSTS = (0, 5, 20)


def money(y, amount, s):
    order = np.argsort(-s, kind="stable")
    total = amount[y == 1].sum()
    out = {"fraud_total_amount": total}
    for n in ALERTS:
        top = order[:n]
        caught = amount[top][y[top] == 1].sum()
        out[f"caught_amount@{n}"] = caught
        out[f"share@{n}"] = caught / total
        out[f"caught_count@{n}"] = int(y[top].sum())
        for c in REVIEW_COSTS:
            out[f"net@{n}_c{c}"] = caught - n * c
    return out


def one_seed(seed, train_full, valid, enc, stats, bags, spec=SPEC, rule="1se"):
    tr = pd.concat([train_full[train_full["Class"] == 1],
                    train_full[train_full["Class"] == 0].sample(2160, random_state=seed)])
    yt, yv = tr["Class"].to_numpy(), valid["Class"].to_numpy()
    amount = valid["Amount"].to_numpy()
    folds = forward_folds(tr["Time"])
    sp = SPECS[spec]
    xt, xv = analytic_one_layer(angles(tr, enc), sp), analytic_one_layer(angles(valid, enc), sp)
    pick = fit_and_score(xt, yt, _cv_w(yt), xt[:10], yt[:10], np.ones(10), folds=folds, rule=rule)
    scores = {"QSVM (locked, bagged x25)": _bag(xt, yt, xv, pick["gamma_rel"], pick["C"], bags, seed)}
    med, iqr = stats
    robust = lambda df: ((df[FEATURES] - med) / iqr).to_numpy()
    for name, transform in (("random_forest", robust), ("logistic", lambda df: 2 * np.arctan(robust(df))),
                            ("svm_rbf", lambda df: 2 * np.arctan(robust(df) / 2))):
        make, grid = MODELS[name]
        x = transform(tr)
        params, _ = cv_pick(make, grid, x, yt, folds=folds, rule=rule, simpler=SIMPLER[name])
        scores[name] = score(make(params, x).fit(x, yt), transform(valid))
    return [{"seed": seed, "model": m, **money(yv, amount, s)} for m, s in scores.items()]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--bags", type=int, default=25)
    p.add_argument("--jobs", type=int, default=5)
    p.add_argument("--spec", default=SPEC, help="kernel_lab SPECS name; default: the locked design")
    p.add_argument("--select", choices=["1se", "best"], default="1se", help="1se: lock v3; best: locks v1, v2")
    p.add_argument("--out", default="runs/economic_eval_valid.csv")
    args = p.parse_args()
    train_full, valid = read_part("time_split", "train"), read_part("time_split", "valid")
    sp = SPECS[args.spec]
    enc = fit_encoding(ROOT / "data/mlg-ulb/modeling/time_split/train.csv", sp["scale"], sp["order"], sp["n"],
                       sp["layers"], sp["equator"], sp["weight_power"])
    q1, q3 = train_full[FEATURES].quantile(0.25), train_full[FEATURES].quantile(0.75)
    stats = (train_full[FEATURES].median(), q3 - q1)
    rows = Parallel(n_jobs=min(args.seeds, args.jobs))(delayed(one_seed)(s, train_full, valid, enc, stats, args.bags, args.spec, args.select)
                                       for s in range(args.seeds))
    df = pd.DataFrame([r for rr in rows for r in rr])
    df.to_csv(ROOT / args.out, index=False)
    v = valid[valid["Class"] == 1]["Amount"]
    print(f"valid.csv: {len(v)} fraud rows, total fraud Amount {v.sum():.2f}, median {v.median():.2f}, max {v.max():.2f}")
    cols = [f"{k}@{n}" for n in ALERTS for k in ("caught_count", "caught_amount", "share")]
    print(df.groupby("model")[cols].agg(["mean", "std"]).round(3).T.to_string())
    print(df.groupby("model")[[f"net@100_c{c}" for c in REVIEW_COSTS]].mean().round(1).to_string())


if __name__ == "__main__":
    main()
