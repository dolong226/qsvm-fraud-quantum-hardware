"""Everything the proposal (docs/team/Proposal_QSVM.pdf) promised that the v3 tables did not have yet:
XGBoost and SVM with linear and polynomial kernels as extra baselines, and operating metrics
(precision, recall, F1, false-alarm rate, confusion matrix) next to AP, plus scoring time.

Same protocol as lock v3 (economic_eval.py): per seed all 360 train fraud + 2,160 legitimate rows,
hyperparameters by the one-standard-error rule on time-forward folds, full valid.csv. The test set is
not used. Operating metrics are taken at an alert budget N (the N highest scores are flagged), the
same operating point as the money view; N = 50 and 100. Scores are saved to runs/cache/scores_v3/
for the demo page.

  venv-quafu/Scripts/python scripts/proposal_metrics.py --seeds 10 --jobs 3
"""

import argparse
import itertools
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.svm import SVC, LinearSVC
from xgboost import XGBClassifier

from classical_baseline import MODELS, SIMPLER, cv_pick, forward_folds, read_part, score
from compare_seeds import _cv_w
from eval_hw_valid import SPEC, _bag
from encoding import FEATURES, ROOT, angles, fit_encoding
from kernel_lab import SPECS, analytic_one_layer, fit_and_score

BUDGETS = (50, 100)
CACHE = ROOT / "runs/cache/scores_v3"
EXTRA = {
    "xgboost": (lambda p, x: XGBClassifier(n_estimators=300, max_depth=p[0], learning_rate=p[1], subsample=0.8,
                                           colsample_bytree=0.8, n_jobs=2, random_state=0, verbosity=0),
                list(itertools.product((2, 4, 6), (0.03, 0.1)))),
    "svm_linear": (lambda p, x: LinearSVC(C=p[0], max_iter=20000), [(c,) for c in (0.01, 0.1, 1, 10)]),
    "svm_poly": (lambda p, x: SVC(kernel="poly", degree=p[0], C=p[1], coef0=1, gamma="scale"),
                 list(itertools.product((2, 3), (0.1, 1, 10)))),
}
EXTRA_SIMPLER = {"xgboost": lambda p: p, "svm_linear": lambda p: p, "svm_poly": lambda p: p}


def operating(y, s, n):
    flagged = np.zeros(len(y), bool)
    flagged[np.argsort(-s, kind="stable")[:n]] = True
    tp, fp = int((flagged & (y == 1)).sum()), int((flagged & (y == 0)).sum())
    fn, tn = int((~flagged & (y == 1)).sum()), int((~flagged & (y == 0)).sum())
    prec, rec = tp / n, tp / (tp + fn)
    return {f"tp@{n}": tp, f"fp@{n}": fp, f"fn@{n}": fn, f"tn@{n}": tn, f"precision@{n}": prec, f"recall@{n}": rec,
            f"f1@{n}": 2 * prec * rec / (prec + rec) if prec + rec else 0.0, f"false_alarm_rate@{n}": fp / (fp + tn)}


def one_seed(seed, train_full, valid, enc, stats, bags, cache=CACHE):
    tr = pd.concat([train_full[train_full["Class"] == 1],
                    train_full[train_full["Class"] == 0].sample(2160, random_state=seed)])
    yt, yv = tr["Class"].to_numpy(), valid["Class"].to_numpy()
    folds = forward_folds(tr["Time"])
    sp = SPECS[SPEC]
    scores, secs, params = {}, {}, {}
    xt = analytic_one_layer(angles(tr, enc), sp)
    pick = fit_and_score(xt, yt, _cv_w(yt), xt[:10], yt[:10], np.ones(10), folds=folds, rule="1se")
    t0 = time.perf_counter()
    xv = analytic_one_layer(angles(valid, enc), sp)
    scores["QSVM (locked, bagged x25)"] = _bag(xt, yt, xv, pick["gamma_rel"], pick["C"], bags, seed)
    secs["QSVM (locked, bagged x25)"] = time.perf_counter() - t0
    params["QSVM (locked, bagged x25)"] = f"gamma_rel={pick['gamma_rel']} C={pick['C']}"
    med, iqr = stats
    robust = lambda df: ((df[FEATURES] - med) / iqr).to_numpy()
    transform = {"random_forest": robust, "xgboost": robust, "logistic": lambda df: 2 * np.arctan(robust(df)),
                 "svm_rbf": lambda df: 2 * np.arctan(robust(df) / 2), "svm_linear": lambda df: 2 * np.arctan(robust(df) / 2),
                 "svm_poly": lambda df: 2 * np.arctan(robust(df) / 2)}
    models = {**MODELS, **EXTRA}
    simpler = {**SIMPLER, **EXTRA_SIMPLER}
    for name, tf in transform.items():
        make, grid = models[name]
        x = tf(tr)
        p, _ = cv_pick(make, grid, x, yt, folds=folds, rule="1se", simpler=simpler[name])
        model = make(p, x).fit(x, yt)
        t0 = time.perf_counter()
        scores[name] = score(model, tf(valid))
        secs[name] = time.perf_counter() - t0
        params[name] = str(p)
    cache.mkdir(parents=True, exist_ok=True)
    rows = []
    for m, s in scores.items():
        np.save(cache / f"seed{seed}_{m.split(' ')[0].lower()}.npy", np.asarray(s, dtype=np.float32))
        row = {"seed": seed, "model": m, "params": params[m], "ap": average_precision_score(yv, s),
               "auc": roc_auc_score(yv, s), "score_us_per_tx": 1e6 * secs[m] / len(yv)}
        for n in BUDGETS:
            row.update(operating(yv, s, n))
        rows.append(row)
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, default=10)
    p.add_argument("--bags", type=int, default=25)
    p.add_argument("--jobs", type=int, default=3)
    p.add_argument("--out", default="runs/proposal_metrics_s0-9.csv")
    args = p.parse_args()
    train_full, valid = read_part("time_split", "train"), read_part("time_split", "valid")
    sp = SPECS[SPEC]
    enc = fit_encoding(ROOT / "data/mlg-ulb/modeling/time_split/train.csv", sp["scale"], sp["order"], sp["n"],
                       sp["layers"], sp["equator"], sp["weight_power"])
    q1, q3 = train_full[FEATURES].quantile(0.25), train_full[FEATURES].quantile(0.75)
    stats = (train_full[FEATURES].median(), q3 - q1)
    rows = Parallel(n_jobs=args.jobs)(delayed(one_seed)(s, train_full, valid, enc, stats, args.bags)
                                      for s in range(args.seeds))
    df = pd.DataFrame([r for rr in rows for r in rr])
    df.to_csv(ROOT / args.out, index=False)
    cols = ["ap", "auc", "precision@50", "recall@50", "f1@50", "precision@100", "recall@100", "f1@100",
            "false_alarm_rate@100", "score_us_per_tx"]
    t = df.groupby("model")[cols].agg(["mean", "std"])
    print(t.round(4).to_string())
    cm = df.groupby("model")[["tp@100", "fp@100", "fn@100", "tn@100"]].mean()
    print("\nconfusion matrix at N = 100 (mean over seeds):")
    print(cm.round(1).to_string())


if __name__ == "__main__":
    main()
