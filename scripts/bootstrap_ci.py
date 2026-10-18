"""Paired bootstrap of the AP difference (classical model - QSVM) on valid.csv, the table tab:ci of the paper.

Scores: runs/cache/scores_v3/seed{s}_{model}.npy written by proposal_metrics.py (seeds 0-9). For every seed,
the same 200 stratified resamples of valid.csv (fraud and legitimate rows drawn separately, fixed generator)
are scored with both models; the differences of all seeds are pooled into one distribution.

  venv-quafu/Scripts/python scripts/bootstrap_ci.py
"""

import numpy as np
from sklearn.metrics import average_precision_score

from classical_baseline import read_part
from encoding import ROOT

SCORES = ROOT / "runs/cache/scores_v3"
OTHERS = ("svm_linear", "random_forest", "logistic", "xgboost", "svm_rbf")


def main(n_boot=200, seeds=10):
    y = read_part("time_split", "valid")["Class"].to_numpy()
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    rng = np.random.default_rng(0)
    draws = [np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]) for _ in range(n_boot)]
    for other in OTHERS:
        diffs = []
        for s in range(seeds):
            q = np.load(SCORES / f"seed{s}_qsvm.npy")
            o = np.load(SCORES / f"seed{s}_{other}.npy")
            diffs += [average_precision_score(y[i], o[i]) - average_precision_score(y[i], q[i]) for i in draws]
        d = np.array(diffs)
        lo, hi = np.percentile(d, [2.5, 97.5])
        print(f"{other:14s} - QSVM: mean {d.mean():+.3f}, 95% interval [{lo:+.3f}, {hi:+.3f}]")


if __name__ == "__main__":
    main()
