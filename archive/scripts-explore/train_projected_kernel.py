"""Train an SVM on the projected quantum kernel measured on a chip, score it like the baselines.

Input: expectations.csv of one run (record_id, part, Class, weight, X_k, Y_k, Z_k).
The single-qubit state of qubit k is rho_k = (I + <X_k> X + <Y_k> Y + <Z_k> Z) / 2, and

  k(x, x') = exp(-gamma * sum_k ||rho_k(x) - rho_k(x')||_F^2)
           = exp(-gamma * sum_k sum_P (<P_k>(x) - <P_k>(x'))^2 / 2)

gamma and C are chosen by 5-fold CV (average precision) on the train rows only; the
valid rows are scored with weighted_metrics from classical_baseline.py.

  venv-quafu/Scripts/python scripts/train_projected_kernel.py runs/qi/tuna17-main
"""

from pathlib import Path
import argparse
import itertools
import json

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import SVC

from classical_baseline import weighted_metrics


def features(df):
    cols = [c for c in df.columns if c[:2] in ("X_", "Y_", "Z_")]
    return df[cols].to_numpy()


def kernel(a, b, gamma):
    sq = ((a[:, None, :] - b[None, :, :]) ** 2).sum(-1) / 2
    return np.exp(-gamma * sq)


def cv_ap(x, y, gamma, c, folds):
    scores = []
    for tr, te in folds:
        model = SVC(kernel="precomputed", C=c).fit(kernel(x[tr], x[tr], gamma), y[tr])
        scores.append(average_precision_score(y[te], model.decision_function(kernel(x[te], x[tr], gamma))))
    return float(np.mean(scores))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run_dir", type=Path)
    args = p.parse_args()
    df = pd.read_csv(args.run_dir / "expectations.csv")
    tr, va = df[df["part"] == "train"], df[df["part"] == "valid"]
    xt, yt = features(tr), tr["Class"].to_numpy()
    folds = list(StratifiedKFold(5, shuffle=True, random_state=0).split(xt, yt))

    # gamma relative to the median squared distance between train rows
    median_sq = np.median(((xt[:, None] - xt[None]) ** 2).sum(-1) / 2)
    grid = list(itertools.product([0.25, 0.5, 1, 2, 4], [0.1, 1, 10, 100]))
    cv = {(g, c): cv_ap(xt, yt, g / median_sq, c, folds) for g, c in grid}
    (g, c), best = max(cv.items(), key=lambda item: item[1])
    gamma = g / median_sq

    model = SVC(kernel="precomputed", C=c).fit(kernel(xt, xt, gamma), yt)
    out = {"run": str(args.run_dir), "train_rows": len(tr), "valid_rows": len(va),
           "gamma_over_median": g, "C": c, "cv_ap": best}
    if len(va):
        score = model.decision_function(kernel(features(va), xt, gamma))
        out.update(weighted_metrics(va["Class"], score, va["weight"]))
    print(json.dumps(out, indent=1))
    (args.run_dir / "projected_kernel_svm.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
