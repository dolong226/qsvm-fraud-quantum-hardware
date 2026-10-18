"""Tune the one-layer design (15 qubits, RY RZ per qubit, CZ chain) on train CV only.

Both sides get the same tuning budget: every quantum variant is matched by the classical
kernel on the same angles, and the angle scale is a hyperparameter for both.

  quantum   order {auc, default} x scale {1, 1.5, 2, 3} x CZ {yes, no} x correlators
            {yes, no} x kernel {gauss, linear} on the measured expectations
  classical kernel {rbf, linear} on the same angles x scale {1, 1.5, 2, 3}, plus robust z

Score: repeated 4-fold CV on the v2 train rows (360 fraud + 1080 legitimate), weighted AP.
No valid or test rows are touched; the winners go to compare_seeds.py.

  venv-quafu/Scripts/python scripts/sweep_one_layer.py
"""

import itertools

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import average_precision_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.svm import SVC

from classical_baseline import read_part
from design_search import FRAUD_SHARE
from encoding import FEATURES, ROOT, angles, fit_encoding
from kernel_lab import analytic_one_layer, gauss, median_sq


GAUSS_GRID = list(itertools.product((0.25, 0.5, 1, 2, 4), (0.1, 1, 10)))
LINEAR_GRID = [(None, c) for c in (0.001, 0.01, 0.1, 1, 10)]


def cv_best(x, y, kernel_name, repeats=5):
    w = np.where(y == 1, 1.0, (1 - FRAUD_SHARE) / FRAUD_SHARE * y.sum() / (len(y) - y.sum()))
    folds = list(RepeatedStratifiedKFold(n_splits=4, n_repeats=repeats, random_state=0).split(x, y))
    best = (-1, None)
    for g, c in (GAUSS_GRID if kernel_name == "gauss" else LINEAR_GRID):
        aps = []
        for tr, te in folds:
            if kernel_name == "gauss":
                gamma = g / median_sq(x[tr])
                ktr, kte = gauss(x[tr], x[tr], gamma), gauss(x[te], x[tr], gamma)
            else:
                ktr, kte = x[tr] @ x[tr].T, x[te] @ x[tr].T
            s = SVC(kernel="precomputed", C=c).fit(ktr, y[tr]).decision_function(kte)
            aps.append(average_precision_score(y[te], s, sample_weight=w[te]))
        if np.mean(aps) > best[0]:
            best = (float(np.mean(aps)), {"gamma_rel": g, "C": c, "cv_sd": float(np.std(aps))})
    return best


def quantum_job(tr, train_csv, order, scale, entangle, corr, kernel_name):
    spec = dict(n=15, layers=[["ry", "rz"]], entangle=entangle, corr=corr)
    enc = fit_encoding(train_csv, scale, order, 15, spec["layers"])
    x = analytic_one_layer(angles(tr, enc), spec)
    ap, params = cv_best(x, tr["Class"].to_numpy(), kernel_name)
    return {"side": "quantum", "order": order or "default", "scale": scale, "cz": entangle, "corr": corr,
            "kernel": kernel_name, "cv_ap": ap, **params}


def classical_job(tr, robust, scale, kernel_name):
    z = robust(tr)
    x = z if scale is None else 2 * np.arctan(z / scale)
    ap, params = cv_best(x, tr["Class"].to_numpy(), kernel_name)
    return {"side": "classical", "order": "-", "scale": scale if scale is not None else "robust",
            "cz": None, "corr": None, "kernel": "rbf" if kernel_name == "gauss" else "linear", "cv_ap": ap, **params}


def main():
    samples = pd.read_csv(ROOT / "runs/samples/time_split_seed42_v2.csv")
    train_full = read_part("time_split", "train")
    tr = samples[samples["part"] == "train"].merge(train_full.drop(columns="Class"), on="record_id", validate="1:1")
    train_csv = ROOT / "data/mlg-ulb/modeling/time_split/train.csv"
    q1, med, q3 = (train_full[FEATURES].quantile(q) for q in (0.25, 0.5, 0.75))
    robust = lambda df: ((df[FEATURES] - med) / (q3 - q1)).to_numpy()

    jobs = [delayed(quantum_job)(tr, train_csv, order, scale, ent, corr, k)
            for order, scale, ent, corr, k in itertools.product(
                ("auc", None), (1.0, 1.5, 2.0, 3.0), (True, False), (False, True), ("gauss", "linear"))
            if not (corr and not ent)]               # without CZ the correlators are products of singles
    jobs += [delayed(classical_job)(tr, robust, scale, k)
             for scale, k in itertools.product((None, 1.0, 1.5, 2.0, 3.0), ("gauss", "linear"))]
    rows = Parallel(n_jobs=8, verbose=2)(jobs)
    df = pd.DataFrame(rows).sort_values("cv_ap", ascending=False)
    df.to_csv(ROOT / "runs/sweep_one_layer.csv", index=False)
    pd.set_option("display.width", 200)
    print(df.head(25).round(3).to_string(index=False))
    print("\nbest classical:")
    print(df[df["side"] == "classical"].head(5).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
