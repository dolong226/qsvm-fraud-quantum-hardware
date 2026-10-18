"""Does moving the RY angles to the equator help the one-layer design?

Current: a = 2*arctan(z/s) on RY, b = 2*arctan(z/s) on RZ. Most rows sit near the median,
so a ~ 0, sin(a) ~ 0 and the RZ feature b barely reaches any measurement.
Equator: a = pi/2 + arctan(z/s), in (0, pi): the median lands on the equator, where b is
fully visible, and (a, b) -> Bloch vector is one-to-one.

Five seeds of 360 fraud + 1080 legitimate train rows, (gamma, C) picked on time-forward
folds of those rows, scored on the full valid.csv (development set; test untouched).

  venv-quafu/Scripts/python scripts/explore_offset.py
"""

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import average_precision_score, roc_auc_score

from classical_baseline import forward_folds, read_part
from compare_seeds import _cv_w, _refit_quantum
from encoding import ROOT, angles, fit_encoding
from kernel_lab import analytic_one_layer, fit_and_score


def ry_offset(theta, mode):
    t = theta.copy()
    if mode == "equator":
        t[:, 0::2] = np.pi / 2 + t[:, 0::2] / 2       # pi/2 + arctan(z/s)
    return t


def run(seed, train_full, valid, enc, mode, entangle, corr):
    tr = pd.concat([train_full[train_full["Class"] == 1],
                    train_full[train_full["Class"] == 0].sample(1080, random_state=seed)])
    spec = dict(n=15, layers=[["ry", "rz"]], entangle=entangle, corr=corr)
    xt = analytic_one_layer(ry_offset(angles(tr, enc), mode), spec)
    xv = analytic_one_layer(ry_offset(angles(valid, enc), mode), spec)
    yt, yv = tr["Class"].to_numpy(), valid["Class"].to_numpy()
    r = fit_and_score(xt, yt, _cv_w(yt), xv, yv, np.ones(len(yv)), folds=forward_folds(tr["Time"]))
    m = _refit_quantum(xt, yt, xv, yv, r["gamma_rel"], r["C"])
    return {"mode": mode, "cz": entangle, "corr": corr, "seed": seed, **m}


def main():
    train_full, valid = read_part("time_split", "train"), read_part("time_split", "valid")
    csv = ROOT / "data/mlg-ulb/modeling/time_split/train.csv"
    jobs = []
    for scale in (1.0, 2.0):
        enc = fit_encoding(csv, scale, "auc", 15, [["ry", "rz"]])
        for mode in ("current", "equator"):
            for entangle, corr in ((True, False), (True, True), (False, False)):
                jobs += [delayed(lambda *a, s=scale: {**run(*a), "scale": s})(
                    seed, train_full, valid, enc, mode, entangle, corr) for seed in range(5)]
    rows = Parallel(n_jobs=8)(jobs)
    df = pd.DataFrame(rows)
    df.to_csv(ROOT / "runs/explore_offset.csv", index=False)
    summary = df.groupby(["scale", "mode", "cz", "corr"])[["ap", "auc", "caught100", "caught200"]].agg(["mean", "std"])
    print(summary.round(3).to_string())


if __name__ == "__main__":
    main()
