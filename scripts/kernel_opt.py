"""kernel_optimization_plan (runs/locked_design.json): a trainable version of the locked quantum kernel.

One scale alpha_j per feature sits inside the rotation angles (a = pi/2 + arctan(alpha_j u_j / s),
b = 2 arctan(alpha_j u_j / s)); alpha = 1 is the locked design, so the circuit and its chip cost do not
change. alpha maximizes the centered kernel-target alignment (Cristianini et al. 2001; Cortes et al. 2012)
of the Gaussian projected kernel on 87 closed-form expectations, with class-balanced targets, an L2 penalty
on log alpha, on a stratified 1,200-row subsample of the training rows (Hubregtsen et al., PRA 106, 042431,
2022 train quantum embedding kernels the same way).

CV: on each time-forward fold alpha is fitted on that fold's training blocks only; every (g, C) grid point
is scored on the fold's test block with that fold's alpha; the 1-SE rule picks the grid point over the three
folds, exactly as for the locked design (alpha = 1), so fold APs are paired. Valid: alpha fitted on all
training rows of the seed, then 25 bootstrap QSVMs, paired with runs/v3_orig_s0-9.csv.

  venv-quafu/Scripts/python scripts/kernel_opt.py --seeds 10 --jobs 3
"""

import argparse

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.optimize import minimize
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.svm import SVC

from classical_baseline import SIMPLER, forward_folds, read_part, select
from compare_seeds import _cv_w
from eval_hw_valid import SPEC, _bag
from encoding import ROOT, angles, fit_encoding
from kernel_lab import GRID, SPECS, analytic_one_layer, gauss, half_sq_dist, median_sq

PENALTY, BOUND, ITERS, SUB = 0.01, 1.5, 60, 1200


def feats(df, enc, alpha, sp):
    e = dict(enc, weights=(np.array(enc["weights"]) * alpha).tolist())
    return analytic_one_layer(angles(df, e), sp)


def alignment(x, y):
    d = half_sq_dist(x, x)
    k = np.exp(-d / np.median(d))
    k = k - k.mean(0) - k.mean(1)[:, None] + k.mean()                       # centered kernel
    t = np.where(y == 1, 1 / (y == 1).sum(), -1 / (y == 0).sum())
    return float(t @ k @ t / (np.linalg.norm(k) * (t @ t)))


def fit_alpha(df, y, enc, sp, seed):
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    m = min(SUB, len(y))                                       # a fold's training blocks can hold fewer rows
    n_pos = min(len(pos), round(m * len(pos) / len(y)))
    idx = np.concatenate([rng.choice(pos, n_pos, replace=False), rng.choice(neg, m - n_pos, replace=False)])
    sub, ys = df.iloc[idx], y[idx]
    obj = lambda la: -alignment(feats(sub, enc, np.exp(la), sp), ys) + PENALTY * float(la @ la)
    n = len(enc["features"])
    res = minimize(obj, np.zeros(n), method="L-BFGS-B", bounds=[(-BOUND, BOUND)] * n, options={"maxiter": ITERS})
    return np.exp(res.x), -obj(np.zeros(n)), -res.fun


def fold_aps(xs, y, folds):
    """xs[i]: features of all rows under fold i's alpha. Returns {(g, C): [AP per fold]}."""
    w = _cv_w(y)
    out = {}
    for g, c in GRID:
        aps = []
        for (tr, te), x in zip(folds, xs):
            gamma = g / median_sq(x[tr])
            s = SVC(kernel="precomputed", C=c).fit(gauss(x[tr], x[tr], gamma), y[tr]).decision_function(gauss(x[te], x[tr], gamma))
            aps.append(average_precision_score(y[te], s, sample_weight=w[te]))
        out[(g, c)] = aps
    return out


def one_seed(seed, train_full, valid, enc, bags):
    sp = SPECS[SPEC]
    tr = pd.concat([train_full[train_full["Class"] == 1],
                    train_full[train_full["Class"] == 0].sample(2160, random_state=seed)])
    y, yv = tr["Class"].to_numpy(), valid["Class"].to_numpy()
    folds = forward_folds(tr["Time"])
    ones = np.ones(len(enc["features"]))
    x_locked = feats(tr, enc, ones, sp)
    xs = []
    for i, (a, _) in enumerate(folds):
        alpha, _, _ = fit_alpha(tr.iloc[a], y[a], enc, sp, 100 * seed + i)
        xs.append(feats(tr, enc, alpha, sp))
    res = {}
    for name, xfold in (("locked", [x_locked] * len(folds)), ("optimized", xs)):
        cv = fold_aps(xfold, y, folds)
        (g, c), _ = select(list(cv.items()), "1se", SIMPLER["svm"])
        res[name] = (g, c, cv[(g, c)])
    alpha, a0, a1 = fit_alpha(tr, y, enc, sp, 100 * seed + 9)
    xt = feats(tr, enc, alpha, sp)
    cv_full = {(g, c): v for (g, c), v in fold_aps([xt] * len(folds), y, folds).items()}
    (g, c), _ = select(list(cv_full.items()), "1se", SIMPLER["svm"])
    s = _bag(xt, y, feats(valid, enc, alpha, sp), g, c, bags, seed)
    row = {"seed": seed, "align_locked": a0, "align_opt": a1, "gamma_rel": g, "C": c,
           "valid_ap": average_precision_score(yv, s), "valid_auc": roc_auc_score(yv, s),
           **{f"cv_{n}_fold{i}": v for n, r in res.items() for i, v in enumerate(r[2])},
           **{f"alpha_{f}": float(v) for f, v in zip(enc["features"], alpha)}}
    return row


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, default=10)
    p.add_argument("--bags", type=int, default=25)
    p.add_argument("--jobs", type=int, default=3)
    p.add_argument("--out", default="runs/kernel_opt_s0-9.csv")
    args = p.parse_args()
    sp = SPECS[SPEC]
    enc = fit_encoding(ROOT / "data/mlg-ulb/modeling/time_split/train.csv", sp["scale"], sp["order"], sp["n"],
                       sp["layers"], sp["equator"], sp["weight_power"])
    train_full, valid = read_part("time_split", "train"), read_part("time_split", "valid")
    df = pd.DataFrame(Parallel(n_jobs=args.jobs)(delayed(one_seed)(s, train_full, valid, enc, args.bags)
                                                for s in range(args.seeds)))
    ref = pd.read_csv(ROOT / "runs/v3_orig_s0-9.csv")
    df["valid_ap_locked"] = df.seed.map(ref[ref.model == "QSVM B2 bagged x25"].set_index("seed").ap)
    df.to_csv(ROOT / args.out, index=False)
    lk = df[[c for c in df if c.startswith("cv_locked_fold")]].to_numpy().ravel()
    op = df[[c for c in df if c.startswith("cv_optimized_fold")]].to_numpy().ravel()
    d = op - lk
    se = d.std(ddof=1) / np.sqrt(len(d))
    wins = int((df.valid_ap > df.valid_ap_locked).sum())
    print(df[["seed", "align_locked", "align_opt", "gamma_rel", "C", "valid_ap", "valid_ap_locked"]].round(4).to_string(index=False))
    print(f"\npooled CV AP: locked {lk.mean():.4f}, optimized {op.mean():.4f}, paired diff {d.mean():+.4f} (SE {se:.4f})")
    print(f"valid AP: optimized {df.valid_ap.mean():.4f} +- {df.valid_ap.std():.4f}, locked {df.valid_ap_locked.mean():.4f}; "
          f"optimized higher on {wins}/{len(df)} seeds")
    print("pre-registered criterion (CV diff > 1 SE and >= 8/10 valid wins):",
          "MET" if d.mean() > se and wins >= 8 else "NOT MET")
    alphas = df[[c for c in df if c.startswith("alpha_")]].mean().sort_values()
    print("\nmean learned alpha (lowest and highest):")
    print(pd.concat([alphas.head(5), alphas.tail(5)]).round(3).to_string())


if __name__ == "__main__":
    main()
