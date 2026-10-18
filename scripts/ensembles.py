"""Can the quantum kernel beat the random forest, alone (bagged) or by adding what the forest misses?

Per seed (all 360 fraud + 1080 random legitimate train rows, as compare_seeds.py):
  QSVM          the locked design A (15x2, equator, CZ, neighbour correlators, s=2)
  QSVM bagged   10 QSVMs, each on a bootstrap of the fraud rows and of the legitimate rows;
                (gamma, C) picked once on time-forward folds; scores averaged
  RF, SVM-RBF, logistic   the classical models, tuned as in compare_seeds.py
  RF + X        equal-weight average of the rank-normalised scores (no weight is tuned)

If RF + QSVM beats RF and also beats RF + SVM-RBF / RF + logistic, the quantum kernel
carries information the forest does not use. Full valid.csv; test untouched; noiseless.

  venv-quafu/Scripts/python scripts/ensembles.py --seeds 10
"""

import argparse

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import rankdata
from sklearn.svm import SVC

from classical_baseline import MODELS, SIMPLER, cv_pick, forward_folds, read_part, score
from compare_seeds import _cv_w, metrics
from encoding import FEATURES, ROOT, angles, fit_encoding
from kernel_lab import SPECS, analytic_one_layer, design_features, fit_and_score, gauss, median_sq, scores_chunked

DESIGN = "15x2 CZ s2 auc equator +corr"
BAGS = 10
SUBSPACE_FRACS = (0.3, 0.5, 0.7)
DESIGNS = {"A": "15x2 CZ s2 auc equator +corr"}   # --designs adds more, e.g. B = weighted w2


def rank01(s):
    return rankdata(s) / len(s)


def qsvm_scores(xt, yt, xv, gamma_rel, c):
    gamma = gamma_rel / median_sq(xt)
    svm = SVC(kernel="precomputed", C=c).fit(gauss(xt, xt, gamma), yt)
    return scores_chunked(svm, xv, xt, gamma)


def subspace_qsvm(xt, yt, xv, gamma_rel, c, seed, bags, frac):
    """Random-subspace ensemble over the measured observables, like a forest's feature
    sampling: every member sees a bootstrap of the train rows and a random `frac` of the
    expectation values (all from the same circuits, so no extra chip time). (gamma, C) are
    the ones picked for the full design; gamma stays relative to each member's median."""
    rng = np.random.default_rng(2000 + seed)
    pos, neg = np.flatnonzero(yt == 1), np.flatnonzero(yt == 0)
    total = np.zeros(len(xv))
    for _ in range(bags):
        cols = np.sort(rng.choice(xt.shape[1], int(round(frac * xt.shape[1])), replace=False))
        idx = np.unique(np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]))
        total += rank01(qsvm_scores(xt[np.ix_(idx, cols)], yt[idx], xv[:, cols], gamma_rel, c))
    return total


def bagged_qsvm(xt, yt, xv, yv, folds, seed, bags, fracs=SUBSPACE_FRACS, rule="best"):
    pick = fit_and_score(xt, yt, _cv_w(yt), xv, yv, np.ones(len(yv)), folds=folds, rule=rule)
    g, c = pick["gamma_rel"], pick["C"]
    single = qsvm_scores(xt, yt, xv, g, c)
    subspace = {f: subspace_qsvm(xt, yt, xv, g, c, seed, bags, f) for f in fracs}
    rng = np.random.default_rng(1000 + seed)
    pos, neg = np.flatnonzero(yt == 1), np.flatnonzero(yt == 0)
    bag = np.zeros(len(xv))
    for _ in range(bags):
        idx = np.unique(np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]))
        bag += rank01(qsvm_scores(xt[idx], yt[idx], xv, g, c))
    return single, bag, subspace


def one_seed(seed, train_full, valid, enc, robust_stats, encs=None, bags=BAGS, fracs=SUBSPACE_FRACS, n_legit=1080,
             rule="best"):
    tr = pd.concat([train_full[train_full["Class"] == 1],
                    train_full[train_full["Class"] == 0].sample(n_legit, random_state=seed)])
    yt, yv = tr["Class"].to_numpy(), valid["Class"].to_numpy()
    folds = forward_folds(tr["Time"])
    spec = SPECS[DESIGN]
    xt, xv = analytic_one_layer(angles(tr, enc), spec), analytic_one_layer(angles(valid, enc), spec)
    pick = fit_and_score(xt, yt, _cv_w(yt), xv, yv, np.ones(len(yv)), folds=folds, rule=rule)
    g, c = pick["gamma_rel"], pick["C"]
    scores = {"QSVM": qsvm_scores(xt, yt, xv, g, c)}

    rng = np.random.default_rng(1000 + seed)
    pos, neg = np.flatnonzero(yt == 1), np.flatnonzero(yt == 0)
    bag = np.zeros(len(yv))
    for _ in range(BAGS):
        idx = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        idx = np.unique(idx)                      # duplicate rows add nothing to an SVM
        bag += rank01(qsvm_scores(xt[idx], yt[idx], xv, g, c))
    scores["QSVM bagged"] = bag

    med, iqr = robust_stats
    robust = lambda df: ((df[FEATURES] - med) / iqr).to_numpy()
    classical_inputs = {"random_forest": robust, "svm_rbf": lambda df: 2 * np.arctan(robust(df) / 2),
                        "logistic": lambda df: 2 * np.arctan(robust(df))}
    for name, transform in classical_inputs.items():
        make, grid = MODELS[name]
        x = transform(tr)
        params, _ = cv_pick(make, grid, x, yt, folds=folds, rule=rule, simpler=SIMPLER[name])
        scores[name] = score(make(params, x).fit(x, yt), transform(valid))

    folds_ = folds
    for label, (name, enc_) in (encs or {}).items():
        sp = SPECS[name]
        xt_, xv_ = design_features(angles(tr, enc_), sp), design_features(angles(valid, enc_), sp)
        single, bag, subspace = bagged_qsvm(xt_, yt, xv_, yv, folds_, seed, bags, fracs, rule)
        scores[f"QSVM {label}"], scores[f"QSVM {label} bagged x{bags}"] = single, bag
        for f, sc in subspace.items():
            scores[f"QSVM {label} subspace{f} x{bags}"] = sc
    combos = {name: s for name, s in scores.items()}
    for other in [k for k in scores if k.startswith("QSVM")] + ["svm_rbf", "logistic"]:
        combos[f"random_forest + {other}"] = rank01(scores["random_forest"]) + rank01(scores[other])
    return [{"seed": seed, "model": name, **metrics(yv, s)} for name, s in combos.items()]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, default=10)
    p.add_argument("--first-seed", type=int, default=0, help="seeds first-seed .. first-seed + seeds - 1")
    p.add_argument("--select", choices=["1se", "best"], default="1se",
                   help="hyperparameter selection: 1se (lock v3) or best mean fold AP (locks v1, v2)")
    p.add_argument("--jobs", type=int, default=8)
    p.add_argument("--designs", nargs="*", default=[], help="label=SPECS name, extra QSVM designs to bag")
    p.add_argument("--bags", type=int, default=BAGS)
    p.add_argument("--split", default="time_split", choices=["time_split", "random_split"])
    p.add_argument("--legit", type=int, default=1080, help="legitimate train rows per seed")
    p.add_argument("--subspace", nargs="*", type=float, default=list(SUBSPACE_FRACS))
    p.add_argument("--dedup", action="store_true",
                   help="sensitivity check: drop exact duplicate train rows (encoding stays fitted on all of train.csv)")
    p.add_argument("--out", default="runs/ensembles.csv")
    args = p.parse_args()
    train_full, valid = read_part(args.split, "train"), read_part(args.split, "valid")
    if args.dedup:
        before = train_full["Class"].value_counts()
        train_full = train_full.drop_duplicates(subset=FEATURES + ["Class"]).reset_index(drop=True)
        print(f"dedup: fraud {before[1]} -> {int(train_full.Class.sum())}, "
              f"legitimate {before[0]} -> {int((train_full.Class == 0).sum())}", flush=True)
    spec = SPECS[DESIGN]
    enc = fit_encoding(ROOT / "data/mlg-ulb/modeling" / args.split / "train.csv", spec["scale"], spec.get("order"),
                       spec["n"], spec["layers"], spec.get("equator", False), spec.get("weight_power"))
    q1, q3 = train_full[FEATURES].quantile(0.25), train_full[FEATURES].quantile(0.75)
    stats = (train_full[FEATURES].median(), q3 - q1)
    encs = {}
    for item in args.designs:
        label, name = item.split("=", 1)
        sp = SPECS[name]
        encs[label] = (name, fit_encoding(ROOT / "data/mlg-ulb/modeling" / args.split / "train.csv", sp["scale"], sp.get("order"),
                                          sp["n"], sp["layers"], sp.get("equator", False), sp.get("weight_power")))
    rows = Parallel(n_jobs=args.jobs)(delayed(one_seed)(s, train_full, valid, enc, stats, encs, args.bags,
                                                        tuple(args.subspace), args.legit, args.select)
                                      for s in range(args.first_seed, args.first_seed + args.seeds))
    df = pd.DataFrame([r for rr in rows for r in rr])
    df.to_csv(ROOT / args.out, index=False)
    summary = df.groupby("model")[["ap", "auc", "caught50", "caught100", "caught200"]].agg(["mean", "std"])
    print(summary.sort_values(("ap", "mean"), ascending=False).round(3).to_string())
    rf = df[df.model == "random_forest"].set_index("seed")
    print("\nseeds beating the random forest alone (AP / caught@100 win-tie):")
    for m in df.model.unique():
        if m == "random_forest":
            continue
        o = df[df.model == m].set_index("seed")
        print(f"  {m:32s} AP {int((o.ap > rf.ap).sum())}/{len(o)}  caught@100 "
              f"{int((o.caught100 > rf.caught100).sum())}-{int((o.caught100 == rf.caught100).sum())}")


if __name__ == "__main__":
    main()
