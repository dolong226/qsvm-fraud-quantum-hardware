"""Phases 2 and 3 of economic_plan (runs/locked_design.json): QSVM as a re-scorer of a classical
shortlist, and QSVM rank-averaged with a classical model over all rows.

Every choice is made on the time-forward folds of the train rows: each model is refit on the blocks
before a test block and scores that block (hyperparameters picked once on the same folds, the 1-SE
rule, as everywhere else); two models are combined by the equal-weight average of their ranks inside
the block; weighted AP is pooled over 3 seeds x 3 blocks. valid.csv only confirms.

QSVM features: the phase-1 decision of scripts/shot_budget.py (--subset, --shots), read from
runs/cache/shots/. QSVM valid scores are the 25-member bagged scores saved by shot_budget.py.

  venv-quafu/Scripts/python scripts/econ_combine.py --subset XYZ --shots 1024
"""

import argparse
import itertools

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import average_precision_score
from sklearn.svm import SVC

from classical_baseline import MODELS, SIMPLER, cv_pick, cv_weights, forward_folds, read_part, score
from economic_eval import money
from ensembles import rank01
from kernel_lab import gauss, median_sq
from shot_budget import BLOCKS, CACHE, PRICES, SUBSETS, cost, pick_on_folds
from encoding import FEATURES, ROOT

CLASSICAL = ("random_forest", "logistic", "svm_rbf")
SHORTLISTS = (100, 200, 500)


def transforms(train_full):
    q1, q3 = train_full[FEATURES].quantile(0.25), train_full[FEATURES].quantile(0.75)
    med, iqr = train_full[FEATURES].median(), q3 - q1
    robust = lambda df: ((df[FEATURES] - med) / iqr).to_numpy()
    return {"random_forest": robust, "logistic": lambda df: 2 * np.arctan(robust(df)),
            "svm_rbf": lambda df: 2 * np.arctan(robust(df) / 2)}


def qsvm_fit_score(xt, yt, xv, g, c):
    gamma = g / median_sq(xt)
    return SVC(kernel="precomputed", C=c).fit(gauss(xt, xt, gamma), yt).decision_function(gauss(xv, xt, gamma))


def one_seed(seed, tr, valid, xq_t, tf, args):
    yt = tr["Class"].to_numpy()
    folds = forward_folds(tr["Time"])
    w = cv_weights(yt)
    oof = {}                                   # model -> list of fold score arrays (aligned with folds)
    vscores = {}
    g, c, _ = pick_on_folds(xq_t, yt, folds)
    oof["QSVM"] = [qsvm_fit_score(xq_t[a], yt[a], xq_t[b], g, c) for a, b in folds]
    vscores["QSVM"] = np.load(CACHE / f"valid_scores_{args.subset}_S{args.shots}_seed{seed}.npy").astype(float)
    for name in CLASSICAL:
        make, grid = MODELS[name]
        x = tf[name](tr)
        params, _ = cv_pick(make, grid, x, yt, folds=folds, rule="1se", simpler=SIMPLER[name])
        oof[name] = [score(make(params, x[a]).fit(x[a], yt[a]), x[b]) for a, b in folds]
        vscores[name] = score(make(params, x).fit(x, yt), tf[name](valid))
    cv_rows = []
    models = list(oof)
    combos = [(m,) for m in models] + list(itertools.combinations(models, 2))
    for combo in combos:
        for i, (_, b) in enumerate(folds):
            s = sum(rank01(oof[m][i]) for m in combo)
            cv_rows.append({"seed": seed, "fold": i, "combo": " + ".join(combo),
                            "ap": average_precision_score(yt[b], s, sample_weight=w[b])})
    return cv_rows, vscores


def shortlist(stage1, second, k):
    """top k rows of stage1, re-ordered by the rank average (inside the shortlist) of stage1 and second."""
    order = np.argsort(-stage1, kind="stable")
    top = order[:k]
    out = rank01(stage1) - 2.0                                  # below every shortlisted row
    out[top] = rank01(stage1[top]) + rank01(second[top])
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--subset", default="XYZ", choices=list(SUBSETS))
    p.add_argument("--shots", type=int, default=0, help="0 = noiseless")
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--jobs", type=int, default=3)
    p.add_argument("--out", default="runs/econ_combine")
    args = p.parse_args()
    train_full, valid = read_part("time_split", "train"), read_part("time_split", "valid")
    tf = transforms(train_full)
    seeds = list(range(args.seeds))
    trs = {s: pd.concat([train_full[train_full["Class"] == 1],
                         train_full[train_full["Class"] == 0].sample(2160, random_state=s)]) for s in seeds}
    ids = np.load(CACHE / "train_record_id.npy")
    feats = np.load(CACHE / f"train_S{args.shots}.npy") if args.shots else None
    if feats is None:
        from eval_hw_valid import SPEC
        from encoding import angles, fit_encoding
        from kernel_lab import SPECS, analytic_one_layer
        sp = SPECS[SPEC]
        enc = fit_encoding(ROOT / "data/mlg-ulb/modeling/time_split/train.csv", sp["scale"], sp["order"], sp["n"],
                           sp["layers"], sp["equator"], sp["weight_power"])
        union = pd.concat(trs.values()).drop_duplicates("record_id")
        assert np.array_equal(union["record_id"].to_numpy(), ids)
        feats = analytic_one_layer(angles(union, enc), sp)
    cols = np.concatenate([np.arange(87)[BLOCKS[b]] for b in SUBSETS[args.subset]])
    pos = pd.Series(np.arange(len(ids)), index=ids)
    res = Parallel(n_jobs=min(args.jobs, len(seeds)))(
        delayed(one_seed)(s, trs[s], valid, feats[pos.loc[trs[s]["record_id"]].to_numpy()][:, cols].astype(float), tf, args)
        for s in seeds)
    cv = pd.DataFrame([r for rr, _ in res for r in rr])
    cv.to_csv(ROOT / f"{args.out}_cv.csv", index=False)
    yv, amount = valid["Class"].to_numpy(), valid["Amount"].to_numpy()
    usd = cost(args.subset, args.shots or 4096, PRICES["Rigetti Cepheus"])

    pooled = cv.groupby("combo").ap.agg(["mean", "std", "count"])
    pooled["se"] = pooled["std"] / np.sqrt(pooled["count"])
    print(f"QSVM features: {args.subset}, shots {args.shots or 'noiseless'}, {usd:.2f} USD per transaction (Rigetti)")
    print("\npooled CV AP (3 seeds x 3 time-forward blocks):")
    print(pooled.sort_values("mean", ascending=False).round(4).to_string())

    singles = pooled.loc[list(CLASSICAL)].sort_values("mean", ascending=False)
    partner = max(CLASSICAL, key=lambda m: pooled.loc[" + ".join(("QSVM", m)), "mean"])
    pair = " + ".join(sorted(singles.index[:2], key=lambda m: CLASSICAL.index(m)))
    q_pair = "QSVM + " + partner
    diff = []
    for (seed, fold), g in cv.groupby(["seed", "fold"]):
        a = g.set_index("combo").ap
        diff.append(a[q_pair] - a[pair])
    diff = np.array(diff)
    print(f"\nphase 3: partner {partner}; control (two best classical) {pair}")
    print(f"  CV AP {q_pair} - {pair}: {diff.mean():+.4f} (SE {diff.std(ddof=1) / np.sqrt(len(diff)):.4f}, "
          f"better in {(diff > 0).sum()}/{len(diff)} blocks)")

    rows = []
    for seed, (_, vs) in zip(seeds, res):
        r = {m: rank01(s) for m, s in vs.items()}
        combos = {m: vs[m] for m in vs}
        combos[q_pair] = r["QSVM"] + r[partner]
        combos[pair] = sum(r[m] for m in pair.split(" + "))
        for m in CLASSICAL:
            for k in SHORTLISTS:
                combos[f"{m} top{k} + QSVM"] = shortlist(vs[m], vs["QSVM"], k)
                other = max((x for x in CLASSICAL if x != m), key=lambda x: pooled.loc[x, "mean"])
                combos[f"{m} top{k} + {other}"] = shortlist(vs[m], vs[other], k)
        for name, s in combos.items():
            rows.append({"seed": seed, "model": name, "valid_ap": average_precision_score(yv, s),
                         **{k: v for k, v in money(yv, amount, s).items() if k.startswith("caught_amount")}})
    val = pd.DataFrame(rows)
    val.to_csv(ROOT / f"{args.out}_valid.csv", index=False)
    cols_m = ["valid_ap", "caught_amount@50", "caught_amount@100", "caught_amount@200"]
    summary = val.groupby("model")[cols_m].mean()
    print("\nphase 3 on valid (mean of seeds):")
    print(summary.loc[["QSVM", *CLASSICAL, q_pair, pair]].round(3).to_string())
    print(f"\nphase 2 on valid: shortlist of stage 1 re-ordered with QSVM vs with the other best classical; "
          f"hardware cost of a shortlist = K x {usd:.2f} USD")
    for m in CLASSICAL:
        keys = [m] + [x for k in SHORTLISTS for x in summary.index if x.startswith(f"{m} top{k} ")]
        t = summary.loc[keys, cols_m].copy()
        t["gain@50 vs stage1"] = t["caught_amount@50"] - summary.loc[m, "caught_amount@50"]
        t["gain@100 vs stage1"] = t["caught_amount@100"] - summary.loc[m, "caught_amount@100"]
        t["hardware_usd"] = [0 if x == m or "QSVM" not in x else int(x.split("top")[1].split()[0]) * usd for x in keys]
        print(t.round(1).to_string())
        print()


if __name__ == "__main__":
    main()
