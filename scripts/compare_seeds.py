"""Is the quantum kernel's edge over the classical SVM stable across training subsets?

For each seed: all 360 fraud rows of train.csv + a different random 1080 legitimate rows.
Every model trains on exactly those rows, picks hyperparameters by the same weighted CV
(kernel_lab.fit_and_score / classical_baseline.cv_pick), and is scored on the full
valid.csv. Results are paired by seed, so "quantum beats X" is counted seed by seed.

Noiseless quantum features (analytic for the one-layer design). The test set is not used.

  venv-quafu/Scripts/python scripts/compare_seeds.py --seeds 10
"""

from pathlib import Path
import argparse
import json

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

from classical_baseline import MODELS, cv_pick, forward_folds, random_folds, read_part, score
from encoding import FEATURES, ROOT, angles, feature_strength, fit_encoding
from kernel_lab import SPECS, analytic_one_layer, fit_and_score, simulate_batch


SPLIT = "time_split"
RUN_CLASSICAL = True
WEIGHTED_CLASSICAL = False
QUANTUM = ["15x2 CZ s2 auc (chip)", "15x2 CZ s1 auc +corr", "15x2 noCZ s2 auc"]
EQUATOR = ["15x2 CZ s2 auc (chip)", "15x2 CZ s1 auc equator", "15x2 CZ s2 auc equator +corr",
           "15x2 noCZ s2 auc equator"]


def caught(y, s, k):
    return int(y[np.argsort(-s, kind="stable")[:k]].sum())


def metrics(y, s):
    return {"ap": average_precision_score(y, s), "auc": roc_auc_score(y, s),
            "caught50": caught(y, s, 50), "caught100": caught(y, s, 100), "caught200": caught(y, s, 200)}


def one_seed(seed, train_full, valid, encodings, fold_kind, n_fraud=360, n_legit=1080):
    fraud = train_full[train_full["Class"] == 1]
    fraud = fraud if n_fraud >= len(fraud) else fraud.sample(n_fraud, random_state=seed)
    legit = train_full[train_full["Class"] == 0].sample(n_legit, random_state=seed)
    tr = pd.concat([fraud, legit])
    yt, yv = tr["Class"].to_numpy(), valid["Class"].to_numpy()
    folds = forward_folds(tr["Time"]) if fold_kind == "forward" else random_folds(yt, repeats=3)
    rows = []
    for name in QUANTUM:
        spec, enc = SPECS[name], encodings[name]
        feats = analytic_one_layer if spec["layers"] == [["ry", "rz"]] else simulate_batch
        xt, xv = feats(angles(tr, enc), spec), feats(angles(valid, enc), spec)
        r = fit_and_score(xt, yt, _cv_w(yt), xv, yv, np.ones(len(yv)), folds=folds)
        # fit_and_score scores with weighted_metrics; recompute the plain metrics on full valid
        rows.append({"seed": seed, "model": f"QSVM {name}", "cv_ap": r["cv_ap"],
                     "params": f"g={r['gamma_rel']} C={r['C']}",
                     **_refit_quantum(xt, yt, xv, yv, r["gamma_rel"], r["C"])})
    med, iqr = encodings["robust_center"], encodings["robust_scale"]
    robust = lambda df: ((df[FEATURES] - med) / iqr).to_numpy()
    inputs = {"robust": robust, "angle s=1": lambda df: 2 * np.arctan(robust(df)),
              "angle s=2": lambda df: 2 * np.arctan(robust(df) / 2)}
    if WEIGHTED_CLASSICAL:
        # the quantum side's feature weights, applied to the classical kernel and linear models
        # (a random forest does not change under per-feature scaling, so it is left out)
        strength = encodings["strength"]
        top = max(strength.values())
        inputs = {}
        for pw in (0.5, 1, 2):
            w = np.array([max(0.1, (strength[f] / top) ** pw) for f in FEATURES])
            inputs[f"angle s=2 w{pw}"] = lambda df, w=w: 2 * np.arctan(robust(df) * w / 2)
            inputs[f"robust w{pw}"] = lambda df, w=w: robust(df) * w
    for input_name, transform in (inputs.items() if RUN_CLASSICAL else []):
        for model_name, (make, grid) in MODELS.items():
            if WEIGHTED_CLASSICAL and model_name == "random_forest":
                continue
            x = transform(tr)
            params, cv_ap = cv_pick(make, grid, x, yt, folds=folds)
            model = make(params, x).fit(x, yt)
            rows.append({"seed": seed, "model": f"{model_name} ({input_name})", "cv_ap": cv_ap,
                         "params": str(params),
                         **metrics(yv, score(model, transform(valid)))})
    return rows


def _cv_w(y):
    from design_search import FRAUD_SHARE
    return np.where(y == 1, 1.0, (1 - FRAUD_SHARE) / FRAUD_SHARE * y.sum() / (len(y) - y.sum()))


def _refit_quantum(xt, yt, xv, yv, gamma_rel, c):
    from sklearn.svm import SVC
    from kernel_lab import gauss, median_sq, scores_chunked
    gamma = gamma_rel / median_sq(xt)
    svm = SVC(kernel="precomputed", C=c).fit(gauss(xt, xt, gamma), yt)
    return metrics(yv, scores_chunked(svm, xv, xt, gamma))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, default=10)
    p.add_argument("--jobs", type=int, default=8)
    p.add_argument("--out", default="runs/compare_seeds.csv")
    p.add_argument("--folds", choices=["random", "forward"], default="random",
                   help="hyperparameter selection: repeated stratified CV or time-forward folds")
    p.add_argument("--quantum", choices=["first", "equator"], default="first", help="which QSVM list to run")
    p.add_argument("--no-classical", action="store_true")
    p.add_argument("--weighted-classical", action="store_true",
                   help="classical SVM/logistic on feature-weighted inputs (same weights as the QSVM)")
    p.add_argument("--fraud", type=int, default=360, help="fraud rows per seed (360 = all)")
    p.add_argument("--legit", type=int, default=1080, help="legitimate rows per seed")
    p.add_argument("--quantum-names", nargs="*", help="explicit SPECS names, overrides --quantum")
    args = p.parse_args()
    global QUANTUM, RUN_CLASSICAL, WEIGHTED_CLASSICAL
    WEIGHTED_CLASSICAL = args.weighted_classical
    QUANTUM = args.quantum_names or (EQUATOR if args.quantum == "equator" else QUANTUM)
    RUN_CLASSICAL = not args.no_classical

    train_full, valid = read_part(SPLIT, "train"), read_part(SPLIT, "valid")
    train_csv = ROOT / "data/mlg-ulb/modeling" / SPLIT / "train.csv"
    encodings = {name: fit_encoding(train_csv, SPECS[name]["scale"], SPECS[name].get("order"),
                                    SPECS[name]["n"], SPECS[name]["layers"], SPECS[name].get("equator", False),
                                    SPECS[name].get("weight_power"))
                 for name in QUANTUM}
    q1, q3 = train_full[FEATURES].quantile(0.25), train_full[FEATURES].quantile(0.75)
    encodings["robust_center"], encodings["robust_scale"] = train_full[FEATURES].median(), q3 - q1
    encodings["strength"] = feature_strength(train_full)

    rows = Parallel(n_jobs=args.jobs, verbose=5)(
        delayed(one_seed)(seed, train_full, valid, encodings, args.folds, args.fraud, args.legit)
        for seed in range(args.seeds))
    df = pd.DataFrame([r for seed_rows in rows for r in seed_rows])
    df.to_csv(ROOT / args.out, index=False)

    summary = df.groupby("model")[["ap", "auc", "caught50", "caught100", "caught200"]].agg(["mean", "std"])
    print(summary.sort_values(("ap", "mean"), ascending=False).round(3).to_string())
    for q in [m for m in df["model"].unique() if m.startswith("QSVM")]:
        qa = df[df["model"] == q].set_index("seed")
        print(f"\n{q}: seeds where it beats ... (AP / caught@100)")
        for m in [m for m in df["model"].unique() if not m.startswith("QSVM")]:
            ca = df[df["model"] == m].set_index("seed")
            print(f"  {m:28s} AP {int((qa['ap'] > ca['ap']).sum())}/{len(qa)}  "
                  f"caught@100 {int((qa['caught100'] > ca['caught100']).sum())}/{len(qa)} "
                  f"(ties {int((qa['caught100'] == ca['caught100']).sum())})")


if __name__ == "__main__":
    main()
