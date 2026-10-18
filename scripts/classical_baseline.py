"""Classical baselines under the same protocol as the quantum kernels (kernel_lab.py).

Train rows: runs/samples/<split>_seed<seed>_v2.csv, nested subsets by rank
  128 + 384, 256 + 768, 360 + 1080 (fraud + legitimate), the learning curve.
Hyperparameters: repeated 4-fold CV on those rows only, legitimate rows weighted so the
fraud share is the real 0.21% of train.csv (same weights as kernel_lab.py).
Scored on the full valid.csv (development). With --test, also on the weighted test sample
the chips measure, and on the full test.csv: run that once, at the end.

Inputs:  robust  z = (x - median) / IQR, fit on the full train.csv
         angle   theta = 2*arctan(z / s), the numbers the circuits receive (s = 1, 2)
Ceiling: random forest on the full train.csv (170,888 rows), reported, not an opponent.

  venv-quafu/Scripts/python scripts/classical_baseline.py
"""

from pathlib import Path
import argparse
import itertools
import json

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.svm import SVC


ROOT = Path(__file__).resolve().parents[1]
FEATURES = ["Time", *[f"V{i}" for i in range(1, 29)], "Amount"]
ALERTS = (50, 100, 200)
FRAUD_SHARE = 360 / 170888
SIZES = ((128, 384), (256, 768), (360, 1080))


def weighted_metrics(y, score, w, n_boot=1000, seed=0):
    y, score, w = map(np.asarray, (y, score, w))
    order = np.argsort(-score, kind="stable")
    cum_w = np.cumsum(w[order])
    out = {
        "ap": average_precision_score(y, score, sample_weight=w),
        "roc_auc": roc_auc_score(y, score, sample_weight=w),
    }
    for n in ALERTS:
        out[f"caught@{n}"] = float(np.sum((w[order] * y[order])[cum_w <= n]))
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    boots = []
    for _ in range(n_boot):
        idx = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        boots.append(average_precision_score(y[idx], score[idx], sample_weight=w[idx]))
    out["ap_lo"], out["ap_hi"] = np.percentile(boots, [2.5, 97.5]).tolist()
    return out


def read_part(split, part):
    data_dir = ROOT / "data/mlg-ulb/modeling" / split
    df = pd.read_csv(data_dir / f"{part}.csv")
    df.insert(0, "record_id", pd.read_csv(data_dir / f"{part}_ids.csv")["record_id"])
    return df


def cv_weights(y):
    return np.where(y == 1, 1.0, (1 - FRAUD_SHARE) / FRAUD_SHARE * y.sum() / (len(y) - y.sum()))


def forward_folds(times, n_chunks=5, first_test=2):
    """Time-ordered folds: cut the rows into n_chunks equal blocks by Time, train on all
    blocks before block i, test on block i (i = first_test .. n_chunks-1). Mimics valid.csv,
    which comes after train.csv in time."""
    order = np.argsort(np.asarray(times), kind="stable")
    chunks = np.array_split(order, n_chunks)
    return [(np.concatenate(chunks[:i]), chunks[i]) for i in range(first_test, n_chunks)]


def random_folds(y, repeats=5):
    return list(RepeatedStratifiedKFold(n_splits=4, n_repeats=repeats, random_state=0).split(y, y))


# Simplest first, for the one-standard-error rule: smaller C (stronger regularisation),
# smaller relative gamma (smoother kernel), larger forest leaves.
SIMPLER = {"logistic": lambda p: p, "svm_rbf": lambda p: (p[1], p[0]), "random_forest": lambda p: (-p[0],),
           "svm": lambda p: (p[1], p[0])}                    # (gamma_rel, C) grids of the kernel SVMs


def select(results, rule="1se", simpler=None):
    """Pick a grid point from [(params, fold_aps), ...]; returns (params, mean_ap).
    best  highest mean fold AP (selection of locks v1 and v2)
    1se   one-standard-error rule (Hastie, Tibshirani, Friedman, The Elements of Statistical
          Learning, 2nd ed., sec. 7.10): among the points whose mean is at least the best mean
          minus one standard error of the best point (sd of its fold APs / sqrt(folds)), the
          simplest by `simpler` (lock v3, 2026-10-18)."""
    means = [float(np.mean(a)) for _, a in results]
    top = int(np.argmax(means))
    if rule == "best" or simpler is None:
        return results[top][0], means[top]
    if rule != "1se":
        raise ValueError(f"unknown selection rule {rule}")
    a = np.asarray(results[top][1])
    se = a.std(ddof=1) / np.sqrt(len(a)) if len(a) > 1 else 0.0
    ok = [i for i, m in enumerate(means) if m >= means[top] - se]
    i = min(ok, key=lambda i: simpler(results[i][0]))
    return results[i][0], means[i]


def cv_pick(make, grid, x, y, repeats=5, folds=None, rule="best", simpler=None):
    """Grid point by weighted CV average precision (see select); returns (params, cv_ap).
    folds: list of (train_idx, test_idx); default repeated stratified 4-fold."""
    w = cv_weights(y)
    folds = folds if folds is not None else random_folds(y, repeats)
    results = []
    for params in grid:
        aps = []
        for tr, te in folds:
            model = make(params, x[tr]).fit(x[tr], y[tr])
            aps.append(average_precision_score(y[te], score(model, x[te]), sample_weight=w[te]))
        results.append((params, aps))
    return select(results, rule, simpler)


def score(model, x):
    return model.decision_function(x) if hasattr(model, "decision_function") else model.predict_proba(x)[:, 1]


def median_sq(x):
    sub = x[:2000]
    return np.median(((sub[:, None] - sub[None]) ** 2).sum(-1) / 2)


MODELS = {
    "logistic": (lambda p, x: LogisticRegression(C=p[0], max_iter=5000), [(c,) for c in (0.01, 0.1, 1, 10)]),
    # gamma relative to the median squared distance, the same grid as the quantum kernels
    "svm_rbf": (lambda p, x: SVC(kernel="rbf", C=p[1], gamma=p[0] / (2 * median_sq(x))),
                list(itertools.product((0.25, 0.5, 1, 2, 4), (0.1, 1, 10)))),
    "random_forest": (lambda p, x: RandomForestClassifier(300, min_samples_leaf=p[0], random_state=0, n_jobs=4),
                      [(1,), (2,), (5,)]),
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split", default="time_split")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--test", action="store_true", help="also score the test set (final, once)")
    args = p.parse_args()

    samples = pd.read_csv(ROOT / "runs/samples" / f"{args.split}_seed{args.seed}_v2.csv")
    train_full, valid = read_part(args.split, "train"), read_part(args.split, "valid")
    q1, med, q3 = (train_full[FEATURES].quantile(q) for q in (0.25, 0.5, 0.75))
    robust = lambda df: ((df[FEATURES] - med) / (q3 - q1)).to_numpy()
    inputs = {"robust": robust,
              "angle s=1": lambda df: 2 * np.arctan(robust(df)),
              "angle s=2": lambda df: 2 * np.arctan(robust(df) / 2)}
    tr_all = samples[samples["part"] == "train"].merge(train_full.drop(columns="Class"), on="record_id", validate="1:1")
    evals = {"valid (full)": (valid, np.ones(len(valid)))}
    if args.test:
        test = read_part(args.split, "test")
        ts = samples[samples["part"] == "test"].merge(test.drop(columns="Class"), on="record_id", validate="1:1")
        evals["test (chip sample)"] = (ts, ts["weight"].to_numpy())
        evals["test (full)"] = (test, np.ones(len(test)))

    rows = []
    for (n_fraud, n_legit), (input_name, transform), (model_name, (make, grid)) in itertools.product(
            SIZES, inputs.items(), MODELS.items()):
        tr = tr_all[((tr_all["Class"] == 1) & (tr_all["rank"] < n_fraud)) |
                    ((tr_all["Class"] == 0) & (tr_all["rank"] < n_legit))]
        x, y = transform(tr), tr["Class"].to_numpy()
        params, cv_ap = cv_pick(make, grid, x, y)
        model = make(params, x).fit(x, y)
        for eval_name, (df, w) in evals.items():
            m = weighted_metrics(df["Class"], score(model, transform(df)), w, n_boot=300)
            rows.append({"train_fraud": n_fraud, "train_legit": n_legit, "input": input_name, "model": model_name,
                         "params": json.dumps(params), "cv_ap": cv_ap, "eval": eval_name, **m})
            print(f"{n_fraud:3d}+{n_legit:<4d} {input_name:9s} {model_name:13s} {eval_name:18s} "
                  f"AP {m['ap']:.3f} [{m['ap_lo']:.2f},{m['ap_hi']:.2f}] AUC {m['roc_auc']:.3f} "
                  f"caught@100 {m['caught@100']:.0f}", flush=True)

    full = RandomForestClassifier(300, random_state=0, n_jobs=4, min_samples_leaf=2)
    full.fit(robust(train_full), train_full["Class"])
    for eval_name, (df, w) in evals.items():
        m = weighted_metrics(df["Class"], score(full, robust(df)), w, n_boot=300)
        rows.append({"train_fraud": 360, "train_legit": 170528, "input": "robust",
                     "model": "random_forest full train (ceiling)", "params": "{}", "cv_ap": None, "eval": eval_name, **m})
        print(f"ceiling RF full train {eval_name:18s} AP {m['ap']:.3f} AUC {m['roc_auc']:.3f} caught@100 {m['caught@100']:.0f}")

    out = ROOT / "runs/classical" / f"{args.split}_seed{args.seed}_v2{'_test' if args.test else ''}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(out.relative_to(ROOT))


if __name__ == "__main__":
    main()
