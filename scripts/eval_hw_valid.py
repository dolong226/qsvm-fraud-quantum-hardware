"""Locked design on hardware: score the valid sample with features measured on the chip.

The QSVM (runs/locked_design.json) is trained on noiseless features of the train rows
(360 fraud + first 2160 legitimate rows of the seed-42 order), as the train rows have not
been measured on a chip yet. The same model then scores the 500 valid rows three ways:
  ideal       noiseless expectation values of the same circuits
  chip raw    expectation values from the chip's counts
  chip RO     chip counts with readout errors undone (per-qubit 2x2 / per-pair 4x4 inverse
              of the assignment matrices from the all-|0> / all-|1> calibration circuits)
The classical models train on the same rows. Valid rows are weighted (weight column), so
metrics estimate the full valid.csv; the paired bootstrap of chip - ideal uses the same rows.

  venv-quafu/Scripts/python scripts/eval_hw_valid.py runs/qi/tuna17-locked-valid500
"""

from pathlib import Path
import argparse
import json

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from classical_baseline import MODELS, SIMPLER, cv_pick, forward_folds, read_part, score, weighted_metrics
from compare_seeds import _cv_w
from ensembles import qsvm_scores
from encoding import FEATURES, ROOT, angles, fit_encoding
from kernel_lab import SPECS, analytic_one_layer, fit_and_score

LOCKED = ROOT / "runs/locked_design.json"
SPEC = json.loads(LOCKED.read_text(encoding="utf-8"))["design"]["spec_name"]   # current locked design


def train_rows(train_full, n_legit=2160, seed=42):
    fraud = train_full[train_full["Class"] == 1]
    legit = train_full[train_full["Class"] == 0].sample(frac=1, random_state=seed).head(n_legit)
    return pd.concat([fraud, legit])


def assignment(results, n):
    """Per-qubit 2x2 readout matrices A[k][measured, prepared], averaged over calibrations."""
    a = np.zeros((n, 2, 2))
    for prepared in (0, 1):
        runs = [r["counts"] for key, r in results.items() if key.startswith(f"cal{prepared}_")]
        for counts in runs:
            shots = sum(counts.values())
            for k in range(n):
                ones = sum(c for b, c in counts.items() if b[-1 - k] == "1") / shots
                a[k, 1, prepared] += ones / len(runs)
                a[k, 0, prepared] += (1 - ones) / len(runs)
    return a


def chip_features(counts, n, a=None):
    """<Z_k> and <Z_k Z_k+1> of one basis' counts (bit k at position -1-k); with a, readout-corrected."""
    shots = sum(counts.values())
    bits = np.array([[int(b[-1 - k]) for k in range(n)] for b in counts])
    w = np.array(list(counts.values())) / shots
    singles, pairs = [], []
    for k in range(n):
        p = np.array([w[bits[:, k] == 0].sum(), w[bits[:, k] == 1].sum()])
        if a is not None:
            p = np.linalg.solve(a[k], p)
        singles.append(p[0] - p[1])
    for k in range(n - 1):
        p = np.array([w[(bits[:, k] == i) & (bits[:, k + 1] == j)].sum() for i in (0, 1) for j in (0, 1)])
        if a is not None:
            p = np.linalg.solve(np.kron(a[k], a[k + 1]), p)
        pairs.append(p[0] - p[1] - p[2] + p[3])
    return np.array(singles), np.array(pairs)


def chip_matrix(run_dir, record_ids, n, corrected):
    results = {}
    for line in (run_dir / "results.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if r["ok"]:
            results[r["key"]] = r
    a = assignment({k: r for k, r in results.items()}, n) if corrected else None
    rows, kept = [], []
    for rid in record_ids:
        keys = [f"{rid}|{b}" for b in "XYZ"]
        if not all(k in results for k in keys):
            continue
        parts = [chip_features(results[k]["counts"], n, a) for k in keys]
        rows.append(np.concatenate([p[0] for p in parts] + [p[1] for p in parts]))
        kept.append(rid)
    return np.array(rows), kept


def paired_boot(y, w, s1, s2, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    diffs = []
    for _ in range(n_boot):
        i = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        diffs.append(average_precision_score(y[i], s1[i], sample_weight=w[i])
                     - average_precision_score(y[i], s2[i], sample_weight=w[i]))
    return np.percentile(diffs, [2.5, 50, 97.5])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run_dir", type=Path)
    p.add_argument("--bags", type=int, default=25)
    p.add_argument("--spec", default=SPEC, help="kernel_lab SPECS name the run was measured with")
    p.add_argument("--select", choices=["1se", "best"], default="1se", help="1se: lock v3; best: locks v1, v2")
    args = p.parse_args()
    run_dir = ROOT / args.run_dir
    sp = SPECS[args.spec]
    train_full, valid_full = read_part("time_split", "train"), read_part("time_split", "valid")
    enc = fit_encoding(ROOT / "data/mlg-ulb/modeling/time_split/train.csv", sp["scale"], sp["order"], sp["n"],
                       sp["layers"], sp["equator"], sp["weight_power"])
    tr = train_rows(train_full)
    samples = pd.read_csv(run_dir / "samples.csv")
    raw, kept = chip_matrix(run_dir, samples["record_id"].astype(str), sp["n"], corrected=False)
    ro, _ = chip_matrix(run_dir, samples["record_id"].astype(str), sp["n"], corrected=True)
    va = samples[samples["record_id"].astype(str).isin(kept)].copy()
    va["order"] = va["record_id"].astype(str).map({k: i for i, k in enumerate(kept)})
    va = va.sort_values("order")
    va_rows = va[["record_id", "weight"]].merge(valid_full, on="record_id", validate="1:1")
    yv, wv = va_rows["Class"].to_numpy(), va_rows["weight"].to_numpy()
    print(f"{len(va_rows)} valid rows measured on the chip ({int(yv.sum())} fraud)")

    xt = analytic_one_layer(angles(tr, enc), sp)
    ideal = analytic_one_layer(angles(va_rows, enc), sp)
    yt = tr["Class"].to_numpy()
    folds = forward_folds(tr["Time"])
    pick = fit_and_score(xt, yt, _cv_w(yt), xt[:10], yt[:10], np.ones(10), folds=folds, rule=args.select)
    g, c = pick["gamma_rel"], pick["C"]
    print(f"QSVM picked gamma_rel={g}, C={c} on time-forward folds")

    scores = {}
    for label, xv in (("ideal", ideal), ("chip raw", raw), ("chip RO-corrected", ro)):
        scores[f"QSVM {label}"] = qsvm_scores(xt, yt, xv, g, c)
        scores[f"QSVM bagged x{args.bags} {label}"] = _bag(xt, yt, xv, g, c, args.bags)

    med, iqr = train_full[FEATURES].median(), train_full[FEATURES].quantile(0.75) - train_full[FEATURES].quantile(0.25)
    robust = lambda df: ((df[FEATURES] - med) / iqr).to_numpy()
    for name, transform in (("random_forest", robust), ("logistic", lambda df: 2 * np.arctan(robust(df))),
                            ("svm_rbf", lambda df: 2 * np.arctan(robust(df) / 2))):
        make, grid = MODELS[name]
        x = transform(tr)
        params, _ = cv_pick(make, grid, x, yt, folds=folds, rule=args.select, simpler=SIMPLER[name])
        scores[name] = score(make(params, x).fit(x, yt), transform(va_rows))

    rows = []
    for name, s in scores.items():
        m = weighted_metrics(yv, s, wv, n_boot=1000)
        rows.append({"model": name, **m})
        print(f"{name:32s} AP {m['ap']:.3f} [{m['ap_lo']:.2f},{m['ap_hi']:.2f}]  AUC {m['roc_auc']:.3f}  "
              f"caught@50 {m['caught@50']:.0f} @100 {m['caught@100']:.0f} @200 {m['caught@200']:.0f}")
    for label in ("chip raw", "chip RO-corrected"):
        lo, mid, hi = paired_boot(yv, wv, scores[f"QSVM bagged x{args.bags} {label}"], scores[f"QSVM bagged x{args.bags} ideal"])
        print(f"AP({label}) - AP(ideal), bagged: {mid:+.3f} [{lo:+.3f}, {hi:+.3f}]")
    for opp in ("random_forest", "logistic", "svm_rbf"):
        lo, mid, hi = paired_boot(yv, wv, scores[f"QSVM bagged x{args.bags} chip RO-corrected"], scores[opp])
        print(f"AP(QSVM chip RO bagged) - AP({opp}): {mid:+.3f} [{lo:+.3f}, {hi:+.3f}]")
    pd.DataFrame(rows).to_csv(run_dir / "eval_hw_valid.csv", index=False)


def _bag(xt, yt, xv, g, c, bags, seed=0):
    from ensembles import rank01
    rng = np.random.default_rng(1000 + seed)
    pos, neg = np.flatnonzero(yt == 1), np.flatnonzero(yt == 0)
    total = np.zeros(len(xv))
    for _ in range(bags):
        idx = np.unique(np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]))
        total += rank01(qsvm_scores(xt[idx], yt[idx], xv, g, c))
    return total


if __name__ == "__main__":
    main()
