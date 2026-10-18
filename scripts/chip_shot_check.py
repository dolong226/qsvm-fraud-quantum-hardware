"""Shot budget on real chip data: does the QSVM keep its quality when each circuit has only S shots?

Taking S of the 4,096 recorded shots of a circuit at random, without replacement, is statistically the same
as measuring that circuit with S shots on the same chip at the same time, so every real effect is in: the
chip's shrinkage of each observable, readout errors and their correction, the weak qubits. For the Tuna-17
train rows measured so far (runs/qi/tuna17-locked-train-w2), features are rebuilt from subsampled counts
(readout correction from the full calibration circuits), then the locked pipeline is scored by time-forward
CV on those rows: (gamma_rel, C) by the 1-SE rule, pooled fold AP. Three random subsamples per shot level.
The same rows with noiseless closed-form features are the reference.

  venv-quafu/Scripts/python scripts/chip_shot_check.py
"""

import json

import numpy as np
import pandas as pd

from classical_baseline import SIMPLER, forward_folds, read_part, select
from encoding import ROOT, angles, fit_encoding
from eval_chip_trained import SPEC
from eval_hw_valid import assignment, chip_features
from kernel_lab import SPECS, analytic_one_layer
from kernel_opt import fold_aps

RUN = ROOT / "runs/qi/tuna17-locked-train-w2"
N = 15
SHOTS = (4096, 1024, 256, 64)
REPS = 3


def subsample(counts, s, rng):
    keys = list(counts)
    draws = rng.multivariate_hypergeometric(np.array([counts[k] for k in keys]), s)
    return {k: int(c) for k, c in zip(keys, draws) if c}


def features(results, ids, a, s, rng):
    rows = []
    for rid in ids:
        parts = []
        for b in "XYZ":
            c = results[f"{rid}|{b}"]["counts"]
            parts.append(chip_features(c if s >= sum(c.values()) else subsample(c, s, rng), N, a))
        rows.append(np.concatenate([p[0] for p in parts] + [p[1] for p in parts]))
    return np.array(rows)


def cv_ap(x, y, folds):
    cv = fold_aps([x] * len(folds), y, folds)
    (g, c), _ = select(list(cv.items()), "1se", SIMPLER["svm"])
    return float(np.mean(cv[(g, c)])), g, c


def main():
    results = {}
    for line in (RUN / "results.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if r["ok"]:
            results[r["key"]] = r
    a = assignment(results, N)
    samples = pd.read_csv(RUN / "samples.csv")
    ids = [str(r) for r in samples["record_id"] if all(f"{r}|{b}" in results for b in "XYZ")]
    train = read_part("time_split", "train")
    rows = train.assign(record_id=train["record_id"].astype(str)).set_index("record_id").loc[ids].reset_index()
    y = rows["Class"].to_numpy()
    folds = forward_folds(rows["Time"])
    sp = SPECS[SPEC]
    enc = fit_encoding(ROOT / "data/mlg-ulb/modeling/time_split/train.csv", sp["scale"], sp["order"], sp["n"],
                       sp["layers"], sp["equator"], sp["weight_power"])
    ideal = analytic_one_layer(angles(rows, enc), sp)
    print(f"{len(ids)} train rows measured on Tuna-17 ({int(y.sum())} fraud); time-forward CV, 1-SE rule")
    ap0, g0, c0 = cv_ap(ideal, y, folds)
    print(f"noiseless (closed form)      CV AP {ap0:.4f}  (g={g0}, C={c0})")
    out = [{"source": "noiseless", "shots": 0, "rep": 0, "cv_ap": ap0, "r_Z": 1.0}]
    zc = np.arange(30, 45)
    for s in SHOTS:
        for rep in range(1 if s == 4096 else REPS):
            x = features(results, ids, a, s, np.random.default_rng(100 * s + rep))
            ap, g, c = cv_ap(x, y, folds)
            rz = float(np.corrcoef(x[:, zc].ravel(), ideal[:, zc].ravel())[0, 1])
            out.append({"source": "Tuna-17", "shots": s, "rep": rep, "cv_ap": ap, "r_Z": rz, "g": g, "C": c})
            print(f"Tuna-17, {s:4d} shots, rep {rep}  CV AP {ap:.4f}  (g={g}, C={c}), r(<Z>) {rz:.3f}", flush=True)
    df = pd.DataFrame(out)
    df.to_csv(ROOT / "runs/chip_shot_check.csv", index=False)
    print("\nmean over subsamples:")
    print(df.groupby(["source", "shots"])[["cv_ap", "r_Z"]].mean().round(4).to_string())


if __name__ == "__main__":
    main()
