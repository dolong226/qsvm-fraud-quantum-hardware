"""Compare circuit designs (noiseless) against classical kernels under one protocol.

Protocol (fixed before the design work, see README of runs/):
  train  1440 rows (all 360 fraud + 1080 legitimate, v2) fit + 4-fold CV x 5 repeats;
         hyperparameters picked on CV only
  valid  all 56,957 rows of valid.csv (57 fraud): development set to compare designs.
         The 500-row weighted sample was too noisy for this (one legitimate row stood
         for 128), so the noiseless designs are scored on the whole file.
  test   untouched here; scored once at the end for the final design and the baselines

CV weights legitimate rows so the fraud share is the real 0.21% of train.csv.
Metrics: average precision (ap), ROC AUC, fraud caught among the first 100 alerts.

  venv-quafu/Scripts/python scripts/kernel_lab.py
"""

from pathlib import Path
import itertools
import json

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.svm import SVC

from classical_baseline import weighted_metrics
from design_search import FRAUD_SHARE, simulate
from encoding import BASES, ROOT, angles, fit_encoding, gate_ops


SPLIT = "time_split"
SAMPLES = ROOT / "runs/samples/time_split_seed42_v2.csv"
GRID = list(itertools.product((0.25, 0.5, 1, 2, 4), (0.1, 1, 10)))


def load_rows():
    """512-row train sample and the full valid.csv (weight 1)."""
    data_dir = ROOT / "data/mlg-ulb/modeling" / SPLIT
    wanted = pd.read_csv(SAMPLES)
    frames = {}
    for part in ("train", "valid"):
        df = pd.read_csv(data_dir / f"{part}.csv")
        df.insert(0, "record_id", pd.read_csv(data_dir / f"{part}_ids.csv")["record_id"])
        frames[part] = df
    train = wanted[wanted["part"] == "train"].merge(frames["train"].drop(columns="Class"), on="record_id", validate="1:1")
    return train, frames["valid"].assign(weight=1.0)


def scores_chunked(svm, xv, xt, gamma, chunk=4000):
    return np.concatenate([svm.decision_function(gauss(xv[i:i + chunk], xt, gamma)) for i in range(0, len(xv), chunk)])


def half_sq_dist(a, b):
    """||a_i - b_j||^2 / 2 for all pairs, via one matrix product."""
    d = (a * a).sum(1)[:, None] + (b * b).sum(1)[None, :] - 2 * a @ b.T
    return np.maximum(d, 0) / 2


def gauss(a, b, gamma):
    return np.exp(-gamma * half_sq_dist(a, b))


def median_sq(x):
    return np.median(half_sq_dist(x, x))


def cv_scores(x, y, w, gamma_rel, c, repeats=5, folds=None):
    aps, aucs = [], []
    folds = folds if folds is not None else RepeatedStratifiedKFold(n_splits=4, n_repeats=repeats, random_state=0).split(x, y)
    for tr, te in folds:
        g = gamma_rel / median_sq(x[tr])
        s = SVC(kernel="precomputed", C=c).fit(gauss(x[tr], x[tr], g), y[tr]).decision_function(gauss(x[te], x[tr], g))
        aps.append(average_precision_score(y[te], s, sample_weight=w[te]))
        aucs.append(roc_auc_score(y[te], s))
    return float(np.mean(aps)), float(np.std(aps)), float(np.mean(aucs)), aps


def fit_and_score(xt, yt, wt, xv, yv, wv, folds=None, rule="best"):
    """Pick (gamma, C) on train CV (or the given folds) with classical_baseline.select,
    refit on all train rows, score valid."""
    from classical_baseline import SIMPLER, select
    folds = list(folds) if folds is not None else None
    cv = {(g, c): cv_scores(xt, yt, wt, g, c, folds=folds) for g, c in GRID}
    (g, c), _ = select([(k, v[3]) for k, v in cv.items()], rule, SIMPLER["svm"])
    ap, sd, auc, _ = cv[(g, c)]
    gamma = g / median_sq(xt)
    svm = SVC(kernel="precomputed", C=c).fit(gauss(xt, xt, gamma), yt)
    dev = weighted_metrics(yv, scores_chunked(svm, xv, xt, gamma), wv, n_boot=300)
    return {"cv_ap": ap, "cv_sd": sd, "cv_auc": auc, "gamma_rel": g, "C": c,
            "dev_ap": dev["ap"], "dev_lo": dev["ap_lo"], "dev_hi": dev["ap_hi"],
            "dev_auc": dev["roc_auc"], "dev_caught100": dev["caught@100"]}


def quantum_features(theta, spec):
    n, layers, entangle = spec["n"], spec["layers"], spec["entangle"]
    rows = [simulate(gate_ops(t, n, "Z", layers, entangle), n) for t in theta]
    return pd.DataFrame(rows)[[f"{b}_{k}" for b in BASES for k in range(n)]].to_numpy()


def basis_features(psi, n, correlators):
    """<P_k> for P in X, Y, Z (and <P_k P_k+1> with correlators), as the chip measures them:
    rotate every qubit into the basis, then read Z marginals of the probabilities."""
    rot = {"X": np.array([[1, 1], [-1, 1]]) / np.sqrt(2),         # RY(-pi/2)
           "Y": np.array([[1, -1j], [-1j, 1]]) / np.sqrt(2),      # RX(pi/2)
           "Z": np.eye(2)}
    singles, pairs = [], []
    for basis in BASES:
        phi = psi
        for k in range(n):
            axis = 1 + n - 1 - k
            phi = np.moveaxis(np.tensordot(phi, rot[basis], axes=([axis], [1])), -1, axis)
        prob = np.abs(phi) ** 2
        sign = lambda k: np.array([1.0, -1.0]).reshape([1] + [2 if a == 1 + n - 1 - k else 1 for a in range(1, n + 1)])
        singles.append(np.stack([(prob * sign(k)).reshape(len(prob), -1).sum(-1) for k in range(n)], -1))
        if correlators:
            pairs.append(np.stack([(prob * sign(k) * sign(k + 1)).reshape(len(prob), -1).sum(-1)
                                   for k in range(n - 1)], -1))
    return np.hstack(singles + pairs)


def analytic_one_layer(theta, spec):
    """Exact features of the one-layer design [["ry", "rz"]] (+ CZ chain), no statevector.

    Qubit k after RY(a) RZ(b): Bloch vector (sin a cos b, sin a sin b, cos a). The CZ chain
    conjugates X_k -> X_k Z_k-1 Z_k+1 (same for Y) and leaves Z alone, so on the product
    input state <X_k> = x_k z_k-1 z_k+1, <Z_k Z_k+1> = z_k z_k+1,
    <X_k X_k+1> = z_k-1 y_k y_k+1 z_k+2 and <Y_k Y_k+1> = z_k-1 x_k x_k+1 z_k+2
    (z of a missing neighbour is 1). Same column order as simulate_batch."""
    n = spec["n"]
    t = np.asarray(theta)
    a, b = t[:, 0::2], t[:, 1::2]                     # qubit k: features 2k (RY), 2k+1 (RZ)
    x, y, z = np.sin(a) * np.cos(b), np.sin(a) * np.sin(b), np.cos(a)
    ones = np.ones((len(t), 1))
    zp = np.hstack([ones, z, ones])                   # zp[:, k + 1] = z_k, padded with 1
    if spec["entangle"]:
        nb = zp[:, :-2] * zp[:, 2:]                   # z_k-1 z_k+1
        sx, sy = x * nb, y * nb
        far = zp[:, :-3] * zp[:, 3:]                  # z_k-1 z_k+2 for the pair (k, k+1)
        xx, yy = far * y[:, :-1] * y[:, 1:], far * x[:, :-1] * x[:, 1:]
    else:
        sx, sy = x, y
        xx, yy = x[:, :-1] * x[:, 1:], y[:, :-1] * y[:, 1:]
    zz = z[:, :-1] * z[:, 1:]
    parts = [sx, sy, z] + ([xx, yy, zz] if spec.get("corr") else [])
    return np.hstack(parts)


def design_features(theta, spec):
    """Expectation values for any design: closed form when there is a single rotation layer
    (one RY or RY RZ per qubit, then the CZ chain), statevector simulation otherwise."""
    if spec["layers"] == [["ry", "rz"]]:
        return analytic_one_layer(theta, spec)
    if spec["layers"] == [["ry"]]:
        t = np.asarray(theta)
        both = np.zeros((len(t), 2 * t.shape[1]))
        both[:, 0::2] = t                                  # RZ angle 0: one feature per qubit
        return analytic_one_layer(both, spec)
    return simulate_batch(theta, spec)


def simulate_batch(theta, spec, batch=256):
    """Same as quantum_features, many samples at once: [rows, 3n] in X..., Y..., Z... order,
    then with spec["corr"] the neighbour correlators XX..., YY..., ZZ... (3(n-1) more).

    Every sample has the same gate sequence, only the angles differ, so the statevectors
    of a batch are updated together. Axis 1 + (n-1-k) holds qubit k (little endian)."""
    n, layers, entangle = spec["n"], spec["layers"], spec["entangle"]
    correlators = spec.get("corr", False)
    template = gate_ops(np.arange(len(theta[0]), dtype=float), n, "Z", layers, entangle)
    out = []
    for start in range(0, len(theta), batch):
        t = np.asarray(theta[start:start + batch])
        psi = np.zeros((len(t),) + (2,) * n, dtype=complex)
        psi[(slice(None),) + (0,) * n] = 1
        for op in template:
            if op[0] == "cz":
                idx = [slice(None)] * (n + 1)
                idx[1 + n - 1 - op[1]], idx[1 + n - 1 - op[2]] = 1, 1
                psi[tuple(idx)] *= -1
                continue
            gate, k, feature = op[0], op[1], int(op[2])     # template angle = feature index
            a = t[:, feature] / 2
            c, s = np.cos(a), np.sin(a)
            if gate == "ry":
                u = np.stack([np.stack([c, -s], -1), np.stack([s, c], -1)], -2).astype(complex)
            elif gate == "rx":
                u = np.stack([np.stack([c, -1j * s], -1), np.stack([-1j * s, c], -1)], -2)
            else:
                z0 = np.zeros_like(c)
                u = np.stack([np.stack([c - 1j * s, z0], -1), np.stack([z0, c + 1j * s], -1)], -2)
            axis = 1 + n - 1 - k
            m = np.moveaxis(psi, axis, -1)
            psi = np.moveaxis(np.einsum("bij,b...j->b...i", u, m), -1, axis)
        feats = basis_features(psi, n, correlators)
        out.append(feats)
    return np.vstack(out)


def evaluate(spec, train, valid, classical=True):
    enc = fit_encoding(ROOT / "data/mlg-ulb/modeling" / SPLIT / "train.csv", spec["scale"],
                       spec.get("order"), spec["n"], spec["layers"], spec.get("equator", False),
                       spec.get("weight_power"))
    tt, tv = angles(train, enc), angles(valid, enc)
    yt, yv, wv = train["Class"].to_numpy(), valid["Class"].to_numpy(), valid["weight"].to_numpy()
    wt = np.where(yt == 1, 1.0, (1 - FRAUD_SHARE) / FRAUD_SHARE * yt.sum() / (len(yt) - yt.sum()))
    feats = analytic_one_layer if spec["layers"] == [["ry", "rz"]] else simulate_batch
    out = {"quantum": fit_and_score(feats(tt, spec), yt, wt, feats(tv, spec), yv, wv)}
    if classical:
        out["classical_rbf_on_same_angles"] = fit_and_score(tt, yt, wt, tv, yv, wv)
    return out


def show(name, res):
    for model, r in res.items():
        print(f"{name:34s} {model:28s} CV AP {r['cv_ap']:.3f}±{r['cv_sd']:.3f} AUC {r['cv_auc']:.3f} | "
              f"dev AP {r['dev_ap']:.3f} [{r['dev_lo']:.2f},{r['dev_hi']:.2f}] AUC {r['dev_auc']:.3f} "
              f"caught@100 {r['dev_caught100']:.0f}/57", flush=True)


SPECS = {
    # name: spec; "classical": also fit the RBF SVM on the same angles (one per angle scale)
    "10x3 CZ s1 (first chip run)": dict(n=10, layers=[["ry", "rz"], ["ry"]], entangle=True, scale=1.0, classical=True),
    "15x2 CZ s2 auc (chip)": dict(n=15, layers=[["ry", "rz"]], entangle=True, scale=2.0, order="auc", classical=True),
    "15x2 CZ s2 auc +corr": dict(n=15, layers=[["ry", "rz"]], entangle=True, scale=2.0, order="auc", corr=True),
    "15x2 noCZ s2 auc": dict(n=15, layers=[["ry", "rz"]], entangle=False, scale=2.0, order="auc"),
    "15x2 CZ s1 auc +corr": dict(n=15, layers=[["ry", "rz"]], entangle=True, scale=1.0, order="auc", corr=True),
    "15x2 noCZ s1 auc": dict(n=15, layers=[["ry", "rz"]], entangle=False, scale=1.0, order="auc"),
    "15x2 CZ s1 auc equator": dict(n=15, layers=[["ry", "rz"]], entangle=True, scale=1.0, order="auc", equator=True),
    "15x2 CZ s2 auc equator +corr": dict(n=15, layers=[["ry", "rz"]], entangle=True, scale=2.0, order="auc",
                                         equator=True, corr=True),
    "15x2 noCZ s2 auc equator": dict(n=15, layers=[["ry", "rz"]], entangle=False, scale=2.0, order="auc", equator=True),
    "15x2 CZ s2 auc equator +corr w0.5": dict(n=15, layers=[["ry", "rz"]], entangle=True, scale=2.0, order="auc",
                                          equator=True, corr=True, weight_power=0.5),
    "15x2 CZ s2 auc equator +corr w1": dict(n=15, layers=[["ry", "rz"]], entangle=True, scale=2.0, order="auc",
                                          equator=True, corr=True, weight_power=1),
    "15x2 CZ s2 auc equator +corr w2": dict(n=15, layers=[["ry", "rz"]], entangle=True, scale=2.0, order="auc",
                                          equator=True, corr=True, weight_power=2),
    "15x2 CZ s2 auc equator +corr w3": dict(n=15, layers=[["ry", "rz"]], entangle=True, scale=2.0, order="auc",
                                          equator=True, corr=True, weight_power=3),
    "15x2 CZ s2 auc equator +corr w4": dict(n=15, layers=[["ry", "rz"]], entangle=True, scale=2.0, order="auc",
                                          equator=True, corr=True, weight_power=4),
    "30x1 CZ s2 auc equator +corr w2": dict(n=30, layers=[["ry"]], entangle=True, scale=2.0, order="auc",
                                           equator=True, corr=True, weight_power=2),
    "30x1 noCZ s2 auc equator +corr w2": dict(n=30, layers=[["ry"]], entangle=False, scale=2.0, order="auc",
                                             equator=True, corr=True, weight_power=2),
    "10x3 CZ s2 auc equator +corr w2": dict(n=10, layers=[["ry", "rz"], ["ry"]], entangle=True, scale=2.0, order="auc",
                                           equator=True, corr=True, weight_power=2),
    "5x6 CZ s2 auc equator +corr w2": dict(n=5, layers=[["ry", "rz"]] * 3, entangle=True, scale=2.0, order="auc",
                                          equator=True, corr=True, weight_power=2),
    "15x2 noCZ s2 auc equator +corr w4": dict(n=15, layers=[["ry", "rz"]], entangle=False, scale=2.0, order="auc",
                                             equator=True, corr=True, weight_power=4),
    "15x2 noCZ s2 auc equator +corr w2": dict(n=15, layers=[["ry", "rz"]], entangle=False, scale=2.0, order="auc",
                                             equator=True, corr=True, weight_power=2),
    "15x2 noCZ s2 auc equator +corr": dict(n=15, layers=[["ry", "rz"]], entangle=False, scale=2.0, order="auc",
                                          equator=True, corr=True),
    "15x2 noCZ s2 auc equator w1": dict(n=15, layers=[["ry", "rz"]], entangle=False, scale=2.0, order="auc",
                                       equator=True, weight_power=1),
}


def main():
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--specs", nargs="*", default=list(SPECS), help="names from SPECS")
    p.add_argument("--out", default="runs/kernel_lab_v2.json")
    args = p.parse_args()
    train, valid = load_rows()
    out = ROOT / args.out
    results = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
    for name in args.specs:
        spec = SPECS[name]
        res = evaluate(spec, train, valid, classical=spec.get("classical", False))
        show(name, res)
        results[name] = {"spec": spec, **res}
        out.write_text(json.dumps(results, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
