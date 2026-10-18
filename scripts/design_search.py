"""Choose the circuit design on the train sample only, with noiseless expectations.

The Tuna-17 run showed the chip reproduces the noiseless <Z> closely (r = 0.95), so the
design, not the noise, limits the kernel. Designs are compared here by repeated 4-fold CV
on the 512 train rows. Legitimate rows are weighted so the fraud share is the real 0.21%
of train.csv: the metric then rewards keeping legitimate rows out of the top of the ranking,
which is where the first design failed (AUC 0.85, AP 0.13 on valid).

valid.csv rows are not used here.

  venv-quafu/Scripts/python scripts/design_search.py
"""

from pathlib import Path
import itertools
import json

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.svm import SVC

from encoding import BASES, ROOT, gate_ops


SAMPLES = ROOT / "runs/qi/tuna17-main/samples.csv"
FRAUD_SHARE = 360 / 170888      # train.csv of time_split

DESIGNS = {
    # name: (qubits, layers, entangle)
    "10x3 ry-rz|ry (sent)": (10, [["ry", "rz"], ["ry"]], True),
    "10x3 ry-rz|ry no CZ": (10, [["ry", "rz"], ["ry"]], False),
    "10x3 ry|ry|ry": (10, [["ry"], ["ry"], ["ry"]], True),
    "10x3 ry|ry|ry no CZ": (10, [["ry"], ["ry"], ["ry"]], False),
    "10x3 ry-rx|ry": (10, [["ry", "rx"], ["ry"]], True),
    "15x2 ry|ry": (15, [["ry"], ["ry"]], True),
    "15x2 ry|ry no CZ": (15, [["ry"], ["ry"]], False),
    "15x2 ry-rz": (15, [["ry", "rz"]], True),
}
SCALES = (0.5, 1.0, 2.0)        # theta = 2*arctan(z / s)


def simulate(ops, n):
    """Statevector of n qubits after ops; returns <X_k>, <Y_k>, <Z_k> for every qubit."""
    psi = np.zeros([2] * n, dtype=complex)
    psi[(0,) * n] = 1
    for op in ops:
        if op[0] == "cz":
            # axis of qubit k is n-1-k (little endian, as in Qiskit)
            a, b = n - 1 - op[1], n - 1 - op[2]
            idx = [slice(None)] * n
            idx[a], idx[b] = 1, 1
            psi[tuple(idx)] *= -1
            continue
        gate, k, t = op
        c, s = np.cos(t / 2), np.sin(t / 2)
        u = {"ry": np.array([[c, -s], [s, c]]),
             "rx": np.array([[c, -1j * s], [-1j * s, c]]),
             "rz": np.array([[c - 1j * s, 0], [0, c + 1j * s]])}[gate]
        psi = np.moveaxis(np.tensordot(u, psi, axes=([1], [n - 1 - k])), 0, n - 1 - k)
    out = {}
    for k in range(n):
        m = np.moveaxis(psi, n - 1 - k, 0).reshape(2, -1)
        rho01 = m[0] @ m[1].conj()
        out[f"X_{k}"] = 2 * rho01.real
        out[f"Y_{k}"] = -2 * rho01.imag
        out[f"Z_{k}"] = float((np.abs(m[0]) ** 2).sum() - (np.abs(m[1]) ** 2).sum())
    return out


def design_features(theta, n, layers, entangle):
    rows = [simulate(gate_ops(t, n, "Z", layers, entangle), n) for t in theta]
    return pd.DataFrame(rows)[[f"{b}_{k}" for b in BASES for k in range(n)]].to_numpy()


def gauss(a, b, gamma):
    return np.exp(-gamma * ((a[:, None, :] - b[None, :, :]) ** 2).sum(-1) / 2)


def cv_ap(fit_score, y, w, repeats=5):
    scores = []
    for tr, te in RepeatedStratifiedKFold(n_splits=4, n_repeats=repeats, random_state=0).split(y, y):
        scores.append(average_precision_score(y[te], fit_score(tr, te), sample_weight=w[te]))
    return float(np.mean(scores)), float(np.std(scores))


def quantum_svm(x, y, gamma_rel, c):
    def fit_score(tr, te):
        med = np.median(((x[tr][:, None] - x[tr][None]) ** 2).sum(-1) / 2)
        svm = SVC(kernel="precomputed", C=c).fit(gauss(x[tr], x[tr], gamma_rel / med), y[tr])
        return svm.decision_function(gauss(x[te], x[tr], gamma_rel / med))
    return fit_score


def main():
    samples = pd.read_csv(SAMPLES)
    train = samples[samples["part"] == "train"].reset_index(drop=True)
    y = train["Class"].to_numpy()
    w = np.where(y == 1, 1.0, (1 - FRAUD_SHARE) / FRAUD_SHARE * y.sum() / (len(y) - y.sum()))
    theta = train[[f"theta_{i}" for i in range(30)]].to_numpy()
    z = np.tan(theta / 2)
    grid = list(itertools.product((0.25, 1, 4), (0.1, 1, 10)))

    rows = []
    for name, (n, layers, entangle) in DESIGNS.items():
        for s in SCALES:
            x = design_features(2 * np.arctan(z / s), n, layers, entangle)
            best = max(((cv_ap(quantum_svm(x, y, g, c), y, w), g, c) for g, c in grid), key=lambda r: r[0][0])
            (ap, sd), g, c = best
            lin = cv_ap(lambda tr, te: LogisticRegression(max_iter=5000).fit(x[tr], y[tr]).decision_function(x[te]), y, w)
            rows.append({"design": name, "scale": s, "qsvm_ap": ap, "qsvm_sd": sd, "gamma_rel": g, "C": c,
                         "logistic_on_quantum_ap": lin[0]})
            print(f"{name:24s} s={s:<4} QSVM AP {ap:.3f} ± {sd:.3f} (g={g}, C={c})   logistic on q-features {lin[0]:.3f}",
                  flush=True)

    print("\nclassical, same CV and weights:")
    for s in SCALES:
        a = 2 * np.arctan(z / s)
        best = max(((cv_ap(lambda tr, te, g=g, c=c: SVC(kernel="rbf", C=c, gamma=g / (2 * np.median(
            ((a[tr][:, None] - a[tr][None]) ** 2).sum(-1) / 2))).fit(a[tr], y[tr]).decision_function(a[te]), y, w), g, c)
            for g, c in grid), key=lambda r: r[0][0])
        rows.append({"design": "classical RBF SVM on angles", "scale": s, "qsvm_ap": best[0][0], "qsvm_sd": best[0][1],
                     "gamma_rel": best[1], "C": best[2]})
        print(f"RBF SVM on angles        s={s:<4} AP {best[0][0]:.3f} ± {best[0][1]:.3f}")
    for name, model, x in (("logistic on angles", LogisticRegression(max_iter=5000), theta),
                           ("random forest", RandomForestClassifier(300, random_state=0, n_jobs=2), z)):
        ap, sd = cv_ap(lambda tr, te: (model.fit(x[tr], y[tr]).predict_proba(x[te])[:, 1]), y, w)
        rows.append({"design": name, "scale": 1.0, "qsvm_ap": ap, "qsvm_sd": sd})
        print(f"{name:24s}        AP {ap:.3f} ± {sd:.3f}")

    out = ROOT / "runs/design_search.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(out.relative_to(ROOT))


if __name__ == "__main__":
    main()
