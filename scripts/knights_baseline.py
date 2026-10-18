"""Second quantum baseline: the team's "RYRZ full30 CX" feature map (Knights Full30 Phase 1 package,
knights_full30/circuits.py), run on this project's rows and protocol.

Circuit, 6 qubits, 5 blocks, one pass (re-implemented from the package, checked against Qiskit with --check):
  H on every qubit; block b = 0..4: qubit j gets RY(alpha * x_{6b+j}) then RZ(alpha * x_{6b+j}) (same
  angle); between blocks a CX ladder CX(0,1), CX(1,2), ..., CX(4,5); no ladder after the last block.
Inputs x in [0, pi]: x = pi/2 + arctan(u) with u the weighted robust z of the locked encoding (the package
used a train-fitted QuantileTransformer, which maps every valid Time to pi on the time split). Features are
placed in the locked design's order (strongest first). alpha in {0.25 (package value), 0.5, 1} is chosen on
the time-forward folds with the same one-standard-error rule as every other model.
Kernels: fidelity |<psi(x)|psi(x')>|^2 (as in the package) and projected (Gaussian on <X>, <Y>, <Z> and
neighbour correlators, as the locked design), each single and bagged x25. Full valid.csv, test untouched.

  venv-qi/Scripts/python scripts/knights_baseline.py --check
  venv-quafu/Scripts/python scripts/knights_baseline.py --seeds 10
"""

import argparse
import itertools

import numpy as np

Q, BLOCKS = 6, 5
ALPHAS = (0.25, 0.5, 1.0)
SPEC = "15x2 CZ s2 auc equator +corr w2"


def ryrz_states(x, alpha):
    """x: [batch, 30] in [0, pi] -> statevectors [batch, 64], index bit k = qubit k."""
    n = len(x)
    psi = np.zeros((n,) + (2,) * Q, dtype=complex)
    psi[(slice(None),) + (0,) * Q] = 1
    ax = lambda k: 1 + (Q - 1 - k)                          # axis of qubit k (qubit 0 = last axis)

    def one(psi, k, m):                                      # m: [batch, 2, 2]
        psi = np.moveaxis(psi, ax(k), -1)
        psi = np.einsum("b...j,bij->b...i", psi, m)
        return np.moveaxis(psi, -1, ax(k))

    h = np.broadcast_to(np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2), (n, 2, 2))
    for k in range(Q):
        psi = one(psi, k, h)
    for b in range(BLOCKS):
        for j in range(Q):
            t = alpha * x[:, Q * b + j]
            c, s = np.cos(t / 2), np.sin(t / 2)
            ry = np.stack([np.stack([c, -s], -1), np.stack([s, c], -1)], -2).astype(complex)
            rz = np.zeros((n, 2, 2), complex)
            rz[:, 0, 0], rz[:, 1, 1] = np.exp(-0.5j * t), np.exp(0.5j * t)
            psi = one(psi, j, ry)
            psi = one(psi, j, rz)
        if b < BLOCKS - 1:
            for ctl in range(Q - 1):                         # CX(ctl, ctl+1): flip the target where control = 1
                psi = np.moveaxis(psi, (ax(ctl), ax(ctl + 1)), (-2, -1)).copy()
                psi[..., 1, :] = psi[..., 1, ::-1]
                psi = np.moveaxis(psi, (-2, -1), (ax(ctl), ax(ctl + 1)))
    return psi.reshape(n, -1)


def check_qiskit(rows=5):
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import Statevector
    x = np.random.default_rng(0).uniform(0, np.pi, (rows, 30))
    mine = ryrz_states(x, 0.5)
    worst = 0.0
    for r in range(rows):
        qc = QuantumCircuit(Q)
        qc.h(range(Q))
        for b in range(BLOCKS):
            for j in range(Q):
                qc.ry(0.5 * x[r, Q * b + j], j)
                qc.rz(0.5 * x[r, Q * b + j], j)
            if b < BLOCKS - 1:
                for c in range(Q - 1):
                    qc.cx(c, c + 1)
        worst = max(worst, 1 - abs(np.vdot(Statevector(qc).data, mine[r])))
    return worst


def inputs(df, enc):
    from encoding import angles
    z = np.tan(angles(df, enc) / 2)                          # back to the weighted robust z / s
    return np.pi / 2 + np.arctan(z)


def one_seed(seed, train_full, valid, enc, rule="1se"):
    import pandas as pd
    from sklearn.metrics import average_precision_score
    from sklearn.svm import SVC
    from classical_baseline import forward_folds, select
    from compare_seeds import _cv_w, metrics
    from ensembles import qsvm_scores
    from eval_hw_valid import _bag
    from kernel_lab import basis_features, gauss, median_sq
    from zz_baseline import bag_precomputed

    tr = pd.concat([train_full[train_full["Class"] == 1],
                    train_full[train_full["Class"] == 0].sample(2160, random_state=seed)])
    yt, yv = tr["Class"].to_numpy(), valid["Class"].to_numpy()
    folds, w = forward_folds(tr["Time"]), _cv_w(yt)
    xt, xv = inputs(tr, enc), inputs(valid, enc)
    st = {a: ryrz_states(xt, a) for a in ALPHAS}
    kf = {a: np.abs(st[a].conj() @ st[a].T) ** 2 for a in ALPHAS}
    pr = {a: basis_features(st[a].reshape((len(xt),) + (2,) * Q), Q, correlators=True) for a in ALPHAS}

    def cv(make_k, cc):
        aps = []
        for a_, b_ in folds:
            s = SVC(kernel="precomputed", C=cc).fit(make_k(a_, a_), yt[a_]).decision_function(make_k(b_, a_))
            aps.append(average_precision_score(yt[b_], s, sample_weight=w[b_]))
        return aps

    (af, cf), _ = select([((a, cc), cv(lambda i, j, a=a: kf[a][np.ix_(i, j)], cc))
                          for a, cc in itertools.product(ALPHAS, (0.1, 1, 10))], rule, lambda p: (p[1], p[0]))
    (ap_, gp, cp), _ = select([((a, g, cc), cv(lambda i, j, a=a, g=g: gauss(pr[a][i], pr[a][j], g / median_sq(pr[a][i])), cc))
                               for a, g, cc in itertools.product(ALPHAS, (0.25, 0.5, 1, 2, 4), (0.1, 1, 10))],
                              rule, lambda p: (p[2], p[0], p[1]))
    sv = np.vstack([ryrz_states(xv[i:i + 5000], af) for i in range(0, len(xv), 5000)])
    kva = np.abs(sv.conj() @ st[af].T) ** 2
    rows = []
    svm = SVC(kernel="precomputed", C=cf).fit(kf[af], yt)
    rows.append({"seed": seed, "model": "Knights RYRZ+CX, fidelity", "params": f"alpha={af} C={cf}",
                 **metrics(yv, svm.decision_function(kva))})
    rows.append({"seed": seed, "model": "Knights RYRZ+CX, fidelity bagged x25", "params": f"alpha={af} C={cf}",
                 **metrics(yv, bag_precomputed(kf[af], kva, yt, cf, seed=seed))})
    del kva, sv
    svp = np.vstack([ryrz_states(xv[i:i + 5000], ap_) for i in range(0, len(xv), 5000)])
    pv = basis_features(svp.reshape((len(xv),) + (2,) * Q), Q, correlators=True)
    rows.append({"seed": seed, "model": "Knights RYRZ+CX, projected", "params": f"alpha={ap_} g={gp} C={cp}",
                 **metrics(yv, qsvm_scores(pr[ap_], yt, pv, gp, cp))})
    rows.append({"seed": seed, "model": "Knights RYRZ+CX, projected bagged x25", "params": f"alpha={ap_} g={gp} C={cp}",
                 **metrics(yv, _bag(pr[ap_], yt, pv, gp, cp, 25, seed))})
    print(f"seed {seed}:", [(r["model"].split(", ")[1], round(r["ap"], 3), r["params"]) for r in rows], flush=True)
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, default=10)
    p.add_argument("--first-seed", type=int, default=0)
    p.add_argument("--jobs", type=int, default=2)
    p.add_argument("--select", choices=["1se", "best"], default="1se")
    p.add_argument("--out", default="runs/knights_ryrz_cx.csv")
    p.add_argument("--check", action="store_true", help="only compare the simulator with Qiskit (venv-qi)")
    args = p.parse_args()
    if args.check:
        print(f"1 - |<qiskit|mine>|, max over 5 random inputs: {check_qiskit():.1e}")
        return
    import pandas as pd
    from joblib import Parallel, delayed
    from classical_baseline import read_part
    from encoding import ROOT, fit_encoding
    from kernel_lab import SPECS
    train_full, valid = read_part("time_split", "train"), read_part("time_split", "valid")
    sp = SPECS[SPEC]
    enc = fit_encoding(ROOT / "data/mlg-ulb/modeling/time_split/train.csv", sp["scale"], sp["order"], sp["n"],
                       sp["layers"], sp["equator"], sp["weight_power"])
    enc = {**enc, "ry_equator_slots": []}
    rows = Parallel(n_jobs=args.jobs)(delayed(one_seed)(s, train_full, valid, enc, args.select)
                                      for s in range(args.first_seed, args.first_seed + args.seeds))
    df = pd.DataFrame([r for rr in rows for r in rr])
    df.to_csv(ROOT / args.out, index=False)
    print(df.groupby("model")[["ap", "auc", "caught50", "caught100"]].agg(["mean", "std"]).round(3).to_string())


if __name__ == "__main__":
    main()
