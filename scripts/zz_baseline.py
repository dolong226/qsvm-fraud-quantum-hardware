"""Quantum baseline: the ZZ feature map of Havlicek et al. (Nature 2019), on the same rows.

Circuit (Qiskit ZZFeatureMap convention, linear entanglement along the 15-qubit chain,
two repetitions with data re-uploading so all 30 features enter: layer r uses features
15r .. 15r+14):
  |psi(x)> = U_2 H^n U_1 H^n |0>,   U_r = exp(i * sum_k 2 t_k b_k + i * sum_k 2 phi_k (b_k XOR b_k+1))
  t_k = feature angle on qubit k, phi_k = (pi - t_k)(pi - t_k+1)
Both factors are diagonal in the computational basis, so U_r is a phase vector over the
2^15 basis states and H^n is a fast Walsh-Hadamard transform.

Feature angles: t = c * (pi/2 + arctan(z/2)), z the feature-weighted robust z of the locked
design, c a bandwidth in {0.25, 0.5, 1} picked on the time-forward folds (the ZZ map is
known to need bandwidth tuning).

Kernels:
  fidelity    k(x, x') = |<psi(x)|psi(x')>|^2, as in the original QSVM (one circuit per pair on a chip)
  projected   Gaussian kernel on <X>, <Y>, <Z> and neighbour correlators, as the locked design

Scored on the full valid.csv, 360 fraud + 2160 legitimate train rows per seed (the same rows
as compare_seeds --legit 2160, so seeds pair with the locked design), noiseless; each kernel
also bagged x25 like the locked design.
The test set is not used.

  venv-quafu/Scripts/python scripts/zz_baseline.py --seeds 10
"""

import argparse
import itertools
import os

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.svm import SVC

from classical_baseline import forward_folds, read_part, select
from compare_seeds import _cv_w, metrics
from encoding import ROOT, angles, fit_encoding
from ensembles import qsvm_scores, rank01
from eval_hw_valid import _bag
from kernel_lab import SPECS, basis_features, gauss, median_sq

N = 15
SPEC = "15x2 CZ s2 auc equator +corr w2"
BITS = ((np.arange(2 ** N)[:, None] >> np.arange(N)[None, :]) & 1).astype(float)   # bit k = qubit k
PARITY = (BITS[:, :-1] != BITS[:, 1:]).astype(float)


def walsh_hadamard(psi):
    """H on every qubit of a batch of states, shape [batch, 2^N]."""
    out = psi.reshape((len(psi),) + (2,) * N)
    for axis in range(1, N + 1):
        a = np.take(out, 0, axis=axis)
        b = np.take(out, 1, axis=axis)
        out = np.stack([a + b, a - b], axis=axis) / np.sqrt(2)
    return out.reshape(len(psi), -1)


def zz_states(t, chunk=250):
    """t: [batch, 30] angles -> statevectors [batch, 2^N] (index bit k = qubit k).
    Rows are processed in chunks so the temporaries of the transform stay small."""
    if len(t) > chunk:
        return np.vstack([zz_states(t[i:i + chunk], chunk) for i in range(0, len(t), chunk)])
    psi = np.full((len(t), 2 ** N), 1.0 + 0j)
    psi /= np.sqrt(2 ** N)                                   # H^n |0>
    for r in range(2):
        x = t[:, N * r:N * (r + 1)]
        phi = (np.pi - x[:, :-1]) * (np.pi - x[:, 1:])
        phase = alpha() * (x @ BITS.T + phi @ PARITY.T)
        psi = psi * np.exp(1j * phase)
        if r == 0:
            psi = walsh_hadamard(psi)
    return psi


def alpha():
    """Factor in front of the phases. 2 (default) is Qiskit's ZZFeatureMap and equals exp(i phi Z) of
    Havlicek et al.; 1 halves every phase (the variant tried by the team lead on Quafu). Read from the
    environment so that joblib workers see the value set in main()."""
    return float(os.environ.get("ZZ_ALPHA", "2"))


def projected(psi):
    """<X_k>, <Y_k>, <Z_k> and neighbour correlators, same layout as kernel_lab.simulate_batch."""
    # kernel_lab uses axis 1 + (n-1-k) for qubit k, i.e. qubit 0 is the last axis: matches bit k of the index
    return basis_features(psi.reshape((len(psi),) + (2,) * N), N, correlators=True)


def fidelity(a, b):
    return np.abs(a.conj() @ b.T) ** 2


def zz_angles(df, enc, c):
    z = np.tan(angles(df, enc) / 2)                         # undo the 2*arctan(z/s) of the encoding...
    return c * (np.pi / 2 + np.arctan(z))                  # ...and use the equator-style map for every feature


BANDWIDTHS = (0.25, 0.5, 1.0)
CACHE = ROOT / "runs/cache"


def valid_projected(valid, enc, c, jobs, chunk=500):
    """Projected features of every valid row for bandwidth c; they do not depend on the
    seed, so they are computed once (in parallel) and cached."""
    tag = "" if alpha() == 2 else f"_alpha{alpha():g}"
    path = CACHE / f"zz_valid_projected_c{c}{tag}.npy"
    if path.exists():
        return np.load(path)
    parts = Parallel(n_jobs=jobs)(delayed(lambda d: projected(zz_states(zz_angles(d, enc, c))))(valid.iloc[i:i + chunk])
                                  for i in range(0, len(valid), chunk))
    out = np.vstack(parts)
    CACHE.mkdir(parents=True, exist_ok=True)
    np.save(path, out)
    return out


def bag_precomputed(ktr, kva, yt, cc, bags=25, seed=0):
    """Bagging as for the locked design (bootstrap per class, rank averaging), on a
    precomputed kernel."""
    rng = np.random.default_rng(1000 + seed)
    pos, neg = np.flatnonzero(yt == 1), np.flatnonzero(yt == 0)
    total = np.zeros(kva.shape[0])
    for _ in range(bags):
        idx = np.unique(np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]))
        svm = SVC(kernel="precomputed", C=cc).fit(ktr[np.ix_(idx, idx)], yt[idx])
        total += rank01(svm.decision_function(kva[:, idx]))
    return total


def one_seed(seed, train_full, valid, enc, proj_va, chunk=500, rule="1se", bandwidths=BANDWIDTHS):
    tr = pd.concat([train_full[train_full["Class"] == 1],
                    train_full[train_full["Class"] == 0].sample(2160, random_state=seed)])
    yt, yv = tr["Class"].to_numpy(), valid["Class"].to_numpy()
    folds, w = forward_folds(tr["Time"]), _cv_w(yt)

    ktr_fid, proj_tr = {}, {}
    for c in bandwidths:
        st = zz_states(zz_angles(tr, enc, c))
        ktr_fid[c], proj_tr[c] = fidelity(st, st), projected(st)
        del st

    def cv(make_k, cc):
        aps = []
        for a, b in folds:
            s = SVC(kernel="precomputed", C=cc).fit(make_k(a, a), yt[a]).decision_function(make_k(b, a))
            aps.append(average_precision_score(yt[b], s, sample_weight=w[b]))
        return aps

    # same selection rule as the locked design; simplest = smaller C, then narrower angle range c, then smaller gamma
    (cf, ccf), _ = select([((c, cc), cv(lambda i, j, c=c: ktr_fid[c][np.ix_(i, j)], cc))
                           for c, cc in itertools.product(bandwidths, (0.1, 1, 10))], rule, lambda p: (p[1], p[0]))
    (cp, gp, ccp), _ = select([((c, g, cc), cv(lambda i, j, c=c, g=g: gauss(proj_tr[c][i], proj_tr[c][j], g / median_sq(proj_tr[c][i])), cc))
                               for c, g, cc in itertools.product(bandwidths, (0.25, 0.5, 1, 2, 4), (0.1, 1, 10))],
                              rule, lambda p: (p[2], p[0], p[1]))

    # fidelity kernel valid x train: the valid states are recomputed chunk by chunk (too large to keep)
    st_tr = zz_states(zz_angles(tr, enc, cf))
    kva = np.vstack([fidelity(zz_states(zz_angles(valid.iloc[i:i + chunk], enc, cf)), st_tr)
                     for i in range(0, len(valid), chunk)])
    del st_tr
    rows = []
    svm = SVC(kernel="precomputed", C=ccf).fit(ktr_fid[cf], yt)
    rows.append({"seed": seed, "model": "ZZ map, fidelity kernel", "params": f"c={cf} C={ccf}",
                 **metrics(yv, svm.decision_function(kva))})
    rows.append({"seed": seed, "model": "ZZ map, fidelity kernel bagged x25", "params": f"c={cf} C={ccf}",
                 **metrics(yv, bag_precomputed(ktr_fid[cf], kva, yt, ccf, seed=seed))})
    x, xv = proj_tr[cp], proj_va[cp]
    rows.append({"seed": seed, "model": "ZZ map, projected kernel", "params": f"c={cp} g={gp} C={ccp}",
                 **metrics(yv, qsvm_scores(x, yt, xv, gp, ccp))})
    rows.append({"seed": seed, "model": "ZZ map, projected kernel bagged x25", "params": f"c={cp} g={gp} C={ccp}",
                 **metrics(yv, _bag(x, yt, xv, gp, ccp, 25, seed))})
    print(f"seed {seed} done:", [round(r["ap"], 3) for r in rows], flush=True)
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, default=10)
    p.add_argument("--jobs", type=int, default=3, help="seeds in parallel (each needs ~4 GB)")
    p.add_argument("--valid-jobs", type=int, default=8)
    p.add_argument("--first-seed", type=int, default=0)
    p.add_argument("--bandwidths", nargs="*", type=float, default=list(BANDWIDTHS),
                   help="angle ranges c to choose from (fold CV on train)")
    p.add_argument("--select", choices=["1se", "best"], default="1se")
    p.add_argument("--alpha", type=float, default=2.0, help="phase factor: 2 = Qiskit / Havlicek et al., 1 = halved phases")
    p.add_argument("--out", default="runs/zz_baseline.csv")
    args = p.parse_args()
    os.environ["ZZ_ALPHA"] = str(args.alpha)
    train_full, valid = read_part("time_split", "train"), read_part("time_split", "valid")
    sp = SPECS[SPEC]
    enc = fit_encoding(ROOT / "data/mlg-ulb/modeling/time_split/train.csv", sp["scale"], sp["order"], sp["n"],
                       sp["layers"], sp["equator"], sp["weight_power"])
    enc = {**enc, "ry_equator_slots": []}                  # plain 2*arctan(z/s) angles for every feature
    proj_va = {c: valid_projected(valid, enc, c, args.valid_jobs) for c in args.bandwidths}
    print("valid projected features ready", flush=True)
    rows = Parallel(n_jobs=args.jobs)(delayed(one_seed)(s, train_full, valid, enc, proj_va, rule=args.select, bandwidths=tuple(args.bandwidths))
                                      for s in range(args.first_seed, args.first_seed + args.seeds))
    df = pd.DataFrame([r for rr in rows for r in rr])
    df.to_csv(ROOT / args.out, index=False)
    print(df.groupby("model")[["ap", "auc", "caught50", "caught100", "caught200"]].agg(["mean", "std"]).round(3).to_string())
    print(df[["seed", "model", "params", "ap"]].to_string())


if __name__ == "__main__":
    main()
