"""The team lead's brickwork ZZ feature map, evaluated under this project's protocol (noiseless).

Circuit (quantum_kernel_team.QuantumKernel.brickwork_zz, 16 qubits): ZZ clusters
  H, H, RZ(x1), RZ(x2), CX, RZ((pi - x1)(pi - x2)), CX
on pairs (0,1),(2,3),...,(14,15) (layer A, features 1..16) then (1,2),...,(13,14) (layer B, features 17..30):
15 clusters, 30 features, 30 CX, depth 10. Inputs x = c * (pi/2 + arctan(u)), u the weighted robust z of the
locked encoding, features in the locked order; c in {0.25, 0.5, 1} picked on the time-forward folds
(c = 1 puts x in (0, pi), the lead's convention). Kernel: projected (Gaussian on <X>, <Y>, <Z> and neighbour
correlators), single and bagged x25, same rows, folds and one-standard-error rule as every other model.
The fidelity kernel is left out of this pilot: it needs one circuit per pair of rows on a chip.

  venv-quafu/Scripts/python scripts/lead_brickwork.py --seeds 3
"""

import argparse
import itertools

import numpy as np

N = 16
BW = (0.25, 0.5, 1.0)
SPEC = "15x2 CZ s2 auc equator +corr w2"
IDX = np.arange(2 ** N)
BIT = ((IDX[:, None] >> np.arange(N)) & 1)                      # bit k of the index = qubit k
PAIRS = [(k, k + 1) for k in range(0, N - 1, 2)] + [(k, k + 1) for k in range(1, N - 1, 2)]


def _h(psi, k):
    s = psi.reshape(len(psi), 2 ** (N - 1 - k), 2, 2 ** k)
    a, b = s[:, :, 0, :], s[:, :, 1, :]
    return np.stack([a + b, a - b], axis=2).reshape(len(psi), -1) / np.sqrt(2)


def _rz(psi, k, t):                                              # RZ(t) = diag(e^{-it/2}, e^{it/2})
    return psi * np.exp(1j * t[:, None] * (BIT[:, k] - 0.5)[None])


def _cx(psi, c, t):
    return psi[:, IDX ^ (BIT[:, c] << t)]


def brick_states(x, chunk=200):
    """x: [batch, 30] -> statevectors [batch, 2^16], same gate order as QuantumKernel.brickwork_zz."""
    if len(x) > chunk:
        return np.vstack([brick_states(x[i:i + chunk], chunk) for i in range(0, len(x), chunk)])
    psi = np.zeros((len(x), 2 ** N), complex)
    psi[:, 0] = 1
    for i, (a, b) in enumerate(PAIRS):
        x1, x2 = x[:, 2 * i], x[:, 2 * i + 1]
        psi = _h(_h(psi, a), b)
        psi = _rz(_rz(psi, a, x1), b, x2)
        psi = _cx(psi, a, b)
        psi = _rz(psi, b, (np.pi - x1) * (np.pi - x2))
        psi = _cx(psi, a, b)
    return psi


def projected(psi):
    from kernel_lab import basis_features
    return basis_features(psi.reshape((len(psi),) + (2,) * N), N, correlators=True)


def inputs(df, enc, c):
    from encoding import angles
    return c * (np.pi / 2 + np.arctan(np.tan(angles(df, enc) / 2)))


def valid_projected(valid, enc, c, jobs, chunk=400):
    from joblib import Parallel, delayed
    from encoding import ROOT
    path = ROOT / "runs/cache" / f"lead_brick_valid_projected_c{c}.npy"
    if path.exists():
        return np.load(path)
    parts = Parallel(n_jobs=jobs)(delayed(lambda d: projected(brick_states(inputs(d, enc, c))))(valid.iloc[i:i + chunk])
                                  for i in range(0, len(valid), chunk))
    out = np.vstack(parts)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, out)
    return out


def one_seed(seed, train_full, valid, enc, proj_va, bws, rule="1se"):
    import pandas as pd
    from sklearn.metrics import average_precision_score
    from sklearn.svm import SVC
    from classical_baseline import forward_folds, select
    from compare_seeds import _cv_w, metrics
    from ensembles import qsvm_scores
    from eval_hw_valid import _bag
    from kernel_lab import gauss, median_sq
    tr = pd.concat([train_full[train_full["Class"] == 1],
                    train_full[train_full["Class"] == 0].sample(2160, random_state=seed)])
    yt, yv = tr["Class"].to_numpy(), valid["Class"].to_numpy()
    folds, w = forward_folds(tr["Time"]), _cv_w(yt)
    pr = {c: projected(brick_states(inputs(tr, enc, c))) for c in bws}

    def cv(c, g, cc):
        aps = []
        for a, b in folds:
            gam = g / median_sq(pr[c][a])
            s = SVC(kernel="precomputed", C=cc).fit(gauss(pr[c][a], pr[c][a], gam), yt[a]).decision_function(gauss(pr[c][b], pr[c][a], gam))
            aps.append(average_precision_score(yt[b], s, sample_weight=w[b]))
        return aps

    (c, g, cc), _ = select([((c, g, cc), cv(c, g, cc)) for c, g, cc in itertools.product(bws, (0.25, 0.5, 1, 2, 4), (0.1, 1, 10))],
                           rule, lambda p: (p[2], p[0], p[1]))
    rows = [{"seed": seed, "model": "lead brickwork ZZ, projected", "params": f"c={c} g={g} C={cc}",
             **metrics(yv, qsvm_scores(pr[c], yt, proj_va[c], g, cc))},
            {"seed": seed, "model": "lead brickwork ZZ, projected bagged x25", "params": f"c={c} g={g} C={cc}",
             **metrics(yv, _bag(pr[c], yt, proj_va[c], g, cc, 25, seed))}]
    print(f"seed {seed}:", [(r["model"].split(", ")[1], round(r["ap"], 3), r["params"]) for r in rows], flush=True)
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--first-seed", type=int, default=0)
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--valid-jobs", type=int, default=2)
    p.add_argument("--bandwidths", nargs="*", type=float, default=list(BW))
    p.add_argument("--select", choices=["1se", "best"], default="1se")
    p.add_argument("--out", default="runs/lead_brickwork_s0-2.csv")
    args = p.parse_args()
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
    proj_va = {c: valid_projected(valid, enc, c, args.valid_jobs) for c in args.bandwidths}
    print("valid projected features ready", flush=True)
    rows = Parallel(n_jobs=args.jobs)(delayed(one_seed)(s, train_full, valid, enc, proj_va, tuple(args.bandwidths), args.select)
                                      for s in range(args.first_seed, args.first_seed + args.seeds))
    df = pd.DataFrame([r for rr in rows for r in rr])
    df.to_csv(ROOT / args.out, index=False)
    print(df.groupby("model")[["ap", "auc", "caught50", "caught100"]].agg(["mean", "std"]).round(3).to_string())


if __name__ == "__main__":
    main()
