"""entanglement_plan (runs/locked_design.json): the locked design with its fixed CZ chain replaced by a
data-dependent interaction, as in the ZZ feature map:

    U(x) = prod_k RZZ(phi_k) . (x)_k RZ(b_k) RY(a_k),   RZZ(phi) = exp(-i phi/2 Z_k Z_k+1),
    phi_k = lam * (pi - a_k)(pi - a_k+1),

with the locked encoding (a in (0, pi) from the RY slots). Features are the same 87 expectations, computed
exactly from the 2^15-amplitude statevector rotated into each basis. lam in {0.25, 0.5, 1} is picked per
seed on the time-forward folds (1-SE rule, smallest lam); then 25 bootstrap QSVMs score valid.csv.
Results are paired by seed with the locked CZ design and the no-entanglement design (runs/v3_orig_s0-9.csv).

  venv-quafu/Scripts/python scripts/rzz_variant.py --check     # RZZ(-pi/2) + local RZ == CZ design
  venv-quafu/Scripts/python scripts/rzz_variant.py --seeds 10 --jobs 3
"""

import argparse
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import average_precision_score, roc_auc_score

from classical_baseline import SIMPLER, forward_folds, read_part, select
from compare_seeds import _cv_w
from eval_hw_valid import SPEC, _bag
from encoding import ROOT, angles, fit_encoding
from kernel_lab import GRID, SPECS, analytic_one_layer, cv_scores
from shot_budget import basis_probs

LAMS = (0.25, 0.5, 1.0)
N = 15
CACHE = ROOT / "runs/cache/rzz"
IDX = np.arange(2 ** N)
BITS = (IDX[:, None] >> np.arange(N)) & 1                      # bit k of the index is qubit k
SIGNS = 1 - 2 * BITS                                           # Z_k eigenvalue per basis state
PAIR_PAR = (BITS[:, :-1] ^ BITS[:, 1:]).astype(float)          # 1 where Z_k Z_k+1 = -1


def product_state(theta):
    a, b = theta[:, 0::2], theta[:, 1::2]
    amp = np.stack([np.cos(a / 2) * np.exp(-0.5j * b), np.sin(a / 2) * np.exp(0.5j * b)], -1)
    psi = amp[:, N - 1]
    for k in range(N - 2, -1, -1):
        psi = (psi[:, :, None] * amp[:, k, None, :]).reshape(len(theta), -1)
    return psi


def rzz_phase(phi):
    """exp(-i/2 sum_k phi_k Z_k Z_k+1) on every basis state, rows of phi -> [rows, 2^N]."""
    zz = 1 - 2 * PAIR_PAR                                      # [2^N, N-1]
    return np.exp(-0.5j * (phi @ zz.T))


def features(psi):
    out = {}
    for basis in "XYZ":
        p = basis_probs(psi, N, basis)
        out[basis] = (p @ SIGNS, p @ (SIGNS[:, :-1] * SIGNS[:, 1:]))
    return np.hstack([out["X"][0], out["Y"][0], out["Z"][0], out["X"][1], out["Y"][1], out["Z"][1]])


def rzz_features(theta, lam):
    a = theta[:, 0::2]
    phi = lam * (np.pi - a[:, :-1]) * (np.pi - a[:, 1:])
    return features(product_state(theta) * rzz_phase(phi))


def check(enc):
    valid = read_part("time_split", "valid").head(48)
    theta = angles(valid, enc)
    psi = product_state(theta) * rzz_phase(np.full((len(theta), N - 1), -np.pi / 2))
    deg = np.array([1] + [2] * (N - 2) + [1])
    psi = psi * np.exp(-0.5j * (SIGNS * (deg * np.pi / 2)).sum(1))          # RZ(deg_k pi/2) on each qubit
    got = features(psi)
    want = analytic_one_layer(theta, SPECS[SPEC])
    print("RZZ(-pi/2) + local RZ vs CZ closed form, max |diff|:", float(np.abs(got - want).max()))


def build(part, frame, enc, jobs, batch=96):
    CACHE.mkdir(parents=True, exist_ok=True)
    ids = frame["record_id"].to_numpy()
    out = {}
    theta = angles(frame, enc)
    for lam in LAMS:
        path = CACHE / f"{part}_lam{lam}.npy"
        if path.exists() and np.array_equal(np.load(CACHE / f"{part}_record_id.npy"), ids):
            out[lam] = np.load(path)
            continue
        t0 = time.time()
        chunks = Parallel(n_jobs=jobs)(delayed(rzz_features)(theta[i:i + batch], lam) for i in range(0, len(frame), batch))
        out[lam] = np.vstack(chunks).astype(np.float32)
        np.save(path, out[lam])
        np.save(CACHE / f"{part}_record_id.npy", ids)
        print(f"{part} lam={lam}: {len(frame)} rows in {time.time() - t0:.0f} s", flush=True)
    return out


def one_seed(seed, xt_by_lam, yt, times, xv_by_lam, yv, bags):
    folds = forward_folds(times)
    w = _cv_w(yt)
    per_lam = {}
    for lam in LAMS:
        xt = xt_by_lam[lam].astype(float)
        cv = {(g, c): cv_scores(xt, yt, w, g, c, folds=folds)[3] for g, c in GRID}
        (g, c), _ = select(list(cv.items()), "1se", SIMPLER["svm"])
        per_lam[lam] = (g, c, cv[(g, c)])
    lam, _ = select([(l, per_lam[l][2]) for l in LAMS], "1se", lambda l: l)
    g, c, aps = per_lam[lam]
    s = _bag(xt_by_lam[lam].astype(float), yt, xv_by_lam[lam].astype(float), g, c, bags, seed)
    np.save(CACHE / f"valid_scores_seed{seed}.npy", s.astype(np.float32))
    return {"seed": seed, "lam": lam, "gamma_rel": g, "C": c, "cv_ap": float(np.mean(aps)),
            **{f"cv_ap_lam{l}": float(np.mean(per_lam[l][2])) for l in LAMS},
            "ap": average_precision_score(yv, s), "auc": roc_auc_score(yv, s)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, default=10)
    p.add_argument("--bags", type=int, default=25)
    p.add_argument("--jobs", type=int, default=3)
    p.add_argument("--check", action="store_true")
    p.add_argument("--out", default="runs/rzz_variant_s0-9.csv")
    args = p.parse_args()
    sp = SPECS[SPEC]
    enc = fit_encoding(ROOT / "data/mlg-ulb/modeling/time_split/train.csv", sp["scale"], sp["order"], sp["n"],
                       sp["layers"], sp["equator"], sp["weight_power"])
    if args.check:
        check(enc)
        return
    train_full, valid = read_part("time_split", "train"), read_part("time_split", "valid")
    seeds = list(range(args.seeds))
    trs = {s: pd.concat([train_full[train_full["Class"] == 1],
                         train_full[train_full["Class"] == 0].sample(2160, random_state=s)]) for s in seeds}
    union = pd.concat(trs.values()).drop_duplicates("record_id").reset_index(drop=True)
    tfeat, vfeat = build("train", union, enc, args.jobs), build("valid", valid, enc, args.jobs)
    pos = pd.Series(np.arange(len(union)), index=union["record_id"])
    yv = valid["Class"].to_numpy()
    tasks = []
    for s in seeds:
        rows = pos.loc[trs[s]["record_id"]].to_numpy()
        tasks.append((s, {l: tfeat[l][rows] for l in LAMS}, trs[s]["Class"].to_numpy(), trs[s]["Time"].to_numpy(),
                      vfeat, yv, args.bags))
    res = pd.DataFrame(Parallel(n_jobs=args.jobs)(delayed(one_seed)(*t) for t in tasks))
    ref = pd.read_csv(ROOT / "runs/v3_orig_s0-9.csv")
    for col, model in (("ap_cz", "QSVM B2 bagged x25"), ("ap_nocz", "QSVM B2nocz bagged x25")):
        res[col] = res.seed.map(ref[ref.model == model].set_index("seed").ap)
    res["diff_vs_nocz"] = res.ap - res.ap_nocz
    res.to_csv(ROOT / args.out, index=False)
    print(res[["seed", "lam", "gamma_rel", "C", "cv_ap", "ap", "ap_cz", "ap_nocz", "diff_vs_nocz"]].round(4).to_string(index=False))
    wins = int((res.diff_vs_nocz > 0).sum())
    print(f"\nRZZ variant AP {res.ap.mean():.4f} +- {res.ap.std():.4f}; CZ {res.ap_cz.mean():.4f}; no CZ {res.ap_nocz.mean():.4f}")
    print(f"vs no entanglement: wins {wins}/{len(res)}, mean paired diff {res.diff_vs_nocz.mean():+.4f}")
    print("pre-registered criterion (>= 9/10 wins and mean diff > 0):",
          "MET" if wins >= 9 and res.diff_vs_nocz.mean() > 0 else "NOT MET")


if __name__ == "__main__":
    main()
