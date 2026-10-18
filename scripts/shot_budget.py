"""Phase 1 of economic_plan (runs/locked_design.json): how many shots and which measurement bases
one transaction needs before the locked QSVM loses quality.

Shot noise is simulated exactly: for every row and basis, the 15-qubit statevector of the locked
design (RY RZ per qubit, CZ chain) is rotated into the basis and 4,096 bitstrings are drawn from
its distribution with a generator seeded by (record_id, basis). An S-shot measurement uses the
first S draws, so the shot levels are nested. No gate or readout noise.

Train and valid rows are both measured with S shots (the chip-trained scenario), then the locked
v3 pipeline runs unchanged: (gamma_rel, C) by the 1-SE rule on time-forward folds, 25 bootstrap
QSVMs rank-averaged, scored on the full valid.csv.

  venv-quafu/Scripts/python scripts/shot_budget.py --check          # sampled features vs closed form
  venv-quafu/Scripts/python scripts/shot_budget.py --seeds 3 --jobs 3
"""

import argparse
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import average_precision_score

from classical_baseline import SIMPLER, forward_folds, read_part, select
from compare_seeds import _cv_w
from economic_eval import money
from eval_hw_valid import SPEC, _bag
from encoding import ROOT, angles, fit_encoding
from kernel_lab import GRID, SPECS, analytic_one_layer, cv_scores

SHOTS = (4096, 1024, 512, 256, 128, 64)
MAX_SHOTS = SHOTS[0]
CACHE = ROOT / "runs/cache/shots"
ROT = {"X": np.array([[1, 1], [-1, 1]]) / np.sqrt(2),          # RY(-pi/2), as the chip runs
       "Y": np.array([[1, -1j], [-1j, 1]]) / np.sqrt(2),       # RX(pi/2)
       "Z": np.eye(2)}
# column blocks of the 87 features: X, Y, Z (15 each), XX, YY, ZZ (14 each)
BLOCKS = {"X": slice(0, 15), "Y": slice(15, 30), "Z": slice(30, 45),
          "XX": slice(45, 59), "YY": slice(59, 73), "ZZ": slice(73, 87)}
SUBSETS = {"XYZ": ["X", "Y", "Z", "XX", "YY", "ZZ"], "XY": ["X", "Y", "XX", "YY"], "Z": ["Z", "ZZ"]}
CIRCUITS = {"XYZ": 3, "XY": 2, "Z": 1}
PRICES = {"Rigetti Cepheus": 0.000425, "IQM Garnet": 0.00145}   # USD per shot; + 0.30 USD per task


def cost(subset, shots, per_shot):
    return CIRCUITS[subset] * (0.30 + shots * per_shot)


def statevectors(theta, n):
    """[rows, 2^n] after RY(a_k) RZ(b_k) on every qubit and CZ on (k, k+1); bit k of the index is qubit k."""
    a, b = theta[:, 0::2], theta[:, 1::2]
    amp = np.stack([np.cos(a / 2) * np.exp(-0.5j * b), np.sin(a / 2) * np.exp(0.5j * b)], -1)   # [rows, n, 2]
    psi = amp[:, n - 1]
    for k in range(n - 2, -1, -1):
        psi = (psi[:, :, None] * amp[:, k, None, :]).reshape(len(theta), -1)
    idx = np.arange(2 ** n)
    bits = (idx[:, None] >> np.arange(n)) & 1
    phase = np.where((bits[:, :-1] & bits[:, 1:]).sum(1) % 2, -1.0, 1.0)
    return psi * phase


def basis_probs(psi, n, basis):
    phi = psi.reshape((len(psi),) + (2,) * n)
    for k in range(n):
        axis = 1 + n - 1 - k
        phi = np.moveaxis(np.tensordot(phi, ROT[basis], axes=([axis], [1])), -1, axis)
    p = np.abs(phi.reshape(len(psi), -1)) ** 2
    return p / p.sum(1, keepdims=True)


def features_from_bits(signs):
    """signs [rows, shots, n] of +-1 -> singles [rows, n], neighbour pairs [rows, n-1]."""
    return signs.mean(1), (signs[:, :, :-1] * signs[:, :, 1:]).mean(1)


def sampled_features(theta, record_ids, n, shots=SHOTS, exact=False):
    """{S: [rows, 87]} in the column order of analytic_one_layer (exact=True: from the probabilities)."""
    psi = statevectors(theta, n)
    out = {s: {} for s in shots}
    powers = np.arange(n)
    for bi, basis in enumerate("XYZ"):
        p = basis_probs(psi, n, basis)
        if exact:
            signs_of = 1 - 2 * ((np.arange(2 ** n)[:, None] >> powers) & 1)          # [2^n, n]
            single = p @ signs_of
            pair = p @ (signs_of[:, :-1] * signs_of[:, 1:])
            for s in shots:
                out[s][basis] = (single, pair)
            continue
        cdf = np.cumsum(p, 1)
        draws = np.empty((len(p), MAX_SHOTS), dtype=np.int64)
        for i, rid in enumerate(record_ids):
            u = np.random.default_rng([int(rid), bi]).random(MAX_SHOTS)
            draws[i] = np.minimum(np.searchsorted(cdf[i], u * cdf[i, -1]), 2 ** n - 1)
        signs = (1 - 2 * ((draws[:, :, None] >> powers) & 1)).astype(np.int8)
        for s in shots:
            out[s][basis] = features_from_bits(signs[:, :s].astype(np.float32))
    return {s: np.hstack([v["X"][0], v["Y"][0], v["Z"][0], v["X"][1], v["Y"][1], v["Z"][1]])
            for s, v in out.items()}


def build_cache(part, frame, enc, n, jobs, batch=128):
    CACHE.mkdir(parents=True, exist_ok=True)
    paths = {s: CACHE / f"{part}_S{s}.npy" for s in SHOTS}
    ids_path = CACHE / f"{part}_record_id.npy"
    ids = frame["record_id"].to_numpy()
    if ids_path.exists() and all(p.exists() for p in paths.values()) and np.array_equal(np.load(ids_path), ids):
        return {s: np.load(p) for s, p in paths.items()}
    theta = angles(frame, enc)
    t0 = time.time()
    chunks = Parallel(n_jobs=jobs)(delayed(sampled_features)(theta[i:i + batch], ids[i:i + batch], n)
                                   for i in range(0, len(frame), batch))
    feats = {s: np.vstack([c[s] for c in chunks]).astype(np.float32) for s in SHOTS}
    for s, p in paths.items():
        np.save(p, feats[s])
    np.save(ids_path, ids)
    print(f"{part}: {len(frame)} rows sampled in {time.time() - t0:.0f} s", flush=True)
    return feats


def pick_on_folds(x, y, folds):
    """locked v3 selection on the given folds; returns gamma_rel, C and the fold APs of the pick."""
    w = _cv_w(y)
    cv = {(g, c): cv_scores(x, y, w, g, c, folds=folds)[3] for g, c in GRID}
    (g, c), _ = select(list(cv.items()), "1se", SIMPLER["svm"])
    return g, c, cv[(g, c)]


def one(seed, subset, shots, xt_all, yt, times, xv_all, yv, amount, bags):
    cols = np.concatenate([np.arange(87)[BLOCKS[b]] for b in SUBSETS[subset]])
    xt, xv = xt_all[:, cols].astype(float), xv_all[:, cols].astype(float)
    folds = forward_folds(times)
    g, c, fold_aps = pick_on_folds(xt, yt, folds)
    s = _bag(xt, yt, xv, g, c, bags, seed)
    row = {"seed": seed, "subset": subset, "shots": shots, "circuits": CIRCUITS[subset],
           "gamma_rel": g, "C": c, **{f"cv_ap_fold{i}": a for i, a in enumerate(fold_aps)},
           "cv_ap": float(np.mean(fold_aps)), "valid_ap": average_precision_score(yv, s),
           **{k: v for k, v in money(yv, amount, s).items() if k.startswith(("caught_amount", "caught_count"))}}
    for name, price in PRICES.items():
        row[f"usd_per_tx_{name}"] = cost(subset, shots if shots else MAX_SHOTS, price)
    np.save(CACHE / f"valid_scores_{subset}_S{shots}_seed{seed}.npy", s.astype(np.float32))
    return row


def check(enc, n):
    valid = read_part("time_split", "valid").head(64)
    theta = angles(valid, enc)
    exact = sampled_features(theta, valid["record_id"].to_numpy(), n, shots=(MAX_SHOTS,), exact=True)[MAX_SHOTS]
    closed = analytic_one_layer(theta, SPECS[SPEC])
    print("statevector vs closed form, max |diff|:", float(np.abs(exact - closed).max()))
    samp = sampled_features(theta, valid["record_id"].to_numpy(), n)
    for s in SHOTS:
        d = samp[s] - closed
        var = np.clip(1 - closed ** 2, 0, None) / s
        print(f"S={s:5d}: rms error {np.sqrt((d ** 2).mean()):.4f}, expected {np.sqrt(var.mean()):.4f}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--bags", type=int, default=25)
    p.add_argument("--jobs", type=int, default=3)
    p.add_argument("--check", action="store_true")
    p.add_argument("--out", default="runs/shot_budget_s0-2.csv")
    args = p.parse_args()
    sp = SPECS[SPEC]
    n = sp["n"]
    enc = fit_encoding(ROOT / "data/mlg-ulb/modeling/time_split/train.csv", sp["scale"], sp["order"], n,
                       sp["layers"], sp["equator"], sp["weight_power"])
    if args.check:
        check(enc, n)
        return
    train_full, valid = read_part("time_split", "train"), read_part("time_split", "valid")
    seeds = list(range(args.seeds))
    trs = {s: pd.concat([train_full[train_full["Class"] == 1],
                         train_full[train_full["Class"] == 0].sample(2160, random_state=s)]) for s in seeds}
    union = pd.concat(trs.values()).drop_duplicates("record_id").reset_index(drop=True)
    tfeat = build_cache("train", union, enc, n, args.jobs)
    vfeat = build_cache("valid", valid, enc, n, args.jobs)
    tfeat[0], vfeat[0] = analytic_one_layer(angles(union, enc), sp), analytic_one_layer(angles(valid, enc), sp)  # 0 = noiseless
    pos = pd.Series(np.arange(len(union)), index=union["record_id"])
    yv, amount = valid["Class"].to_numpy(), valid["Amount"].to_numpy()
    tasks = []
    for seed in seeds:
        rows = pos.loc[trs[seed]["record_id"]].to_numpy()
        yt, times = trs[seed]["Class"].to_numpy(), trs[seed]["Time"].to_numpy()
        for subset in SUBSETS:
            for shots in (0,) + SHOTS:
                tasks.append((seed, subset, shots, tfeat[shots][rows], yt, times, vfeat[shots], yv, amount, args.bags))
    t0 = time.time()
    res = Parallel(n_jobs=args.jobs, verbose=5)(delayed(one)(*t) for t in tasks)
    df = pd.DataFrame(res)
    df.to_csv(ROOT / args.out, index=False)
    print(f"{len(tasks)} fits in {time.time() - t0:.0f} s")
    summarize(df)


def summarize(df):
    folds = [c for c in df if c.startswith("cv_ap_fold")]
    ref = df[(df.subset == "XYZ") & (df.shots == 0)][folds].to_numpy().ravel()
    bar = ref.mean() - ref.std(ddof=1) / np.sqrt(len(ref))
    print(f"noiseless XYZ pooled CV AP {ref.mean():.3f}, 1-SE bar {bar:.3f}")
    rows = []
    for (subset, shots), g in df.groupby(["subset", "shots"]):
        cv = g[folds].to_numpy().ravel()
        rows.append({"subset": subset, "shots": shots or "inf", "circuits": CIRCUITS[subset],
                     "usd_rigetti": g["usd_per_tx_Rigetti Cepheus"].iloc[0], "cv_ap": cv.mean(),
                     "within_1se": cv.mean() >= bar, "valid_ap": g.valid_ap.mean(), "valid_ap_sd": g.valid_ap.std(),
                     "caught@50": g["caught_amount@50"].mean(), "caught@100": g["caught_amount@100"].mean()})
    t = pd.DataFrame(rows).sort_values(["subset", "usd_rigetti"])
    print(t.round(3).to_string(index=False))
    ok = t[(t.subset != "Z") & t.within_1se & (t.shots != "inf")]
    if len(ok):
        best = ok.sort_values("usd_rigetti").iloc[0]
        print(f"decision (pre-registered rule): {best.subset} at {best.shots} shots, {best.usd_rigetti:.2f} USD per transaction")


if __name__ == "__main__":
    main()
