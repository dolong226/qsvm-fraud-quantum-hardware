"""Per-qubit quality of the Tuna-17 chain, and whether putting the strongest features on the best qubits helps.

Part 1 (data): for every logical qubit k (physical qubit chain[k]) and every observable, the chip vs closed-form
correlation r, the shrink factor (slope) and the residual sd (chip - slope * ideal), from the readout-corrected
train rows measured so far (runs/qi/tuna17-locked-train-w2). Written to runs/qubit_quality_tuna17.csv.

Part 2 (simulation): the chip as a per-qubit linear-Gaussian channel, chip = slope_q * ideal + N(0, sd_q), with
(slope, sd) of the physical qubit (or physical edge for the pair observables) that carries each logical qubit.
Two layouts of the same 15 logical qubits: the current chain (strongest features V14, V12 on physical qubits 0
and 1) and the reversed chain (logical k on physical chain[14 - k]). Train and valid features both go through
the channel (chip-trained scenario); the locked v3 pipeline runs on both, seeds 0-9. An estimate: the channel
ignores correlations between observables and drift.

  venv-quafu/Scripts/python scripts/qubit_mapping.py --seeds 10 --jobs 2
"""

import argparse
import json

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import average_precision_score

from classical_baseline import forward_folds, read_part
from compare_seeds import _cv_w
from eval_chip_trained import chip_rows
from eval_hw_valid import SPEC, _bag
from encoding import ROOT, angles, fit_encoding
from kernel_lab import SPECS, analytic_one_layer, fit_and_score
from shot_budget import BLOCKS

RUN = ROOT / "runs/qi/tuna17-locked-train-w2"
N = 15


def quality(enc, sp):
    x, rows, _ = chip_rows(RUN, read_part("time_split", "train"), N, corrected=True)
    ideal = analytic_one_layer(angles(rows, enc), sp)
    chain = json.loads((RUN / "config.json").read_text(encoding="utf-8"))["chain"]
    out = []
    for name, sl in BLOCKS.items():
        cols = np.arange(87)[sl]
        for k, c in enumerate(cols):
            h, i = x[:, c], ideal[:, c]
            slope = float(h @ i / (i @ i))
            phys = f"{chain[k]}" if len(name) == 1 else f"{chain[k]}-{chain[k + 1]}"
            out.append({"observable": name, "logical": k, "physical": phys,
                        "r": float(np.corrcoef(h, i)[0, 1]) if i.std() > 1e-9 else np.nan,
                        "slope": slope, "resid_sd": float((h - slope * i).std()), "ideal_sd": float(i.std())})
    df = pd.DataFrame(out)
    df.to_csv(ROOT / "runs/qubit_quality_tuna17.csv", index=False)
    print(f"{len(rows)} train rows measured; per logical qubit r (X, Y, Z):")
    piv = df[df.observable.isin(["X", "Y", "Z"])].pivot(index="logical", columns="observable", values="r")
    piv["physical"] = [chain[k] for k in piv.index]
    piv["features (RY, RZ)"] = [f"{enc['features'][2 * k]}, {enc['features'][2 * k + 1]}" for k in piv.index]
    print(piv.round(3).to_string())
    return df


def channel(ideal, q, layout, rng):
    """Apply the per-qubit linear-Gaussian channel; layout[k] = position on the measured chain of logical k."""
    out = np.empty_like(ideal)
    for name, sl in BLOCKS.items():
        cols = np.arange(87)[sl]
        qq = q[q.observable == name].set_index("logical")
        for k, c in enumerate(cols):
            pos = layout[k] if len(name) == 1 else min(layout[k], layout[k + 1])
            slope, sd = qq.loc[pos, "slope"], qq.loc[pos, "resid_sd"]
            out[:, c] = slope * ideal[:, c] + rng.normal(0, sd, len(ideal))
    return out


def one_seed(seed, train_full, valid, enc, q, bags):
    sp = SPECS[SPEC]
    tr = pd.concat([train_full[train_full["Class"] == 1],
                    train_full[train_full["Class"] == 0].sample(2160, random_state=seed)])
    yt, yv = tr["Class"].to_numpy(), valid["Class"].to_numpy()
    folds = forward_folds(tr["Time"])
    it, iv = analytic_one_layer(angles(tr, enc), sp), analytic_one_layer(angles(valid, enc), sp)
    res = {"seed": seed}
    for name, layout in (("current", list(range(N))), ("reversed", list(range(N - 1, -1, -1)))):
        rng = np.random.default_rng(seed)
        xt, xv = channel(it, q, layout, rng), channel(iv, q, layout, rng)
        pick = fit_and_score(xt, yt, _cv_w(yt), xt[:10], yt[:10], np.ones(10), folds=folds, rule="1se")
        s = _bag(xt, yt, xv, pick["gamma_rel"], pick["C"], bags, seed)
        res[f"ap_{name}"] = average_precision_score(yv, s)
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, default=10)
    p.add_argument("--bags", type=int, default=25)
    p.add_argument("--jobs", type=int, default=2)
    p.add_argument("--out", default="runs/qubit_mapping_s0-9.csv")
    args = p.parse_args()
    sp = SPECS[SPEC]
    enc = fit_encoding(ROOT / "data/mlg-ulb/modeling/time_split/train.csv", sp["scale"], sp["order"], sp["n"],
                       sp["layers"], sp["equator"], sp["weight_power"])
    q = quality(enc, sp)
    train_full, valid = read_part("time_split", "train"), read_part("time_split", "valid")
    df = pd.DataFrame(Parallel(n_jobs=args.jobs)(delayed(one_seed)(s, train_full, valid, enc, q, args.bags)
                                                for s in range(args.seeds)))
    ref = pd.read_csv(ROOT / "runs/v3_orig_s0-9.csv")
    df["ap_ideal"] = df.seed.map(ref[ref.model == "QSVM B2 bagged x25"].set_index("seed").ap)
    df.to_csv(ROOT / args.out, index=False)
    d = df.ap_reversed - df.ap_current
    print(f"\nsimulated chip AP: current chain {df.ap_current.mean():.4f} +- {df.ap_current.std():.4f}, reversed "
          f"{df.ap_reversed.mean():.4f} +- {df.ap_reversed.std():.4f}, noiseless {df.ap_ideal.mean():.4f}")
    print(f"reversed - current: {d.mean():+.4f}, reversed higher on {(d > 0).sum()}/{len(d)} seeds")


if __name__ == "__main__":
    main()
