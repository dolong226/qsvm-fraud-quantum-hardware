"""Where does the locked QSVM's information sit? Two ablations of the encoding, same pipeline as lock v3.

  no RZ features : b_k = 0 for every qubit (the 15 features of the RZ slots are dropped; RY slots unchanged)
  no RY features : a_k = pi/2 for every qubit (every qubit on the equator; only the 15 RZ features remain)

Closed-form features (Theorem 1), (gamma_rel, C) by the 1-SE rule on time-forward folds, 25 bootstrap QSVMs,
full valid.csv, seeds 0-9, paired with the locked design in runs/v3_orig_s0-9.csv. Diagnostic only: the
locked design does not change whatever the result.

  venv-quafu/Scripts/python scripts/ablation_slots.py --seeds 10 --jobs 3
"""

import argparse

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import average_precision_score, roc_auc_score

from classical_baseline import forward_folds, read_part
from compare_seeds import _cv_w
from eval_hw_valid import SPEC, _bag
from encoding import ROOT, angles, fit_encoding
from kernel_lab import SPECS, analytic_one_layer, fit_and_score

VARIANTS = {"no RZ features": lambda t: np.where(np.arange(t.shape[1]) % 2 == 1, 0.0, t),
            "no RY features": lambda t: np.where(np.arange(t.shape[1]) % 2 == 0, np.pi / 2, t)}


def one_seed(seed, train_full, valid, enc, bags):
    sp = SPECS[SPEC]
    tr = pd.concat([train_full[train_full["Class"] == 1],
                    train_full[train_full["Class"] == 0].sample(2160, random_state=seed)])
    yt, yv = tr["Class"].to_numpy(), valid["Class"].to_numpy()
    folds = forward_folds(tr["Time"])
    tt, tv = angles(tr, enc), angles(valid, enc)
    rows = []
    for name, f in VARIANTS.items():
        xt, xv = analytic_one_layer(f(tt), sp), analytic_one_layer(f(tv), sp)
        pick = fit_and_score(xt, yt, _cv_w(yt), xt[:10], yt[:10], np.ones(10), folds=folds, rule="1se")
        s = _bag(xt, yt, xv, pick["gamma_rel"], pick["C"], bags, seed)
        rows.append({"seed": seed, "variant": name, "ap": average_precision_score(yv, s), "auc": roc_auc_score(yv, s),
                     "gamma_rel": pick["gamma_rel"], "C": pick["C"]})
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, default=10)
    p.add_argument("--bags", type=int, default=25)
    p.add_argument("--jobs", type=int, default=3)
    p.add_argument("--out", default="runs/ablation_slots_s0-9.csv")
    args = p.parse_args()
    sp = SPECS[SPEC]
    enc = fit_encoding(ROOT / "data/mlg-ulb/modeling/time_split/train.csv", sp["scale"], sp["order"], sp["n"],
                       sp["layers"], sp["equator"], sp["weight_power"])
    train_full, valid = read_part("time_split", "train"), read_part("time_split", "valid")
    res = Parallel(n_jobs=args.jobs)(delayed(one_seed)(s, train_full, valid, enc, args.bags) for s in range(args.seeds))
    df = pd.DataFrame([r for rr in res for r in rr])
    ref = pd.read_csv(ROOT / "runs/v3_orig_s0-9.csv")
    df["ap_locked"] = df.seed.map(ref[ref.model == "QSVM B2 bagged x25"].set_index("seed").ap)
    df.to_csv(ROOT / args.out, index=False)
    for name, g in df.groupby("variant"):
        d = g.ap - g.ap_locked
        print(f"{name:15s} AP {g.ap.mean():.4f} +- {g.ap.std():.4f} | locked {g.ap_locked.mean():.4f} | "
              f"diff {d.mean():+.4f}, ablation higher on {(d > 0).sum()}/{len(d)} seeds")


if __name__ == "__main__":
    main()
