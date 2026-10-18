"""How much does label leakage in the QSVM's cross-validation matter?

The locked encoding uses labels twice: feature weights w_j = max(0.1, (|AUC_j - 0.5| / max)^2) and the choice
of which 15 features go to the RY slots, both computed on the whole train.csv. Time-forward CV of the QSVM
therefore sees labels of its own test blocks through the encoding. Valid and test are not affected (the
encoding is fit on train only), but the CV AP, the (gamma_rel, C) pick and the phase-1 choice rest on it.

Here the label-based parts (weights and RY/RZ assignment) are refit on each fold's training blocks only;
the label-free statistics (median, IQR of train.csv) stay as in the locked design, which is also what the
classical models use. Reported per seed: pooled CV AP leaky vs fold-clean, the (gamma_rel, C) each picks, and
the valid AP of 25 bootstrap QSVMs with the fold-clean pick (valid features keep the locked encoding).

  venv-quafu/Scripts/python scripts/cv_leakage.py --seeds 10 --jobs 2
"""

import argparse

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import average_precision_score

from classical_baseline import SIMPLER, forward_folds, read_part, select
from eval_hw_valid import SPEC, _bag
from encoding import ROOT, angles, feature_order, feature_strength, fit_encoding
from kernel_lab import SPECS, analytic_one_layer
from kernel_opt import fold_aps


def fold_encoding(enc, rows, sp):
    """The locked encoding with weights and RY/RZ assignment refit on `rows` (label-free stats unchanged)."""
    center = dict(zip(enc["features"], enc["center"]))
    scale = dict(zip(enc["features"], enc["scale"]))
    order = feature_order(rows, sp["n"], sp["layers"])
    strength = feature_strength(rows)
    top = max(strength.values())
    return dict(enc, features=order, center=[center[f] for f in order], scale=[scale[f] for f in order],
                weights=[max(0.1, (strength[f] / top) ** sp["weight_power"]) for f in order])


def one_seed(seed, train_full, valid, enc, bags):
    sp = SPECS[SPEC]
    tr = pd.concat([train_full[train_full["Class"] == 1],
                    train_full[train_full["Class"] == 0].sample(2160, random_state=seed)])
    y, yv = tr["Class"].to_numpy(), valid["Class"].to_numpy()
    folds = forward_folds(tr["Time"])
    x_leaky = analytic_one_layer(angles(tr, enc), sp)
    xs_clean = [analytic_one_layer(angles(tr, fold_encoding(enc, tr.iloc[a], sp)), sp) for a, _ in folds]
    out = {"seed": seed}
    for name, xs in (("leaky", [x_leaky] * len(folds)), ("clean", xs_clean)):
        cv = fold_aps(xs, y, folds)
        (g, c), _ = select(list(cv.items()), "1se", SIMPLER["svm"])
        out.update({f"{name}_g": g, f"{name}_C": c, f"{name}_cv_ap": float(np.mean(cv[(g, c)]))})
    same = (out["leaky_g"], out["leaky_C"]) == (out["clean_g"], out["clean_C"])
    out["same_pick"] = same
    if not same:
        xv = analytic_one_layer(angles(valid, enc), sp)
        s = _bag(x_leaky, y, xv, out["clean_g"], out["clean_C"], bags, seed)
        out["valid_ap_clean_pick"] = average_precision_score(yv, s)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, default=10)
    p.add_argument("--bags", type=int, default=25)
    p.add_argument("--jobs", type=int, default=2)
    p.add_argument("--out", default="runs/cv_leakage_s0-9.csv")
    args = p.parse_args()
    sp = SPECS[SPEC]
    enc = fit_encoding(ROOT / "data/mlg-ulb/modeling/time_split/train.csv", sp["scale"], sp["order"], sp["n"],
                       sp["layers"], sp["equator"], sp["weight_power"])
    train_full, valid = read_part("time_split", "train"), read_part("time_split", "valid")
    df = pd.DataFrame(Parallel(n_jobs=args.jobs)(delayed(one_seed)(s, train_full, valid, enc, args.bags)
                                                for s in range(args.seeds)))
    ref = pd.read_csv(ROOT / "runs/v3_orig_s0-9.csv")
    df["valid_ap_locked"] = df.seed.map(ref[ref.model == "QSVM B2 bagged x25"].set_index("seed").ap)
    df.loc[df.same_pick, "valid_ap_clean_pick"] = df.loc[df.same_pick, "valid_ap_locked"]
    df.to_csv(ROOT / args.out, index=False)
    print(df.round(4).to_string(index=False))
    print(f"\nCV AP: leaky {df.leaky_cv_ap.mean():.4f}, fold-clean {df.clean_cv_ap.mean():.4f}, "
          f"optimism {df.leaky_cv_ap.mean() - df.clean_cv_ap.mean():+.4f}")
    print(f"same (gamma_rel, C) pick on {int(df.same_pick.sum())}/{len(df)} seeds; valid AP with the fold-clean pick "
          f"{df.valid_ap_clean_pick.mean():.4f} vs locked {df.valid_ap_locked.mean():.4f}")


if __name__ == "__main__":
    main()
