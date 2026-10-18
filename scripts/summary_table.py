"""One comparison table of every feature map and classical model evaluated under lock v3 (full valid.csv,
same train rows per seed, one-standard-error selection). Reads the result files in runs/ that exist and
says which ones are missing, so it can be rerun as runs finish.

  venv-quafu/Scripts/python scripts/summary_table.py            # markdown table on screen
  venv-quafu/Scripts/python scripts/summary_table.py --out runs/summary_v3.md
"""

import argparse

import pandas as pd

from encoding import ROOT

R = ROOT / "runs"
# (file, model name in the file, label in the table, qubits, runs on a chip with 3 circuits per row?)
ROWS = [
    ("v3_orig_s0-9.csv", "QSVM B2 bagged x25", "QSVM, locked design (RY/RZ + CZ)", "15", "yes"),
    ("v3_orig_s0-9.csv", "QSVM B2nocz bagged x25", "QSVM, locked design without CZ", "15", "yes"),
    ("lead_brickwork_s0-2.csv", "lead brickwork ZZ, projected bagged x25", "Brickwork ZZ (team lead), projected", "16", "yes"),
    ("lead_brickwork_s0-2.csv", "lead brickwork ZZ, projected", "Brickwork ZZ (team lead), projected, single", "16", "yes"),
    ("zz_baseline_v3_wide_s0-2.csv", "ZZ map, projected kernel", "ZZ feature map, wide bandwidth grid, projected", "15", "yes"),
    ("zz_baseline_v3_wide_s0-2.csv", "ZZ map, fidelity kernel bagged x25", "ZZ feature map, wide bandwidth grid, fidelity", "15", "no (pairs)"),
    ("zz_baseline_v3_s0-2.csv", "ZZ map, projected kernel", "ZZ feature map, projected", "15", "yes"),
    ("zz_baseline_v3_s0-2.csv", "ZZ map, fidelity kernel bagged x25", "ZZ feature map, fidelity", "15", "no (pairs)"),
    ("zz_lead_alpha1_s0-2.csv", "ZZ map, fidelity kernel bagged x25", "ZZ without factor 2 (lead's Quafu test), fidelity", "15", "no (pairs)"),
    ("zz_lead_alpha1_s0-2.csv", "ZZ map, projected kernel bagged x25", "ZZ without factor 2, projected", "15", "yes"),
    ("knights_ryrz_cx_v3_s0-9.csv", "Knights RYRZ+CX, fidelity", "RYRZ+CX (Knights), fidelity", "6", "no (pairs)"),
    ("knights_ryrz_cx_v3_s0-9.csv", "Knights RYRZ+CX, projected", "RYRZ+CX (Knights), projected", "6", "yes"),
    ("v3_orig_s0-9.csv", "random_forest", "Random forest", "-", "-"),
    ("v3_orig_s0-9.csv", "logistic", "Logistic regression", "-", "-"),
    ("v3_orig_s0-9.csv", "svm_rbf", "SVM-RBF", "-", "-"),
    ("proposal_metrics_s0-9.csv", "svm_linear", "SVM, linear kernel", "-", "-"),
    ("proposal_metrics_s0-9.csv", "xgboost", "XGBoost", "-", "-"),
    ("proposal_metrics_s0-9.csv", "svm_poly", "SVM, polynomial kernel", "-", "-"),
    ("rzz_variant_s0-9.csv", None, "QSVM, data-dependent RZZ instead of CZ", "15", "yes"),
]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out")
    args = p.parse_args()
    locked = pd.read_csv(R / "v3_orig_s0-9.csv")
    locked = locked[locked.model == "QSVM B2 bagged x25"].set_index("seed").ap
    lines = ["| Model | Qubits | On chip (3 circuits/row) | Seeds | AP mean ± sd | Locked design better (same seeds) |",
             "|---|---|---|---|---|---|"]
    missing = []
    for f, model, label, q, chip in ROWS:
        path = R / f
        if not path.exists():
            missing.append(f)
            continue
        d = pd.read_csv(path)
        d = d[d.model == model] if model else d
        if d.empty:
            missing.append(f"{f}: {model}")
            continue
        a = d.set_index("seed").ap
        common = a.index.intersection(locked.index)
        wins = f"{int((locked[common] > a[common]).sum())}/{len(common)}" if "locked design" not in label else "-"
        lines.append(f"| {label} | {q} | {chip} | {len(a)} | {a.mean():.3f} ± {a.std():.3f} | {wins} |")
    text = "\n".join(lines)
    print(text)
    if missing:
        print("\nnot available yet:", ", ".join(sorted(set(missing))))
    if args.out:
        (ROOT / args.out).write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
