"""Chip vs noiseless for a hardware run: sqc_run.py (Quafu SQCLab) or qi_run.py (Quantum Inspire).

Prints the bit order check, per-qubit readout errors from the calibration circuits, and for
every measured quantity (X, Y, Z, XX, YY, ZZ) the correlation and slope of chip vs ideal,
raw and readout-corrected; then how well a Gaussian kernel on the chip values separates
fraud from legitimate rows compared with the same kernel on ideal values (leave-one-out).

  venv-quafu/Scripts/python scripts/sqc_analyze.py runs/sqc/baihua30-pilot
  venv-quafu/Scripts/python scripts/sqc_analyze.py runs/qi/tuna17-w2-recheck
"""

from pathlib import Path
import argparse
import json

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from encoding import ROOT
from eval_hw_valid import assignment, chip_features
from kernel_lab import design_features


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run_dir", type=Path)
    args = p.parse_args()
    run = ROOT / args.run_dir
    cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
    n = len(cfg["chain"])
    results = {}
    for line in (run / "results.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if "counts" in r:                                  # qi_run.py
            if r["ok"]:
                results[r["key"]] = {"counts": r["counts"]}
        elif r["status"] == "Finished" and r["result"].get("count"):
            results[r["key"]] = {"counts": r["result"]["count"]}
    print(f"{cfg.get('chip', cfg.get('backend'))}: {len(results)} finished circuits, {n} qubits, chain {cfg['chain']}")

    bit = results.get("bit_order|Z")
    if bit:
        top = max(bit["counts"], key=bit["counts"].get)
        share = bit["counts"][top] / sum(bit["counts"].values())
        print(f"bit order check: top outcome {top} ({share:.0%}); expected '0'*{n - 1}+'1' if bit 0 is rightmost")
    a = assignment(results, n)
    print("readout error |0> per qubit:", np.round(a[:, 1, 0], 3).tolist())
    print("readout error |1> per qubit:", np.round(a[:, 0, 1], 3).tolist())

    samples = pd.read_csv(run / "samples.csv")
    spec = dict(n=n, layers=cfg["layers"], entangle=cfg["entangle"], corr=True)
    ids = [rid for rid in samples["record_id"].astype(str) if all(f"{rid}|{b}" in results for b in "XYZ")]
    rows = samples.set_index(samples["record_id"].astype(str)).loc[ids]
    ideal = design_features(rows[[f"theta_{i}" for i in range(30)]].to_numpy(), spec)
    y = rows["Class"].to_numpy()

    def chip_matrix(corr_a):
        out = []
        for rid in ids:
            parts = [chip_features(results[f"{rid}|{b}"]["counts"], n, corr_a) for b in "XYZ"]
            out.append(np.concatenate([p[0] for p in parts] + [p[1] for p in parts]))
        return np.array(out)

    blocks = {"X": slice(0, n), "Y": slice(n, 2 * n), "Z": slice(2 * n, 3 * n), "XX": slice(3 * n, 4 * n - 1),
              "YY": slice(4 * n - 1, 5 * n - 2), "ZZ": slice(5 * n - 2, 6 * n - 3)}
    print(f"\n{len(ids)} samples with all three bases ({int(y.sum())} fraud)")
    for label, corr_a in (("raw", None), ("readout-corrected", a)):
        hw = chip_matrix(corr_a)
        print(f"  chip {label}: correlation r (slope) with ideal")
        for name, sl in blocks.items():
            h, i = hw[:, sl].ravel(), ideal[:, sl].ravel()
            if i.std() < 1e-9:
                print(f"    {name:2s}: ideal values constant (std {i.std():.1e}), skipped")
                continue
            print(f"    {name:2s}: r={np.corrcoef(h, i)[0, 1]:.3f} slope={(h @ i) / (i @ i):.2f} ideal spread={i.std():.2f}")

        def loo_auc(x):
            d = ((x[:, None] - x[None]) ** 2).sum(-1)
            np.fill_diagonal(d, np.inf)
            k = np.exp(-d / np.median(d[np.isfinite(d)]))
            s = (k * (y == 1)).sum(1) / max(1, (y == 1).sum()) - (k * (y == 0)).sum(1) / max(1, (y == 0).sum())
            return roc_auc_score(y, s)

        print(f"    kernel class separation AUC: chip {loo_auc(hw):.3f}, ideal {loo_auc(ideal):.3f}")


if __name__ == "__main__":
    main()
