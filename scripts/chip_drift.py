"""Readout drift over the locked-design chip runs (chip_evaluation_plan, exclusions).

Every 50 samples a run measures cal0_i (all qubits prepared in |0>) and cal1_i (all in |1>). For each such
window this reports, per chain qubit, P(read 0 | 0) and P(read 1 | 1). The plan: a window whose readout of
|1> drops below 0.8 on any chain qubit is reported and re-measured, not silently dropped.

  venv-quafu/Scripts/python scripts/chip_drift.py
"""

import json

import numpy as np
import pandas as pd

from encoding import ROOT

QI = ROOT / "runs/qi"
RUNS = ["tuna17-locked-train-w2", "tuna17-locked-train-w2-p2", "tuna17-locked-train-w2-p2-tam", "tuna17-locked-train-w2-p2r",
        "tuna17-locked-train-w2-redo100",
        "tuna17-locked-valid500-w2", "tuna17-locked-test500-w2"]
LIMIT = 0.8


def windows(run):
    path = QI / run / "results.jsonl"
    if not path.exists():
        return []
    res = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if r["ok"] and r["key"].startswith("cal"):
            res[r["key"]] = r
    n = len(json.loads((QI / run / "config.json").read_text(encoding="utf-8"))["chain"])
    out = []
    for i in sorted({int(k.split("_")[1].split("|")[0]) for k in res}):
        c0, c1 = res.get(f"cal0_{i}|Z"), res.get(f"cal1_{i}|Z")
        if not (c0 and c1):
            continue
        p = {}
        for state, r in ((0, c0), (1, c1)):
            shots = sum(r["counts"].values())
            p[state] = np.array([sum(c for b, c in r["counts"].items() if b[-1 - k] == str(state)) / shots
                                 for k in range(n)])
        out.append({"run": run, "window": i, "batch_job_id": c1["batch_job_id"],
                    "min_p11": p[1].min(), "worst_qubit_p11": int(p[1].argmin()),
                    "min_p00": p[0].min(), "mean_p11": p[1].mean(), "mean_p00": p[0].mean(),
                    **{f"p11_q{k}": p[1][k] for k in range(n)}})
    return out


def main():
    df = pd.DataFrame([w for run in RUNS for w in windows(run)])
    df.to_csv(ROOT / "runs/chip_drift.csv", index=False)
    for run, g in df.groupby("run", sort=False):
        bad = g[g["min_p11"] < LIMIT]
        print(f"{run}: {len(g)} windows, P(1|1) min {g['min_p11'].min():.3f} (mean {g['mean_p11'].mean():.3f}), "
              f"P(0|0) min {g['min_p00'].min():.3f}; windows below {LIMIT}: {len(bad)}")
        for _, b in bad.iterrows():
            print(f"   window {b['window']} (batch {b['batch_job_id']}): qubit {b['worst_qubit_p11']} "
                  f"P(1|1) = {b['min_p11']:.3f}")
    q = df[[c for c in df.columns if c.startswith("p11_q")]]
    print("\nP(1|1) per chain qubit over all windows: min / mean")
    print(pd.DataFrame({"min": q.min(), "mean": q.mean()}).round(3).T.to_string())


if __name__ == "__main__":
    main()
