"""Independent check of the locked design with Qiskit: build each circuit from gate_ops,
take its exact statevector (qiskit.quantum_info.Statevector) and the Pauli expectations
<X_k>, <Y_k>, <Z_k>, <X_k X_k+1>, <Y_k Y_k+1>, <Z_k Z_k+1>, then compare them with the closed
form of kernel_lab.design_features (Theorem 1 of reports/quy-trinh-4-phase.pdf).

The Qiskit side never calls kernel_lab: gates come from encoding.gate_ops, expectations from
Statevector.expectation_value on SparsePauliOp, so an error in either side shows up.

  venv-qi/Scripts/python scripts/verify_qiskit.py --rows 40
"""

import argparse
import json

import numpy as np
import pandas as pd
from qiskit import QuantumCircuit
from qiskit.quantum_info import SparsePauliOp, Statevector

from encoding import ROOT, angles, gate_ops


def circuit(theta, n, layers, entangle):
    qc = QuantumCircuit(n)
    for op in gate_ops(theta, n, "Z", layers, entangle):
        if op[0] == "cz":
            qc.cz(op[1], op[2])
        else:
            getattr(qc, op[0])(op[2], op[1])
    return qc


def pauli(n, letter, qubits):
    label = ["I"] * n
    for q in qubits:
        label[n - 1 - q] = letter                  # Qiskit labels: qubit 0 is the rightmost
    return SparsePauliOp("".join(label))


def features(theta, n, layers, entangle):
    sv = Statevector(circuit(theta, n, layers, entangle))
    singles = [[sv.expectation_value(pauli(n, p, [k])).real for k in range(n)] for p in "XYZ"]
    pairs = [[sv.expectation_value(pauli(n, p, [k, k + 1])).real for k in range(n - 1)] for p in "XYZ"]
    return np.concatenate(singles + pairs)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--rows", type=int, default=40)
    p.add_argument("--no-cz", action="store_true")
    args = p.parse_args()
    lock = json.loads((ROOT / "runs/locked_design.json").read_text(encoding="utf-8"))
    cfg = json.loads((ROOT / "runs/qi/tuna17-locked-train-w2/config.json").read_text(encoding="utf-8"))
    n, layers, entangle = len(cfg["chain"]), cfg["layers"], not args.no_cz
    train = pd.read_csv(ROOT / "data/mlg-ulb/modeling/time_split/train.csv")
    rows = pd.concat([train[train.Class == 1].head(args.rows // 2), train[train.Class == 0].head(args.rows - args.rows // 2)])
    theta = angles(rows, cfg["encoding"])
    qk = np.array([features(t, n, layers, entangle) for t in theta])

    from kernel_lab import design_features
    spec = dict(n=n, layers=layers, entangle=entangle, corr=True)
    closed = design_features(theta, spec)
    err = np.abs(qk - closed).max()
    print(f"design: {lock.get('design', lock)}")
    print(f"{len(rows)} train rows, {qk.shape[1]} features each, entangle={entangle}")
    print(f"max |Qiskit statevector - closed form| = {err:.2e}")
    raise SystemExit(0 if err < 1e-10 else 1)


if __name__ == "__main__":
    main()
