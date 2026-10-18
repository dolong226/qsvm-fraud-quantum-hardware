"""Noiseless reference for a hardware run: the same circuits, computed exactly.

Not a stand-in for the chip. It separates what the encoding itself can do from what the
hardware noise takes away: same samples, same gates, same basis changes, exact <Z> after
each basis change, no shots, no noise.

Writes <run_dir>/ideal_expectations.csv with the columns of expectations.csv.

  venv-qi/Scripts/python scripts/ideal_reference.py runs/qi/tuna17-main
"""

from pathlib import Path
import argparse
import json

import numpy as np
import pandas as pd
from qiskit import QuantumCircuit
from qiskit.quantum_info import Pauli, Statevector

from encoding import BASES, gate_ops


def exact_z(ops, n):
    qc = QuantumCircuit(n)
    for op in ops:
        if op[0] == "cz":
            qc.cz(op[1], op[2])
        else:
            getattr(qc, op[0])(op[2], op[1])
    state = Statevector(qc)
    # Pauli labels are little-endian: qubit k is character n-1-k
    return [state.expectation_value(Pauli("I" * (n - 1 - k) + "Z" + "I" * k)).real for k in range(n)]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run_dir", type=Path)
    args = p.parse_args()
    config = json.loads((args.run_dir / "config.json").read_text(encoding="utf-8"))
    n, layers, entangle = len(config["chain"]), config.get("layers"), config.get("entangle", True)
    samples = pd.read_csv(args.run_dir / "samples.csv")
    theta_cols = [f"theta_{i}" for i in range(30)]
    rows = []
    for s in samples.itertuples(index=False):
        theta = [getattr(s, c) for c in theta_cols]
        row = {"record_id": s.record_id, "part": s.part, "Class": s.Class, "weight": s.weight}
        for basis in BASES:
            row.update({f"{basis}_{k}": v for k, v in enumerate(exact_z(gate_ops(theta, n, basis, layers, entangle), n))})
        rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(args.run_dir / "ideal_expectations.csv", index=False)
    print(f"ideal_expectations.csv: {len(out)} samples")


if __name__ == "__main__":
    main()
