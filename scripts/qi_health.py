"""Readout health check of a Quantum Inspire chip: one idle circuit and one X on every qubit.

Prints, per physical qubit, P(read 1 | prepared 0) and P(read 1 | prepared 1) and saves them
to runs/qi/<chip>_health_<date>.json. Run it before a long job and after any sign of drift
(the calibration circuits of a run moving away from earlier runs).

  venv-qi/Scripts/python scripts/qi_health.py --backend Tuna-17
"""

from datetime import datetime
import argparse
import json
import time

from qiskit import QuantumCircuit, transpile
from qiskit_quantuminspire.qi_provider import QIProvider

from encoding import ROOT


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--backend", default="Tuna-17")
    p.add_argument("--shots", type=int, default=4096)
    args = p.parse_args()
    backend = QIProvider().get_backend(args.backend)
    n = backend.num_qubits
    circuits = []
    for name, flip in (("cal0", False), ("cal1", True)):
        qc = QuantumCircuit(n, n, name=name)
        if flip:
            qc.x(range(n))
        qc.measure(range(n), range(n))
        circuits.append(transpile(qc, backend=backend, initial_layout=list(range(n)), optimization_level=0))
    job = backend.run(circuits, shots=args.shots)
    print("submitted", job.batch_job_id, flush=True)
    while not job.done():
        time.sleep(60)
    result = job.result(wait_for_results=False)
    rows = {}
    for exp in result.results:
        key = exp.header["name"] if isinstance(exp.header, dict) else exp.header.name
        counts = result.get_counts(key)
        shots = sum(counts.values())
        rows[key] = [round(sum(v for b, v in counts.items() if b[-1 - k] == "1") / shots, 3) for k in range(n)]
    out = ROOT / "runs/qi" / f"{args.backend.lower()}_health_{datetime.now():%m%d_%H%M}.json"
    out.write_text(json.dumps({"time": datetime.now().isoformat(), **rows}, indent=1), encoding="utf-8")
    print("P(read 1 | prepared 0):", rows["cal0"])
    print("P(read 1 | prepared 1):", rows["cal1"])
    print("saved", out.relative_to(ROOT))


if __name__ == "__main__":
    main()
