"""Quafu side of the circuit: pick a qubit chain on the chip and build pyquafu circuits.

The encoding and the gate sequence live in encoding.py.
"""

import math

import numpy as np
from quafu import QuantumCircuit

from encoding import BASES, FEATURES, ROOT, angles, fit_encoding, gate_ops  # noqa: F401 (re-exported)


def best_chain(chip_info, length):
    """Simple path of `length` qubits maximising the product of CZ and 1q gate fidelities."""
    qubits, edges = chip_info["qubits_info"], chip_info["topological_structure"]
    adj = {}
    for edge, value in edges.items():
        a, b = edge.split("_")
        weight = -math.log(value["CZ"]["fidelity"])
        adj.setdefault(a, {})[b] = weight
        adj.setdefault(b, {})[a] = weight
    node_cost = {q: -math.log(v["single_qubit_gate_fidelity"]) for q, v in qubits.items()}
    best = [math.inf, None]

    def extend(path, cost):
        if cost >= best[0]:
            return
        if len(path) == length:
            best[:] = [cost, list(path)]
            return
        for nxt, weight in sorted(adj[path[-1]].items(), key=lambda item: item[1]):
            if nxt not in path and nxt in node_cost:
                path.append(nxt)
                extend(path, cost + weight + node_cost[nxt])
                path.pop()

    for start in adj:
        if start in node_cost:
            extend([start], node_cost[start])
    return best[1], math.exp(-best[0])


def build_circuit(theta, basis, chain, n_physical):
    """theta: 30 angles of one sample; chain: physical qubit indices along the path."""
    qc = QuantumCircuit(n_physical)
    for op in gate_ops(theta, len(chain), basis):
        if op[0] == "cz":
            qc.cz(chain[op[1]], chain[op[2]])
        else:
            getattr(qc, op[0])(chain[op[1]], op[2])
    qc.measure(list(chain), list(range(len(chain))))
    return qc


def bit_order_circuit(chain, n_physical):
    """Flip only the first chain qubit; tells which end of the returned bitstring is cbit 0."""
    qc = QuantumCircuit(n_physical)
    qc.rx(chain[0], np.pi)
    qc.measure(list(chain), list(range(len(chain))))
    return qc
