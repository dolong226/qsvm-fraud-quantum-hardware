"""Draw one 2-qubit block of the ZZ feature map (Qiskit convention, as sent by the team lead)
next to the locked design, written two ways: with its native CZ, and with the CZ expanded into
ZZ form (P(pi/2) on each qubit, CX - P(-pi/2) - CX), which is the same unitary up to a global
phase (Proposition 1 of reports/quy-trinh-4-phase.pdf). Also checks that equality.

  venv-qi/Scripts/python scripts/draw_blocks.py
"""

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit import ParameterVector
from qiskit.quantum_info import Operator

from encoding import ROOT

OUT = ROOT / "reports/figures"
STYLE = {"name": "iqp"}


def zz_block():
    x = ParameterVector("x", 2)
    qc = QuantumCircuit(2)
    qc.h([0, 1])
    qc.p(2.0 * x[0], 0)
    qc.p(2.0 * x[1], 1)
    qc.cx(0, 1)
    qc.p(2.0 * (np.pi - x[0]) * (np.pi - x[1]), 1)
    qc.cx(0, 1)
    return qc


def ours_native():
    a, b = ParameterVector("a", 2), ParameterVector("b", 2)
    qc = QuantumCircuit(2)
    for k in range(2):
        qc.ry(a[k], k)
        qc.rz(b[k], k)
    qc.cz(0, 1)
    return qc


def ours_zz_form():
    """H then RY(theta), theta = a - pi/2: equal to RY(a) on the |0> input (RY(pi/2)|0> = H|0>)."""
    t, b = ParameterVector("θ", 2), ParameterVector("b", 2)
    qc = QuantumCircuit(2)
    qc.h([0, 1])
    for k in range(2):
        qc.ry(t[k], k)
        qc.rz(b[k], k)
    qc.p(np.pi / 2, 0)
    qc.p(np.pi / 2, 1)
    qc.cx(0, 1)
    qc.p(-np.pi / 2, 1)
    qc.cx(0, 1)
    return qc


def same_up_to_phase(u, v):
    k = np.argmax(np.abs(u))
    ph = v.flat[k] / u.flat[k]
    return abs(abs(ph) - 1) < 1e-12 and np.allclose(u * ph, v)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    from qiskit.quantum_info import Statevector
    byname = lambda qc: {p.name: p for p in qc.parameters}
    for _ in range(5):
        a, b = rng.uniform(0, np.pi, 2), rng.uniform(-np.pi, np.pi, 2)
        n = ours_native(); pn = byname(n)
        n = n.assign_parameters({pn["a[0]"]: a[0], pn["a[1]"]: a[1], pn["b[0]"]: b[0], pn["b[1]"]: b[1]})
        z = ours_zz_form(); pz = byname(z)
        z = z.assign_parameters({pz["θ[0]"]: a[0] - np.pi / 2, pz["θ[1]"]: a[1] - np.pi / 2, pz["b[0]"]: b[0], pz["b[1]"]: b[1]})
        assert Statevector(n).equiv(Statevector(z))
    print("native block |psi> == H + RY(theta) + ZZ-form block |psi> (up to a global phase): 5 random parameter sets")
    for name, qc in (("block_zz_lead", zz_block()), ("block_ours_native", ours_native()), ("block_ours_zz_form", ours_zz_form())):
        fig = qc.draw("mpl", style=STYLE)
        fig.savefig(OUT / f"{name}.png", dpi=200, bbox_inches="tight")
        print("saved", (OUT / f"{name}.png").relative_to(ROOT))


if __name__ == "__main__":
    main()
