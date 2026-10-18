"""Draw the full locked circuit (15 qubits, all 30 features) in Qiskit's style, two ways:
  native   RY(a_k) RZ(b_k) on every qubit, CZ on even then odd chain edges, basis change, measure
           (what runs on Tuna-17; logical qubit k sits on physical qubit chain[k])
  zz_form  the same unitary written in the ZZ-feature-map skeleton: each CZ as P(pi/2) on both
           qubits and CX - P(-pi/2) - CX (Proposition 1), checked numerically against the native form
Gate labels name the feature each angle carries. Also writes the 30-qubit Baihua circuit.

  venv-qi/Scripts/python scripts/draw_full_circuit.py
"""

import json

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit import Gate, Parameter
from qiskit.quantum_info import Operator

from encoding import ROOT

OUT = ROOT / "reports/figures"
STYLE = {"name": "iqp"}


def features(run):
    cfg = json.loads((ROOT / run / "config.json").read_text(encoding="utf-8"))
    return cfg["encoding"]["features"], cfg["chain"], cfg["layers"]


def circuit(n, names, layers, zz_form=False, measure=True, h_form=False):
    """h_form: draw RY(a), a = pi/2 + theta, as H then RY(theta) (equal on the |0> input, since
    RY(pi/2)|0> = H|0>); theta = arctan(u/2) is then the data part of the RY angle."""
    per = len(names) // n
    qc = QuantumCircuit(n)
    params = []
    if h_form:
        qc.h(range(n))
    for k in range(n):
        for j, gate in enumerate(layers[0]):
            f = names[per * k + j]
            letter = ("θ" if h_form else "a") if gate == "ry" else "b"
            p = Parameter(f"{letter}[{f}]")
            params.append(p)
            getattr(qc, gate)(p, k)
    qc.barrier()
    edges = [(k, k + 1) for k in range(n - 1)]
    for a, b in edges[0::2] + edges[1::2]:
        if zz_form:
            qc.p(np.pi / 2, a)
            qc.p(np.pi / 2, b)
            qc.cx(a, b)
            qc.p(-np.pi / 2, b)
            qc.cx(a, b)
        else:
            qc.cz(a, b)
    if measure:
        qc.barrier()
        meas = Gate("measure_basis", 1, [], label=r"$\langle\sigma\rangle$")   # basis change to sigma in {X,Y,Z}, then measure: one box
        for k in range(n):
            qc.append(meas, [k])
    return qc, params


def check(n, names, layers):
    nat, p1 = circuit(n, names, layers, measure=False)
    zz, p2 = circuit(n, names, layers, zz_form=True, measure=False)
    vals = np.random.default_rng(0).uniform(0, np.pi, len(p1))
    u = Operator(nat.assign_parameters(dict(zip(p1, vals)))).data
    v = Operator(zz.assign_parameters(dict(zip(p2, vals)))).data
    k = np.argmax(np.abs(u))
    ph = v.flat[k] / u.flat[k]
    return abs(abs(ph) - 1) < 1e-10 and np.allclose(u * ph, v)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    names, chain, layers = features("runs/qi/tuna17-locked-train-w2")
    small = 6                                           # the unitary check on 15 qubits is too big; use the first 6
    sub = [f for k in range(small) for f in names[2 * k:2 * k + 2]]
    print("native == ZZ form up to a global phase (6-qubit cut, same gates):", check(small, sub, layers))
    from qiskit.quantum_info import Statevector
    a, th, b = 1.234, 1.234 - np.pi / 2, 0.567
    one = QuantumCircuit(1); one.ry(a, 0); one.rz(b, 0)
    two = QuantumCircuit(1); two.h(0); two.ry(th, 0); two.rz(b, 0)
    print("RY(pi/2 + theta)|0> == RY(theta) H |0>:", Statevector(one).equiv(Statevector(two)))
    for tag, zz, hf in (("native", False, False), ("zz_form", True, True)):
        qc, _ = circuit(15, names, layers, zz_form=zz, h_form=hf)
        fig = qc.draw("mpl", style=STYLE, fold=-1)
        for ext in ("png", "pdf"):
            fig.savefig(OUT / f"locked_15q_{tag}.{ext}", dpi=170, bbox_inches="tight")
        print("saved", f"reports/figures/locked_15q_{tag}.png/.pdf", "ops:", dict(qc.count_ops()))
    print("Tuna-17 physical qubits for q0..q14:", chain)
    names30, chain30, layers30 = features("runs/sqc/baihua30-pilot")
    qc, _ = circuit(30, names30, layers30)
    fig = qc.draw("mpl", style=STYLE, fold=-1)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"baihua_30q_native.{ext}", dpi=140, bbox_inches="tight")
    print("saved reports/figures/baihua_30q_native.png/.pdf ops:", dict(qc.count_ops()))


if __name__ == "__main__":
    main()


def zz_full(names, n=15, reps=2):
    """ZZ feature map (Qiskit convention, factor 2), 15 qubits, 2 blocks re-uploading the 30 features."""
    qc = QuantumCircuit(n)
    for r in range(reps):
        x = [Parameter(f"x[{names[n * r + k]}]") for k in range(n)]
        qc.h(range(n))
        for k in range(n):
            qc.p(2.0 * x[k], k)
        for k in range(n - 1):
            qc.cx(k, k + 1)
            qc.p(2.0 * (np.pi - x[k]) * (np.pi - x[k + 1]), k + 1)
            qc.cx(k, k + 1)
        qc.barrier()
    meas = Gate("measure_basis", 1, [], label=r"$\langle\sigma\rangle$")
    for k in range(n):
        qc.append(meas, [k])
    return qc


if __name__ == "__main__":
    names, _, _ = features("runs/qi/tuna17-locked-train-w2")
    qc = zz_full(names)
    fig = qc.draw("mpl", style=STYLE, fold=-1)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"zz_15q_2reps.{ext}", dpi=120, bbox_inches="tight")
    print("saved reports/figures/zz_15q_2reps.png/.pdf ops:", dict(qc.count_ops()), "depth", qc.depth())


def lead_form(n, names, theta=None):
    """The locked circuit in the exact shape of the lead's ZZ block: H, RY(theta), P(local phase),
    then for each chain edge in order CX - P(-pi/2) - CX. The local phase is b_k plus pi/2 for every
    CZ touching qubit k (P(pi/2) at the chain ends, P(pi) inside), RZ(b) written as P(b) (they differ by
    a global phase). theta: numeric angles (30, encoding order) to bind, or None for symbols."""
    qc = QuantumCircuit(n)
    qc.h(range(n))
    for k in range(n):
        deg = (k > 0) + (k < n - 1)
        if theta is None:
            t, b = Parameter(f"θ[{names[2 * k]}]"), Parameter(f"b[{names[2 * k + 1]}]")
        else:
            t, b = theta[2 * k] - np.pi / 2, theta[2 * k + 1]
        qc.ry(t, k)
        qc.p(b + deg * np.pi / 2, k)
    for k in range(n - 1):
        qc.cx(k, k + 1)
        qc.p(-np.pi / 2, k + 1)
        qc.cx(k, k + 1)
    return qc


def verify_lead_form(run="runs/qi/tuna17-locked-train-w2", rows=3):
    """Full 15-qubit check on real encoded rows: lead_form state == native (gate_ops) state up to a
    global phase, and its 87 Pauli expectations == the closed form used everywhere else."""
    import pandas as pd
    from qiskit.quantum_info import SparsePauliOp, Statevector
    from encoding import gate_ops
    from kernel_lab import design_features
    names, chain, layers = features(run)
    n = len(chain)
    samples = pd.read_csv(ROOT / run / "samples.csv").head(rows)
    th = samples[[f"theta_{i}" for i in range(30)]].to_numpy()
    closed = design_features(th, dict(n=n, layers=layers, entangle=True, corr=True))
    worst_state, worst_feat = 0.0, 0.0
    for t, cf in zip(th, closed):
        native = QuantumCircuit(n)
        for op in gate_ops(t, n, "Z", layers, True):
            native.cz(op[1], op[2]) if op[0] == "cz" else getattr(native, op[0])(op[2], op[1])
        s1, s2 = Statevector(native), Statevector(lead_form(n, names, t))
        worst_state = max(worst_state, 1 - abs(np.vdot(s1.data, s2.data)))
        lab = lambda p, qs: SparsePauliOp("".join(p if n - 1 - i in qs else "I" for i in range(n)))
        f = [s2.expectation_value(lab(p, [k])).real for p in "XYZ" for k in range(n)]
        f += [s2.expectation_value(lab(p, [k, k + 1])).real for p in "XYZ" for k in range(n - 1)]
        worst_feat = max(worst_feat, np.abs(np.array(f) - cf).max())
    print(f"lead form, {rows} real rows, 15 qubits: 1 - |<native|lead form>| <= {worst_state:.1e}, "
          f"max |expectation - closed form| = {worst_feat:.1e}")


if __name__ == "__main__":
    verify_lead_form()
    names, _, _ = features("runs/qi/tuna17-locked-train-w2")
    qc = lead_form(15, names)
    qc.barrier()
    meas = Gate("measure_basis", 1, [], label=chr(36) + chr(92) + "langle" + chr(92) + "sigma" + chr(92) + "rangle" + chr(36))
    for k in range(15):
        qc.append(meas, [k])
    fig = qc.draw("mpl", style=STYLE, fold=-1)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"locked_15q_lead_form.{ext}", dpi=150, bbox_inches="tight")
    print("saved reports/figures/locked_15q_lead_form.png/.pdf ops:", dict(qc.count_ops()), "depth", qc.depth())
