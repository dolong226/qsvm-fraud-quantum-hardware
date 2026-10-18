"""Team framework for quantum feature maps, following the team lead's quantum_kernel.py (pyquafu).

Kept from the lead's file: the QuantumKernel class, its pyquafu QuantumCircuit, add_zz (one "ZZ cluster":
H, H, RZ(x1), RZ(x2), CX - RZ((pi - x1)(pi - x2)) - CX), measure() and draw().
Fixed: measure() used undefined names (qc, shots); nshots was not stored; create_circuit was empty.
Added, so every member's design lives in the same class and can be tested the same way:
  brickwork_zz(x)    the lead's idea: ZZ clusters laid like bricks, layer A on pairs (0,1),(2,3),...,
                     layer B on pairs (1,2),(3,4),...; 16 qubits -> 8 + 7 = 15 clusters = 30 features
  locked_design(x)   this project's locked circuit: RY(a_k) RZ(b_k) on qubit k, CZ on even then odd
                     chain edges (a, b already computed by scripts/encoding.py)
  knights_ryrz(x)    the teammate's RYRZ+CX map (6 qubits, 5 blocks, CX ladder between blocks)
  add_basis(basis)   rotation before a Z measurement so it reads X, Y or Z (X: RY(-pi/2), Y: RX(pi/2))
  statevector(), expectations() (<X>, <Y>, <Z> and neighbour correlators), fidelity(other)
  to_qasm()          OpenQASM 2.0 of the circuit, optionally on physical qubits: the chip runners
                     (qi_run.py for Tuna-17, sqc_run.py for Baihua) take their circuits from here
self.qc records the gates with pyquafu's call signatures (h(pos), rz(pos, angle), cnot(ctrl, tar), ...), so the
lead's code reads the same; a real pyquafu circuit is built only to simulate, measure or draw. That lets the
same class run in venv-qi (Qiskit, Quantum Inspire), where pyquafu cannot be installed.

  venv-quafu/Scripts/python scripts/quantum_kernel_team.py      # self-test of the three designs
"""

import numpy as np


class _Gates:
    """Gate list with pyquafu's QuantumCircuit call signatures."""

    def __init__(self, num):
        self.num, self.ops = num, []

    def h(self, pos): self.ops.append(("h", (pos,), None))
    def x(self, pos): self.ops.append(("x", (pos,), None))
    def rx(self, pos, para): self.ops.append(("rx", (pos,), float(para)))
    def ry(self, pos, para): self.ops.append(("ry", (pos,), float(para)))
    def rz(self, pos, para): self.ops.append(("rz", (pos,), float(para)))
    def cnot(self, ctrl, tar): self.ops.append(("cx", (ctrl, tar), None))
    def cz(self, ctrl, tar): self.ops.append(("cz", (ctrl, tar), None))

    def to_quafu(self):
        from quafu import QuantumCircuit
        qc = QuantumCircuit(self.num)
        for name, q, a in self.ops:
            if name == "cx":
                qc.cnot(*q)
            elif name == "cz":
                qc.cz(*q)
            elif a is None:
                getattr(qc, name)(q[0])
            else:
                getattr(qc, name)(q[0], a)
        return qc


class QuantumKernel:
    def __init__(self, num: int, nshots: int = 0):
        self.num = num
        self.nshots = nshots
        self.qc = _Gates(num)

    # ---- building blocks -------------------------------------------------------------------
    def add_zz(self, q1, q2, x1, x2):
        """The lead's ZZ cluster (as in quantum_kernel.py: no factor 2 on the angles)."""
        self.qc.h(q1)
        self.qc.h(q2)
        self.qc.rz(q1, x1)
        self.qc.rz(q2, x2)
        self.qc.cnot(q1, q2)
        self.qc.rz(q2, (np.pi - x1) * (np.pi - x2))
        self.qc.cnot(q1, q2)
        return self

    def add_ryrz(self, q, a, b):
        self.qc.ry(q, a)
        self.qc.rz(q, b)
        return self

    def add_cz(self, q1, q2):
        self.qc.cz(q1, q2)
        return self

    # ---- whole feature maps ----------------------------------------------------------------
    def brickwork_zz(self, x):
        """Lead's idea: 2 features per cluster, clusters interleaved. len(x) = 2 * clusters."""
        pairs = [(k, k + 1) for k in range(0, self.num - 1, 2)] + [(k, k + 1) for k in range(1, self.num - 1, 2)]
        if len(x) != 2 * len(pairs):
            raise ValueError(f"{self.num} qubits hold {len(pairs)} clusters = {2 * len(pairs)} features, got {len(x)}")
        for i, (q1, q2) in enumerate(pairs):
            self.add_zz(q1, q2, x[2 * i], x[2 * i + 1])
        return self

    def locked_design(self, theta):
        """theta: 30 angles in encoding order. 15 qubits: qubit k gets RY(theta[2k]) RZ(theta[2k+1]);
        30 qubits (the Baihua run): qubit k gets RY(theta[k]). Then CZ on even, then odd chain edges."""
        n = self.num
        per = len(theta) // n
        if per * n != len(theta) or per not in (1, 2):
            raise ValueError(f"locked_design takes 1 or 2 angles per qubit, got {len(theta)} for {n} qubits")
        for k in range(n):
            if per == 2:
                self.add_ryrz(k, theta[2 * k], theta[2 * k + 1])
            else:
                self.qc.ry(k, theta[k])
        edges = [(k, k + 1) for k in range(n - 1)]
        for q1, q2 in edges[0::2] + edges[1::2]:
            self.add_cz(q1, q2)
        return self

    def knights_ryrz(self, x, alpha=0.25, blocks=5):
        n = self.num
        for q in range(n):
            self.qc.h(q)
        for b in range(blocks):
            for j in range(n):
                self.qc.ry(j, alpha * x[n * b + j])
                self.qc.rz(j, alpha * x[n * b + j])
            if b < blocks - 1:
                for c in range(n - 1):
                    self.qc.cnot(c, c + 1)
        return self

    def create_circuit(self, x, design="brickwork_zz", **kw):
        return getattr(self, design)(x, **kw)

    def add_basis(self, basis):
        """Rotate every qubit so that a Z measurement reads `basis` (same gates as encoding.gate_ops)."""
        for q in range(self.num):
            if basis == "X":
                self.qc.ry(q, -np.pi / 2)
            elif basis == "Y":
                self.qc.rx(q, np.pi / 2)
        return self

    def to_qasm(self, measure=True, chain=None, n_physical=None, x_as_rx=False):
        """OpenQASM 2.0. chain: physical qubit of each logical qubit (default: the same index);
        n_physical: size of the quantum register; x_as_rx: write X as RX(pi) (chips without native X).
        Measurement k always goes to classical bit k, so bit k of the result is logical qubit k."""
        chain = list(range(self.num)) if chain is None else list(chain)
        lines = ["OPENQASM 2.0;", 'include "qelib1.inc";', f"qreg q[{n_physical or self.num}];", f"creg c[{self.num}];"]
        for name, q, a in self.qc.ops:
            phys = ",".join(f"q[{chain[k]}]" for k in q)
            if name == "x" and x_as_rx:
                lines.append(f"rx({np.pi!r}) {phys};")
            elif a is None:
                lines.append(f"{name} {phys};")
            else:
                lines.append(f"{name}({a!r}) {phys};")
        if measure:
            lines += [f"measure q[{chain[k]}] -> c[{k}];" for k in range(self.num)]
        return "\n".join(lines) + "\n"

    # ---- reading the circuit out ----------------------------------------------------------
    def statevector(self):
        """Exact state (quafu statevector simulator; bit k of the index = qubit k)."""
        from quafu import simulate
        return np.asarray(simulate(self.qc.to_quafu()).get_statevector())

    def expectations(self):
        """<X_k>, <Y_k>, <Z_k>, then <X_k X_k+1>, <Y_k Y_k+1>, <Z_k Z_k+1>: the projected-kernel features."""
        psi = self.statevector().reshape((2,) * self.num)      # axis j = qubit num-1-j
        rot = {"X": np.array([[1, 1], [1, -1]]) / np.sqrt(2),   # H: X -> Z
               "Y": np.array([[1, -1j], [1, 1j]]) / np.sqrt(2),  # H S^dagger: Y -> Z
               "Z": np.eye(2)}
        n, singles, pairs = self.num, [], []
        for p in "XYZ":
            phi = psi
            for k in range(n):
                phi = np.moveaxis(np.tensordot(rot[p], phi, axes=([1], [n - 1 - k])), 0, n - 1 - k)
            prob = np.abs(phi) ** 2
            z = lambda k: np.array([1, -1]).reshape([2 if j == n - 1 - k else 1 for j in range(n)])
            singles.append([float((prob * z(k)).sum()) for k in range(n)])
            pairs.append([float((prob * z(k) * z(k + 1)).sum()) for k in range(n - 1)])
        return np.concatenate(singles + pairs)

    def fidelity(self, other):
        return float(abs(np.vdot(self.statevector(), other.statevector())) ** 2)

    def measure(self):
        """Counts with self.nshots shots on the quafu simulator (all qubits, computational basis)."""
        from quafu import simulate
        qc = self.qc.to_quafu()
        qc.measure(list(range(self.num)))
        return simulate(qc, shots=self.nshots).counts

    def draw(self):
        import matplotlib.pyplot as plt
        self.qc.to_quafu().plot_circuit(title="Feature Map")
        plt.show()
        return self


def _self_test():
    """Each design built in this framework (quafu) against an independent calculation."""
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parent))
    from kernel_lab import design_features
    rng = np.random.default_rng(0)

    theta = rng.uniform(0, np.pi, 30)
    mine = QuantumKernel(15).locked_design(theta).expectations()
    closed = design_features(theta[None], dict(n=15, layers=[["ry", "rz"]], entangle=True, corr=True))[0]
    print(f"locked design (quafu) vs closed form: max |diff| = {np.abs(mine - closed).max():.1e}")

    from knights_baseline import ryrz_states
    x = rng.uniform(0, np.pi, 30)
    a = QuantumKernel(6).knights_ryrz(x, alpha=0.5).statevector()
    b = ryrz_states(x[None], 0.5)[0]
    print(f"Knights RYRZ+CX (quafu) vs project simulator: 1 - |overlap| = {1 - abs(np.vdot(a, b)):.1e}")

    from lead_brickwork import brick_states
    x = rng.uniform(0, np.pi, 30)
    a = QuantumKernel(16).brickwork_zz(x).statevector()
    b = brick_states(x[None])[0]
    print(f"lead brickwork ZZ (quafu) vs project simulator: 1 - |overlap| = {1 - abs(np.vdot(a, b)):.1e}")
    z = QuantumKernel(16).brickwork_zz(x).expectations()
    print(f"lead brickwork ZZ: <Z> on the end qubits = {z[32]:.3f}, {z[47]:.3f} (always 0: only diagonal gates after their H)")


if __name__ == "__main__":
    _self_test()
