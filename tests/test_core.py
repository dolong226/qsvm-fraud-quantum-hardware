"""Checks of the parts every result depends on; no data files needed.

  venv-quafu/Scripts/python -m unittest discover -s tests -v
"""

from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from classical_baseline import SIMPLER, select
from kernel_lab import design_features
from quantum_kernel_team import QuantumKernel


class ClosedForm(unittest.TestCase):
    def test_locked_design_matches_statevector(self):
        """Theorem 1: closed-form expectations == pyquafu statevector, with and without the CZ chain."""
        rng = np.random.default_rng(1)
        for n in (3, 5, 8):
            theta = rng.uniform(0, np.pi, 2 * n)
            closed = design_features(theta[None], dict(n=n, layers=[["ry", "rz"]], entangle=True, corr=True))[0]
            sim = QuantumKernel(n).locked_design(theta).expectations()
            np.testing.assert_allclose(sim, closed, atol=1e-12)

    def test_one_angle_per_qubit(self):
        rng = np.random.default_rng(2)
        theta = rng.uniform(0, np.pi, 6)
        closed = design_features(theta[None], dict(n=6, layers=[["ry"]], entangle=True, corr=True))[0]
        np.testing.assert_allclose(QuantumKernel(6).locked_design(theta).expectations(), closed, atol=1e-12)


class ZZForm(unittest.TestCase):
    def test_cz_equals_zz_with_fixed_angle(self):
        """Proposition 1: CZ = P(pi/2) x P(pi/2) . CX . (I x P(-pi/2)) . CX, up to a global phase."""
        p = lambda a: np.diag([1, np.exp(1j * a)])
        cx = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]])   # control = first factor
        u = np.kron(p(np.pi / 2), p(np.pi / 2)) @ cx @ np.kron(np.eye(2), p(-np.pi / 2)) @ cx
        cz = np.diag([1, 1, 1, -1])
        k = np.argmax(np.abs(u))
        np.testing.assert_allclose(u * (cz.flat[k] / u.flat[k]), cz, atol=1e-12)

    def test_one_zz_block_is_uniform_in_z(self):
        """After H on every qubit, the ZZ block is diagonal: Z-basis probabilities are 1/2^n for any data."""
        rng = np.random.default_rng(3)
        for _ in range(3):
            x = rng.uniform(0, np.pi, 2)
            k = QuantumKernel(2).add_zz(0, 1, x[0], x[1])
            np.testing.assert_allclose(np.abs(k.statevector()) ** 2, 0.25, atol=1e-12)


class Qasm(unittest.TestCase):
    def test_locked_design_export(self):
        theta = np.linspace(0.1, 2.9, 10)
        q = QuantumKernel(5).locked_design(theta).add_basis("X").to_qasm(chain=[7, 3, 9, 1, 4], n_physical=12)
        lines = q.splitlines()
        self.assertIn("qreg q[12];", lines)
        self.assertEqual(sum(l.startswith("cz ") for l in lines), 4)
        self.assertEqual(sum(l.startswith("ry(") for l in lines), 5 + 5)            # data + X-basis rotation
        self.assertIn("measure q[7] -> c[0];", lines)                               # logical 0 -> physical 7
        self.assertIn("cz q[7],q[3];", lines)


class Selection(unittest.TestCase):
    def test_best_and_one_standard_error(self):
        r = [((0.5, 10), [0.854, 0.731, 0.895]), ((0.25, 10), [0.84, 0.707, 0.919]),
             ((0.25, 0.1), [0.792, 0.669, 0.9]), ((0.25, 1), [0.815, 0.704, 0.912])]
        self.assertEqual(select(r, "best", SIMPLER["svm"])[0], (0.5, 10))
        self.assertEqual(select(r, "1se", SIMPLER["svm"])[0], (0.25, 0.1))

    def test_forest_prefers_larger_leaves(self):
        r = [((1,), [0.70, 0.80, 0.90]), ((5,), [0.69, 0.79, 0.88])]
        self.assertEqual(select(r, "1se", SIMPLER["random_forest"])[0], (5,))


class Baselines(unittest.TestCase):
    def test_brickwork_simulator_matches_framework(self):
        from lead_brickwork import brick_states
        x = np.random.default_rng(4).uniform(0, np.pi, 30)
        a = QuantumKernel(16).brickwork_zz(x).statevector()
        self.assertAlmostEqual(abs(np.vdot(a, brick_states(x[None])[0])), 1.0, places=10)

    def test_knights_simulator_matches_framework(self):
        from knights_baseline import ryrz_states
        x = np.random.default_rng(5).uniform(0, np.pi, 30)
        a = QuantumKernel(6).knights_ryrz(x, alpha=0.5).statevector()
        self.assertAlmostEqual(abs(np.vdot(a, ryrz_states(x[None], 0.5)[0])), 1.0, places=10)


if __name__ == "__main__":
    unittest.main()
