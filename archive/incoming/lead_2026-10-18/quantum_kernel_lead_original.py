import numpy as np
import matplotlib.pyplot as plt
from quafu import QuantumCircuit, simulate

class QuantumKernel:
    def __init__(
        self,
        X1: np.ndarray, 
        X2: np.ndarray,
        num: int,
        nshots: int = None,
    ):
        self.X1 = np.asarray(X1, dtype=np.float64)
        self.X2 = np.asarray(X2, dtype=np.float64)

        self.num_features = self.X1.shape[1]
        
        self.num = num
        self.qc = QuantumCircuit(num=num)

    def add_zz(self, q1, q2, x1, x2):
        self.qc.h(q1)
        self.qc.h(q2)

        self.qc.rz(q1, x1)
        self.qc.rz(q2, x2)

        self.qc.cnot(q1, q2)
        self.qc.rz(q2, (np.pi - x1) * (np.pi - x2))
        self.qc.cnot(q1, q2)

        return self

    def create_circuit(self):

        return self

    def measure(self):
        self.qc.measure()
        result = simulate(qc, shots=shots)
        return result.counts

    def draw(self):
        self.qc.plot_circuit(title="Feature Map")
        plt.show()

        return self