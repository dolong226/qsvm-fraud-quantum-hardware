| Model | Qubits | On chip (3 circuits/row) | Seeds | AP mean ± sd | Locked design better (same seeds) |
|---|---|---|---|---|---|
| QSVM, locked design (RY/RZ + CZ) | 15 | yes | 10 | 0.748 ± 0.002 | - |
| QSVM, locked design without CZ | 15 | yes | 10 | 0.752 ± 0.006 | - |
| Brickwork ZZ (team lead), projected | 16 | yes | 3 | 0.733 ± 0.010 | 2/3 |
| Brickwork ZZ (team lead), projected, single | 16 | yes | 3 | 0.736 ± 0.009 | 2/3 |
| ZZ feature map, wide bandwidth grid, projected | 15 | yes | 3 | 0.729 ± 0.015 | 3/3 |
| ZZ feature map, wide bandwidth grid, fidelity | 15 | no (pairs) | 3 | 0.755 ± 0.000 | 0/3 |
| ZZ feature map, projected | 15 | yes | 3 | 0.681 ± 0.025 | 3/3 |
| ZZ feature map, fidelity | 15 | no (pairs) | 3 | 0.644 ± 0.030 | 3/3 |
| ZZ without factor 2 (lead's Quafu test), fidelity | 15 | no (pairs) | 3 | 0.586 ± 0.049 | 3/3 |
| ZZ without factor 2, projected | 15 | yes | 3 | 0.537 ± 0.081 | 3/3 |
| RYRZ+CX (Knights), fidelity | 6 | no (pairs) | 10 | 0.740 ± 0.011 | 7/10 |
| RYRZ+CX (Knights), projected | 6 | yes | 10 | 0.726 ± 0.007 | 10/10 |
| Random forest | - | - | 10 | 0.765 ± 0.004 | 0/10 |
| Logistic regression | - | - | 10 | 0.762 ± 0.018 | 1/10 |
| SVM-RBF | - | - | 10 | 0.715 ± 0.077 | 8/10 |
| SVM, linear kernel | - | - | 10 | 0.772 ± 0.010 | 0/10 |
| XGBoost | - | - | 10 | 0.757 ± 0.013 | 2/10 |
| SVM, polynomial kernel | - | - | 10 | 0.731 ± 0.102 | 1/10 |
| QSVM, data-dependent RZZ instead of CZ | 15 | yes | 10 | 0.741 ± 0.010 | 8/10 |
