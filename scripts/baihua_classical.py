"""Baihua 30-qubit pilot (60 train rows) vs classical models on the same rows, leave-one-out AUC with
bootstrap 95% intervals; the quantum numbers come from scripts/sqc_analyze.py.

  venv-quafu/Scripts/python scripts/baihua_classical.py
"""
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import LeaveOneOut, cross_val_predict
from encoding import ROOT
R = str(ROOT) + "/"
s = pd.read_csv(R + "runs/sqc/baihua30-pilot/samples.csv")
F = ["Time", *[f"V{i}" for i in range(1, 29)], "Amount"]
raw = pd.read_csv(R + "data/mlg-ulb/creditcard_with_id.csv").set_index("record_id")
X = raw.loc[s.record_id, F].to_numpy(); y = s.Class.to_numpy()
T = s[[f"theta_{i}" for i in range(30)]].to_numpy()
def loo_kernel(x):  # same scorer as sqc_analyze.py
    d = ((x[:, None] - x[None]) ** 2).sum(-1); np.fill_diagonal(d, np.inf)
    k = np.exp(-d / np.median(d[np.isfinite(d)]))
    return (k * (y == 1)).sum(1) / (y == 1).sum() - (k * (y == 0)).sum(1) / (y == 0).sum()
def boot(sc, B=2000, rng=np.random.default_rng(0)):
    a = []
    for _ in range(B):
        i = rng.integers(0, len(y), len(y))
        if 0 < y[i].sum() < len(i): a.append(roc_auc_score(y[i], sc[i]))
    return np.percentile(a, [2.5, 97.5])
res = {}
res["Gaussian kernel, raw features (robust-scaled)"] = loo_kernel(RobustScaler().fit_transform(X))
res["Gaussian kernel, same encoded angles theta"] = loo_kernel(T)
loo = LeaveOneOut()
for name, m in [("Logistic", make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))),
                ("Random Forest", RandomForestClassifier(500, random_state=0)),
                ("SVM-RBF", make_pipeline(StandardScaler(), SVC(probability=False)))]:
    meth = "decision_function" if name != "Random Forest" else "predict_proba"
    p = cross_val_predict(m, X, y, cv=loo, method=meth)
    res[name + " (LOO)"] = p[:, 1] if p.ndim == 2 else p
for k, v in res.items():
    lo, hi = boot(v); print(f"{k:48s} AUC {roc_auc_score(y, v):.3f}  [{lo:.3f}, {hi:.3f}]")
