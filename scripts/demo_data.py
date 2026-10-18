"""Data for the alert demo page (reports/demo/): one JSON with the transactions the page can show.

Rows: the 250 valid.csv transactions with the highest QSVM score, every valid fraud, and 60 random
legitimate ones (seed 0). For each: Amount, label, the 15 x 2 rotation angles with the features they carry,
the 87 noiseless expectations (closed form), the chip expectations when the row has been measured on
Tuna-17 (runs/qi/tuna17-locked-valid500-w2, readout-corrected), and the rank of the row under QSVM and the
classical models among all 56,957 valid rows. Scores come from runs/cache/scores_v3/ (proposal_metrics.py,
seed 0). Summary metrics come from runs/proposal_metrics_s0-9.csv.

  venv-quafu/Scripts/python scripts/demo_data.py
"""

import json

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from classical_baseline import read_part
from encoding import ROOT, angles, fit_encoding
from eval_chip_trained import SPEC, chip_rows
from kernel_lab import SPECS, analytic_one_layer

SCORES = ROOT / "runs/cache/scores_v3"
VALID_RUN = ROOT / "runs/qi/tuna17-locked-valid500-w2"
MODELS = {"qsvm": "QSVM (mạch đã khóa)", "random_forest": "Random forest", "logistic": "Logistic regression",
          "xgboost": "XGBoost", "svm_rbf": "SVM-RBF", "svm_linear": "SVM tuyến tính", "svm_poly": "SVM đa thức"}


def main():
    valid = read_part("time_split", "valid")
    sp = SPECS[SPEC]
    enc = fit_encoding(ROOT / "data/mlg-ulb/modeling/time_split/train.csv", sp["scale"], sp["order"], sp["n"],
                       sp["layers"], sp["equator"], sp["weight_power"])
    y, amount = valid["Class"].to_numpy(), valid["Amount"].to_numpy()
    ranks = {}
    for key in MODELS:
        s = np.load(SCORES / f"seed0_{key}.npy").astype(float)
        ranks[key] = (len(s) + 1 - rankdata(s, method="ordinal")).astype(int)        # 1 = highest score
    order = np.argsort(ranks["qsvm"])
    rng = np.random.default_rng(0)
    legit = np.flatnonzero(y == 0)
    pick = np.unique(np.concatenate([order[:250], np.flatnonzero(y == 1), rng.choice(legit, 60, replace=False)]))
    rows = valid.iloc[pick]
    theta = angles(rows, enc)
    ideal = analytic_one_layer(theta, sp)
    chip = {}
    if (VALID_RUN / "results.jsonl").exists():
        x, kept, _ = chip_rows(VALID_RUN, valid, sp["n"], corrected=True)
        chip = {str(r): x[i] for i, r in enumerate(kept["record_id"])}
    feats = enc["features"]
    out_rows = []
    for j, i in enumerate(pick):
        rid = str(valid["record_id"].iat[i])
        out_rows.append({
            "id": rid, "amount": round(float(amount[i]), 2), "fraud": int(y[i]),
            "time": int(valid["Time"].iat[i]),
            "a": [round(float(v), 4) for v in theta[j, 0::2]], "b": [round(float(v), 4) for v in theta[j, 1::2]],
            "ideal": [round(float(v), 4) for v in ideal[j]],
            "chip": [round(float(v), 4) for v in chip[rid]] if rid in chip else None,
            "rank": {k: int(ranks[k][i]) for k in MODELS},
        })
    m = pd.read_csv(ROOT / "runs/proposal_metrics_s0-9.csv")
    m["key"] = m.model.str.split(" ").str[0].str.lower()
    summary = []
    for key, label in MODELS.items():
        g = m[m.key == key]
        summary.append({"key": key, "label": label, "ap": round(g.ap.mean(), 4), "ap_sd": round(g.ap.std(), 4),
                        **{f"{k}": round(g[k].mean(), 4) for k in ("precision@50", "recall@50", "precision@100",
                                                                     "recall@100", "f1@100", "false_alarm_rate@100")},
                        "us_per_tx": round(g.score_us_per_tx.mean(), 2)})
    money = {}
    for key in MODELS:
        o = np.argsort(ranks[key])
        money[key] = {str(n): round(float(amount[o[:n]][y[o[:n]] == 1].sum()), 2) for n in (25, 50, 75, 100, 150, 200)}
    data = {"n_valid": int(len(valid)), "n_fraud": int(y.sum()), "fraud_total": round(float(amount[y == 1].sum()), 2),
            "qubit_features": [[feats[2 * k], feats[2 * k + 1]] for k in range(sp["n"])],
            "observables": [f"X{k}" for k in range(15)] + [f"Y{k}" for k in range(15)] + [f"Z{k}" for k in range(15)]
                           + [f"X{k}X{k+1}" for k in range(14)] + [f"Y{k}Y{k+1}" for k in range(14)]
                           + [f"Z{k}Z{k+1}" for k in range(14)],
            "models": MODELS, "summary": summary, "money": money, "rows": out_rows,
            "chip_rows": sum(r["chip"] is not None for r in out_rows)}
    out = ROOT / "reports/demo/demo_data.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    out.write_text(text, encoding="utf-8")
    page = (out.parent / "template.html").read_text(encoding="utf-8").replace("__DATA__", text.replace("</", "<\\/"))
    (out.parent / "qsvm-canh-bao.html").write_text(page, encoding="utf-8")
    print(f"{len(out_rows)} rows ({data['chip_rows']} with chip data), {out.stat().st_size / 1e3:.0f} kB -> {out}; "
          f"page -> {out.parent / 'qsvm-canh-bao.html'}")


if __name__ == "__main__":
    main()
