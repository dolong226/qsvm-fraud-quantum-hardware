from pathlib import Path
import json
import sys

import joblib
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
CAND = ROOT / "data/mlg-ulb/candidates"
SUBSETS = ROOT / "data/mlg-ulb/subsets"
SPLITS = ROOT / "data/mlg-ulb/splits"
REPORT = ROOT / "reports/ban-giao-buoc-9.md"


def main():
    results = []

    def check(name, ok, note=""):
        results.append((name, bool(ok), note))

    feats = json.loads((CAND / "feature_columns.json").read_text(encoding="utf-8"))
    if isinstance(feats, dict):
        feats = feats["feature_columns"]
    train_meta = pd.read_csv(CAND / "train_metadata.csv")
    train_y = pd.read_csv(CAND / "train_y.csv")["Class"]
    meta = {s: pd.read_csv(CAND / f"{s}_metadata.csv") for s in ("train", "validation", "test")}

    ids = {s: set(m["record_id"]) for s, m in meta.items()}
    check("Split rời nhau", not (ids["train"] & ids["validation"] or ids["train"] & ids["test"] or ids["validation"] & ids["test"]))
    check("Thứ tự Time: train < validation < test",
          meta["train"]["Time"].max() < meta["validation"]["Time"].min()
          and meta["validation"]["Time"].max() < meta["test"]["Time"].min())
    check("X không chứa Class/record_id/Time",
          not ({"Class", "record_id", "Time"} & set(feats)) and len(feats) == 29)

    val_X = pd.read_csv(CAND / "validation_X.csv")
    val_y = pd.read_csv(CAND / "validation_y.csv")
    val_meta = meta["validation"]
    check("Validation tự nhiên (không cân bằng)", abs(val_y["Class"].mean() - 57 / 56957) < 1e-9,
          f"{val_y['Class'].mean()*100:.4f}% gian lận")

    per_subset_ok = {k: True for k in (
        "ID thuộc train", "X/y/metadata khớp dòng", "Cột và thứ tự khớp pipeline", "Số lớp đúng",
        "Không NaN/Inf", "Scaler transform lại khớp Z", "Theta trong [0, pi]", "Validation khớp ID/nhãn")}
    for f in sorted(SUBSETS.glob("pilot_*_seed*")):
        sub_meta = pd.read_csv(f / "metadata.csv")
        sub_y = pd.read_csv(f / "y.csv")["Class"]
        sub_X = pd.read_csv(f / "X.csv")
        sel = json.loads((f / "selected_columns.json").read_text(encoding="utf-8"))
        cols = sel["selected_by_rank"]
        Z, Zv = pd.read_csv(f / "Z_train.csv"), pd.read_csv(f / "Z_validation.csv")
        th, thv = pd.read_csv(f / "theta_train.csv"), pd.read_csv(f / "theta_validation.csv")

        # Rows of the subset must be exactly those train rows with the same labels/features.
        tm = train_meta.set_index("record_id")
        per_subset_ok["ID thuộc train"] &= set(sub_meta["record_id"]) <= ids["train"]
        per_subset_ok["X/y/metadata khớp dòng"] &= (
            len(sub_X) == len(sub_y) == len(sub_meta) == len(Z) == len(th)
            and (train_y.iloc[np.flatnonzero(train_meta["record_id"].isin(sub_meta["record_id"]))].to_numpy() == sub_y.to_numpy()).all()
            and (tm.loc[sub_meta["record_id"], "Time"].to_numpy() == sub_meta["Time"].to_numpy()).all())
        per_subset_ok["Cột và thứ tự khớp pipeline"] &= (
            list(Z.columns) == cols == list(th.columns) == list(Zv.columns)
            and list(sub_X.columns) == feats and len(cols) == 4)
        n_fraud = int(sub_y.sum())
        per_subset_ok["Số lớp đúng"] &= (n_fraud / len(sub_y) == 0.25)
        per_subset_ok["Không NaN/Inf"] &= all(np.isfinite(d.to_numpy()).all() for d in (Z, Zv, th, thv))

        sc = joblib.load(f / "scaler.joblib")
        recomputed = sc["scaler"].transform(val_X[cols])
        per_subset_ok["Scaler transform lại khớp Z"] &= np.allclose(recomputed, Zv.to_numpy(), atol=1e-9)
        per_subset_ok["Theta trong [0, pi]"] &= bool(th.min().min() >= 0 and thv.min().min() >= 0
                                                    and max(th.max().max(), thv.max().max()) <= np.pi + 1e-12)
        vy = pd.read_csv(f / "validation_y.csv")
        vm = pd.read_csv(f / "validation_metadata.csv")
        per_subset_ok["Validation khớp ID/nhãn"] &= (
            len(thv) == len(vy) == len(vm) == len(val_y)
            and (vm["record_id"].to_numpy() == val_meta["record_id"].to_numpy()).all()
            and (vy["Class"].to_numpy() == val_y["Class"].to_numpy()).all())

    for k, v in per_subset_ok.items():
        check(f"{k} (6 subset)", v)

    check("Test chưa transform/tạo góc",
          not any((f / "Z_test.csv").exists() or (f / "theta_test.csv").exists() for f in SUBSETS.glob("pilot_*")))

    ok_all = all(r[1] for r in results)
    lines = ["# Bước 9 — Kiểm tra gói bàn giao", "",
             "Sinh bởi `scripts/verify_handoff.py`. Kết quả: " + ("**tất cả kiểm tra đạt**." if ok_all else "**có kiểm tra không đạt**."),
             "", "| Kiểm tra | Kết quả | Ghi chú |", "| --- | --- | --- |"]
    for name, ok, note in results:
        lines.append(f"| {name} | {'Đạt' if ok else 'KHÔNG ĐẠT'} | {note} |")
    if "--report" in sys.argv:
        REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    for name, ok, _ in results:
        print("OK  " if ok else "FAIL", name.encode("ascii", "replace").decode())
    raise SystemExit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
