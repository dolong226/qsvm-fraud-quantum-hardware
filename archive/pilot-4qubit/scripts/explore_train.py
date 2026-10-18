from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
CAND = ROOT / "data/mlg-ulb/candidates"
OUT = ROOT / "reports"
SPLITS = ["train", "validation", "test"]


def integrity(split, feats):
    X = pd.read_csv(CAND / f"{split}_X.csv")
    y = pd.read_csv(CAND / f"{split}_y.csv")
    meta = pd.read_csv(CAND / f"{split}_metadata.csv")
    assert list(X.columns) == feats, f"{split}: feature order differs"
    assert len(X) == len(y) == len(meta), f"{split}: row counts differ"
    return {
        "rows": len(X),
        "nan_cells": int(X.isna().sum().sum()),
        "inf_cells": int(np.isinf(X.to_numpy()).sum()),
        "class_values": sorted(y["Class"].unique().tolist()),
    }


def main():
    feats = json.loads((CAND / "feature_columns.json").read_text(encoding="utf-8"))
    if isinstance(feats, dict):
        feats = feats["feature_columns"]

    checks = {s: integrity(s, feats) for s in SPLITS}

    X = pd.read_csv(CAND / "train_X.csv")
    y = pd.read_csv(CAND / "train_y.csv")["Class"]

    summary = X.describe(percentiles=[0.01, 0.25, 0.5, 0.75, 0.99]).T
    summary["std"] = X.std(ddof=0)  # same convention as StandardScaler
    summary["nunique"] = X.nunique(dropna=False)
    summary["skew"] = X.skew()

    # Class-wise difference, train only (descriptive; not used to select features here).
    m0, m1 = X[y == 0].mean(), X[y == 1].mean()
    s = X.std(ddof=0).replace(0, np.nan)
    summary["mean_class0"] = m0
    summary["mean_class1"] = m1
    summary["std_mean_diff"] = (m1 - m0) / s

    # Share of train cells/rows beyond |z|>3 using train mean/std (diagnostic only, no clipping applied).
    z = (X - X.mean()) / s
    beyond = z.abs() > 3
    summary["pct_beyond_3sd"] = beyond.mean() * 100
    summary["pct_beyond_3sd_fraud"] = beyond[y == 1].mean() * 100
    summary.index.name = "feature"
    summary.round(6).to_csv(OUT / "train_feature_summary.csv", encoding="utf-8")

    constant = X.columns[X.nunique(dropna=False) <= 1].tolist()
    near_const = summary.index[(summary["std"] < 1e-3) & ~summary.index.isin(constant)].tolist()
    row_beyond = beyond.any(axis=1)
    top_diff = summary["std_mean_diff"].abs().sort_values(ascending=False).head(6)

    result = {
        "integrity": checks,
        "train_rows": len(X),
        "train_fraud": int(y.sum()),
        "constant_columns": constant,
        "near_constant_columns": near_const,
        "cells_beyond_3sd_pct": float(beyond.to_numpy().mean() * 100),
        "rows_beyond_3sd_any_pct": float(row_beyond.mean() * 100),
        "fraud_rows_beyond_3sd_any_pct": float(row_beyond[y == 1].mean() * 100),
        "legit_rows_beyond_3sd_any_pct": float(row_beyond[y == 0].mean() * 100),
        "quarantined_rows": 0,
    }
    (OUT / "train_exploration_step4.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    lines = [
        "# Bước 4 — Khám phá train và kiểm tra vấn đề",
        "",
        "Sinh bởi `scripts/explore_train.py`. Chỉ thống kê/nhãn của train được dùng để mô tả; không sửa hoặc ghi đè bảng ứng viên.",
        "",
        "## Toàn vẹn các split (không dùng để chọn quy tắc)",
        "",
        "| Tập | Số dòng | Ô NaN | Ô Inf | Giá trị Class |",
        "| --- | ---: | ---: | ---: | --- |",
    ]
    for sp, c in checks.items():
        lines.append(f"| {sp} | {c['rows']:,} | {c['nan_cells']} | {c['inf_cells']} | {c['class_values']} |")
    lines += [
        "",
        "Thứ tự 29 cột khớp `feature_columns.json` ở cả ba tập; X, y, metadata cùng số dòng.",
        "",
        "## Trên train",
        "",
        f"- Số dòng: {len(X):,}; gian lận: {int(y.sum())} ({y.mean()*100:.4f}%).",
        f"- Cột hằng: {constant if constant else 'không có'}.",
        f"- Cột gần hằng (độ lệch chuẩn < 1e-3): {near_const if near_const else 'không có'}.",
        f"- Ô thiếu/vô hạn trên train: {checks['train']['nan_cells']} / {checks['train']['inf_cells']} → không cần imputation.",
        f"- Ô có |z|>3 (theo trung bình/độ lệch chuẩn train): {result['cells_beyond_3sd_pct']:.3f}% tổng số ô.",
        f"- Dòng có ít nhất một ô |z|>3: {result['rows_beyond_3sd_any_pct']:.2f}% tổng; "
        f"{result['legit_rows_beyond_3sd_any_pct']:.2f}% ở lớp hợp lệ, {result['fraud_rows_beyond_3sd_any_pct']:.2f}% ở lớp gian lận.",
        "",
        "Sáu feature có chênh lệch trung bình hai lớp lớn nhất (theo độ lệch chuẩn train), chỉ để mô tả — chưa phải kết quả chọn biến:",
        "",
        "| Feature | (mean gian lận − mean hợp lệ)/std |",
        "| --- | ---: |",
    ]
    for f in top_diff.index:
        lines.append(f"| {f} | {summary.loc[f, 'std_mean_diff']:+.3f} |")
    lines += [
        "",
        "## Quyết định xử lý",
        "",
        "- Không loại dòng nào; không có dòng bị cách ly (0 record_id).",
        "- Giá trị cực đoan được giữ nguyên; chưa có căn cứ coi là lỗi. Tỷ lệ |z|>3 ở lớp gian lận cần xem lại khi chốt clipping ở bước 8.",
        "- Không đổi bảng X/y/metadata đã bàn giao; không cần cập nhật manifest.",
        "",
        "Chi tiết từng feature: `reports/train_feature_summary.csv`; số liệu máy đọc: `reports/train_exploration_step4.json`.",
        "",
    ]
    if "--report" in sys.argv:
        (OUT / "kham-pha-train-buoc-4.md").write_text("\n".join(lines), encoding="utf-8")
    if "--report" in sys.argv:
        print(f"Wrote {OUT / 'kham-pha-train-buoc-4.md'}")


if __name__ == "__main__":
    main()
