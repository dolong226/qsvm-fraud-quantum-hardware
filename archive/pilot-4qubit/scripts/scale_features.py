from pathlib import Path
import json
import sys

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]
SUBSETS = ROOT / "data/mlg-ulb/subsets"
CAND = ROOT / "data/mlg-ulb/candidates"
REPORT = ROOT / "reports/chuan-hoa-buoc-7.md"


def main():
    val_X = pd.read_csv(CAND / "validation_X.csv")
    val_y = pd.read_csv(CAND / "validation_y.csv")
    val_meta = pd.read_csv(CAND / "validation_metadata.csv")
    assert len(val_X) == len(val_y) == len(val_meta)

    rows = []
    for folder in sorted(SUBSETS.glob("pilot_*_seed*")):
        info = json.loads((folder / "selected_columns.json").read_text(encoding="utf-8"))
        cols = info["selected_by_rank"]  # qubit order: F descending
        X = pd.read_csv(folder / "X.csv")[cols]

        scaler = StandardScaler().fit(X)  # ddof=0
        Z = pd.DataFrame(scaler.transform(X), columns=cols)
        Zv = pd.DataFrame(scaler.transform(val_X[cols]), columns=cols)

        for name, df in (("train", Z), ("validation", Zv)):
            assert np.isfinite(df.to_numpy()).all(), f"{folder.name} {name}: non-finite"
        assert np.allclose(Z.mean(), 0, atol=1e-9) and np.allclose(Z.std(ddof=0), 1, atol=1e-9)

        Z.to_csv(folder / "Z_train.csv", index=False)
        Zv.to_csv(folder / "Z_validation.csv", index=False)
        val_y.to_csv(folder / "validation_y.csv", index=False)
        val_meta.to_csv(folder / "validation_metadata.csv", index=False)
        joblib.dump({"scaler": scaler, "columns": cols}, folder / "scaler.joblib")
        (folder / "scaler_info.json").write_text(json.dumps({
            "fit_data": folder.name,
            "fit_rows": len(X),
            "columns_in_order": cols,
            "mean": dict(zip(cols, scaler.mean_.tolist())),
            "scale_std_ddof0": dict(zip(cols, scaler.scale_.tolist())),
            "sklearn_version": sklearn.__version__,
            "test_transformed": False,
        }, indent=2), encoding="utf-8")

        rows.append({
            "subset": folder.name,
            "cols": ", ".join(cols),
            "val_mean_absmax": float(Zv.mean().abs().max()),
            "val_std_range": f"{Zv.std(ddof=0).min():.2f}-{Zv.std(ddof=0).max():.2f}",
            "val_abs_gt3_pct": float((Zv.abs() > 3).to_numpy().mean() * 100),
            "val_abs_max": float(Zv.abs().to_numpy().max()),
        })

    lines = [
        "# Chuẩn hóa StandardScaler",
        "",
        "Sinh bởi `scripts/scale_features.py`. Mỗi scaler fit trên 4 cột đã chọn của đúng train subset (ddof=0), rồi áp **cùng scaler** lên train subset và toàn bộ validation. Không fit lại trên validation. Test chưa được transform.",
        "",
        "| Subset | Cột (thứ tự qubit) | Max \\|mean\\| validation | Std validation (min–max) | % ô validation \\|z\\|>3 | max \\|z\\| validation |",
        "| --- | --- | ---: | --- | ---: | ---: |",
    ]
    for r in rows:
        lines.append(f"| {r['subset']} | {r['cols']} | {r['val_mean_absmax']:.3f} | {r['val_std_range']} | {r['val_abs_gt3_pct']:.2f} | {r['val_abs_max']:.1f} |")
    lines += [
        "",
        "Train subset sau scaler có trung bình 0 và độ lệch chuẩn 1 từng cột (đã kiểm tra). Validation lệch khỏi 0/1 là bình thường vì dùng đại lượng của train subset, và subset đã làm giàu gian lận nên khác phân bố tự nhiên.",
        "",
        "Các giá trị |z|>3 ở validation chưa bị clip; clipping thuộc bước 8.",
        "",
    ]
    if "--report" in sys.argv:
        REPORT.write_text("\n".join(lines), encoding="utf-8")
    if "--report" in sys.argv:
        print(f"Wrote {REPORT}")


if __name__ == "__main__":
    main()
