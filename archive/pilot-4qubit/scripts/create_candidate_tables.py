from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "data/mlg-ulb/splits"
OUTPUT = ROOT / "data/mlg-ulb/candidates"
REPORT = ROOT / "reports/chat-luong-du-lieu-ulb.md"
FEATURES = [f"V{i}" for i in range(1, 29)] + ["log1p_Amount"]


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    manifest = {
        "feature_columns": FEATURES,
        "amount_transform": "numpy.log1p(Amount), natural logarithm",
        "row_alignment": "row k of X, y and metadata refers to the same source row; zero rows dropped or reordered",
        "scaler_fitted": False,
        "feature_selection_performed": False,
        "class_rebalancing_performed": False,
        "splits": {},
    }
    for split in ["train", "validation", "test"]:
        source = INPUT / f"{split}.csv"
        df = pd.read_csv(source)
        amount = df["Amount"].to_numpy(dtype=float)
        if not np.isfinite(amount).all() or (amount < 0).any():
            raise ValueError(f"{split}: Amount must be finite and nonnegative")
        X = df[[f"V{i}" for i in range(1, 29)]].copy()
        X["log1p_Amount"] = np.log1p(amount)
        y = df[["Class"]].copy()
        metadata = df[["record_id", "Time"]].copy()
        if list(X.columns) != FEATURES or not np.isfinite(X.to_numpy()).all():
            raise ValueError(f"{split}: Invalid candidate features")
        if not y.Class.isin([0, 1]).all() or metadata.record_id.duplicated().any():
            raise ValueError(f"{split}: Invalid labels or IDs")
        if not (X.index.equals(y.index) and X.index.equals(metadata.index)):
            raise ValueError(f"{split}: Row alignment mismatch")
        saved = {}
        for kind, table in [("X", X), ("y", y), ("metadata", metadata)]:
            path = OUTPUT / f"{split}_{kind}.csv"
            table.to_csv(path, index=False)
            saved[kind] = {
                "path": path.relative_to(ROOT).as_posix(),
                "columns": list(table.columns),
                "sha256": sha256(path),
            }
        manifest["splits"][split] = {
            "source": source.relative_to(ROOT).as_posix(),
            "source_sha256": sha256(source),
            "rows": len(df), "fraud": int(y.Class.sum()),
            "log1p_Amount_min": float(X.log1p_Amount.min()),
            "log1p_Amount_max": float(X.log1p_Amount.max()),
            "files": saved,
        }
    (OUTPUT / "feature_columns.json").write_text(
        json.dumps(FEATURES, indent=2) + "\n", encoding="utf-8"
    )
    (OUTPUT / "candidate_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    lines = [
        "## Bảng candidate features, nhãn và metadata", "",
        "Đẩu ra lưu ở `data/mlg-ulb/candidates/`.", "",
        "- `X`: 29 cột theo thứ tự V1, V2, …, V28, log1p_Amount. Không chứa Class, Time hoặc record_id.",
        "- `y`: một cột Class, giữ nguyên nhãn 0/1.",
        "- `metadata`: hai cột record_id và Time, dùng truy vết và kiểm tra thời gian.",
        "- `log1p_Amount = ln(1 + Amount)`, tính bằng numpy.log1p. ", "",
        "| Tập | Số dòng | Số cột X | Gian lận | Các file tạo ra |",
        "| --- | ---: | ---: | ---: | --- |",
    ]
    for split, s in manifest["splits"].items():
        lines.append(f"| {split} | {s['rows']} | 29 | {s['fraud']} | {split}_X.csv, {split}_y.csv, {split}_metadata.csv |")
    lines += ["", "Thứ tự dòng trong từng tập được giữ nguyên. Dòng thứ k của X, y và metadata thuộc cùng một giao dịch; không sắp xếp hoặc lọc riêng một bảng. Khi đọc, dùng metadata.record_id để gắn điểm dự đoán về dòng gốc. Nếu shuffle hoặc lấy subset, áp dụng cùng chỉ số dòng lên cả ba bảng.", "", "Đã kiểm tra: Amount hữu hạn và không âm; X đủ 29 cột và không NaN/Inf; nhãn chỉ có 0/1; record_id không trùng trong mỗi tập; chỉ số dòng của ba bảng khớp nhau. Không bỏ hoặc thêm dòng.", "", "`feature_columns.json` chứa đủ danh sách 29 tên cột theo thứ tự cố định. `candidate_manifest.json` chứa số dòng, số gian lận, khoảng log1p_Amount, đường dẫn nguồn và SHA-256 của các file nguồn/đầu ra.", "", "Chưa fit scaler, chọn đặc trưng quan trọng, cân bằng lớp hoặc mã hóa góc. Biến đổi cố định log1p được áp dụng nhất quán lên cả ba tập; không sử dụng kết quả test để chọn cách biến đổi.", "", "Code tái tạo: `scripts/create_candidate_tables.py`.", ""]
    section = "\n".join(lines)
    text = REPORT.read_text(encoding="utf-8")
    marker = "## Bảng candidate features, nhãn và metadata"
    if marker in text:
        raise ValueError("Step 3 report already exists; update it explicitly instead of duplicating")
    REPORT.write_text(text.rstrip() + "\n\n" + section, encoding="utf-8")
    print(json.dumps({split: {"rows": s["rows"], "fraud": s["fraud"]} for split, s in manifest["splits"].items()}, indent=2))


if __name__ == "__main__":
    main()
