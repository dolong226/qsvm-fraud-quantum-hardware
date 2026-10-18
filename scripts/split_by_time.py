"""Split ULB chronologically, keeping equal Time values together."""

from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/mlg-ulb/creditcard_with_id.csv"
OUTPUT = ROOT / "data/mlg-ulb/splits"


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    df = pd.read_csv(SOURCE)
    expected = ["record_id", "Time", *[f"V{i}" for i in range(1, 29)], "Amount", "Class"]
    if list(df.columns) != expected:
        raise ValueError("Unexpected input columns")
    if not np.isfinite(df.to_numpy(dtype=float)).all():
        raise ValueError("Input contains missing or infinite values")
    if df.record_id.duplicated().any() or not np.array_equal(
        df.record_id.to_numpy(), np.arange(1, len(df) + 1)
    ):
        raise ValueError("record_id must follow the original input row order")
    if not df.Class.isin([0, 1]).all() or (df.Time < 0).any() or (df.Amount < 0).any():
        raise ValueError("Invalid Class, Time or Amount")

    df = df.sort_values(["Time", "record_id"]).reset_index(drop=True)
    n = len(df)
    times = df.Time.to_numpy()
    targets = [n * 60 // 100, n * 80 // 100]
    # At each target, include the entire group containing the last preceding row
    # in the earlier split. This rule depends only on Time and row count.
    cuts = [int(np.searchsorted(times, times[t - 1], side="right")) for t in targets]
    a, b = cuts
    if not 0 < a < b < n:
        raise ValueError("Time groups cannot produce three nonempty splits")
    parts = {"train": df.iloc[:a], "validation": df.iloc[a:b], "test": df.iloc[b:]}
    ids = [set(part.record_id) for part in parts.values()]
    if any(ids[i] & ids[j] for i in range(3) for j in range(i + 1, 3)):
        raise ValueError("Overlapping record IDs")
    if set.union(*ids) != set(df.record_id):
        raise ValueError("Split IDs do not cover the source")
    if not parts["train"].Time.max() < parts["validation"].Time.min():
        raise ValueError("Train and validation Time overlap")
    if not parts["validation"].Time.max() < parts["test"].Time.min():
        raise ValueError("Validation and test Time overlap")

    features = [f"V{i}" for i in range(1, 29)] + ["Amount"]
    keys = {
        name: pd.MultiIndex.from_frame(part[features].drop_duplicates())
        for name, part in parts.items()
    }
    overlap = {
        f"{left}__{right}": len(keys[left].intersection(keys[right]))
        for left, right in [("train", "validation"), ("train", "test"), ("validation", "test")]
    }
    OUTPUT.mkdir(parents=True, exist_ok=True)
    summary = {
        "source": SOURCE.relative_to(ROOT).as_posix(),
        "source_sha256": sha256(SOURCE),
        "strategy": "sort by Time, then record_id; chronological 60/20/20 by row count",
        "boundary_rule": "floor(0.6*N) and floor(0.8*N); extend each prefix to include all rows sharing Time with its last row",
        "nominal_prefix_rows": targets,
        "actual_prefix_rows": cuts,
        "label_used_to_choose_boundaries": False,
        "class_rebalancing": False,
        "checks": {"ids_disjoint": True, "ids_cover_source": True, "strict_time_order": True},
        "shared_unique_V1_to_V28_Amount_vectors": overlap,
        "splits": {},
    }
    for name, part in parts.items():
        path = OUTPUT / f"{name}.csv"
        id_path = OUTPUT / f"{name}_ids.csv"
        part.to_csv(path, index=False)
        part[["record_id"]].to_csv(id_path, index=False)
        fraud = int(part.Class.sum())
        summary["splits"][name] = {
            "rows": len(part), "fraction": len(part) / n,
            "legitimate": len(part) - fraud, "fraud": fraud,
            "fraud_fraction": fraud / len(part),
            "time_min": float(part.Time.min()), "time_max": float(part.Time.max()),
            "data_sha256": sha256(path), "ids_sha256": sha256(id_path),
        }
    (OUTPUT / "split_manifest.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    lines = [
        "# Chia dữ liệu ULB theo thời gian", "",
        "Sắp tăng theo Time, dùng record_id để xác định thứ tự khi Time bằng nhau.",
        "Tỷ lệ mục tiêu 60/20/20 tính theo số dòng. Ranh giới lấy floor(0,6N) và floor(0,8N), rồi mở rộng phần trước để giữ toàn bộ nhóm Time của dòng cuối cùng. Không dùng Class để chọn ranh giới.", "",
        "| Tập | Số dòng | % dữ liệu | Hợp lệ | Gian lận | % gian lận | Time nhỏ nhất | Time lớn nhất |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, s in summary["splits"].items():
        lines.append(f"| {name} | {s['rows']} | {s['fraction']*100:.4f}% | {s['legitimate']} | {s['fraud']} | {s['fraud_fraction']*100:.4f}% | {s['time_min']:g} | {s['time_max']:g} |")
    lines += ["", "Đã kiểm tra: các tập ID rời nhau, hợp lại đủ tất cả dòng nguồn; Time của phần trước nhỏ hơn Time của phần sau. Giữ nguyên tỷ lệ lớp tự nhiên, chưa fit scaler hoặc chọn đặc trưng.", "", "## Vector đặc trưng lặp giữa các phần", "", "So sánh giá trị V1–V28 và Amount giống hệt nhau, bỏ Time, Class và record_id. Số đếm dưới đây là số vector duy nhất dùng chung, không phải số dòng hay số khách hàng.", ""]
    for pair, count in overlap.items():
        lines.append(f"- {pair.replace('__', ' / ')}: {count} vector chung.")
    lines += ["", "Giữ nguyên các dòng này theo quy tắc đã chọn. ID rời nhau không bảo đảm vector đặc trưng rời nhau; cần công bố giới hạn này khi đánh giá mô hình. Không tự suy ra các dòng giống nhau là cùng một người.", "", "Các file *_ids.csv lưu mã dòng theo thứ tự từng phần. split_manifest.json lưu ranh giới, thống kê và SHA-256. Chỉ kiểm kê nhãn test, không dùng test để chọn cấu hình hoặc dịch ranh giới.", "", "ULB thiếu thời điểm xác nhận nhãn; cách chia này chưa mô phỏng trễ nhãn trong vận hành. Nguồn phương pháp: https://fraud-detection-handbook.github.io/fraud-detection-handbook/Chapter_5_ModelValidationAndSelection/ValidationStrategies.html", ""]
    (OUTPUT / "README.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"splits": summary["splits"], "overlap": overlap}, indent=2))


if __name__ == "__main__":
    main()
