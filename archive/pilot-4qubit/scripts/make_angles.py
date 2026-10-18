from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SUBSETS = ROOT / "data/mlg-ulb/subsets"
CONFIG = ROOT / "configs/pilot.json"
REPORT = ROOT / "reports/goc-va-clipping-buoc-8.md"


def to_angle(z, c):
    return np.pi * (np.clip(z, -c, c) + c) / (2 * c)


def clip_stats(Z, y=None):
    clipped = Z.abs() > C
    out = {
        "cells_pct": float(clipped.to_numpy().mean() * 100),
        "rows_pct": float(clipped.any(axis=1).mean() * 100),
        "per_feature_pct": (clipped.mean() * 100).round(3).to_dict(),
    }
    if y is not None:
        for cls in (0, 1):
            m = (y == cls).to_numpy()
            out[f"rows_pct_class{cls}"] = float(clipped[m].any(axis=1).mean() * 100)
    return out


def main():
    global C
    lo, hi = json.loads(CONFIG.read_text(encoding="utf-8"))["features"]["standardized_clip"]
    assert lo == -hi
    C = hi

    lines = [
        "# Clipping và góc",
        "",
        f"Rule: `z_clip = clip(z, -{C:g}, {C:g})`, `theta = pi x (z_clip + {C:g}) / {2*C:g}` (radian, khoảng [0, pi]). Áp dụng cho train subset và validation; test chưa tạo. Ngưỡng lấy từ `configs/pilot.json` và không chỉnh theo kết quả.",
        "",
        "Clipping thay giá trị, không xóa dòng: số dòng không đổi.",
        "",
        "## Tỷ lệ bị clip",
        "",
        "| Subset | Train: % ô | Train: % dòng | Train: % dòng hợp lệ | Train: % dòng gian lận | Validation: % ô | Validation: % dòng |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    detail = []
    for folder in sorted(SUBSETS.glob("pilot_*_seed*")):
        Z = pd.read_csv(folder / "Z_train.csv")
        Zv = pd.read_csv(folder / "Z_validation.csv")
        y = pd.read_csv(folder / "y.csv")["Class"]
        cols = list(Z.columns)
        assert cols == json.loads((folder / "selected_columns.json").read_text(encoding="utf-8"))["selected_by_rank"]

        th, thv = Z.apply(lambda s: to_angle(s, C)), Zv.apply(lambda s: to_angle(s, C))
        for df in (th, thv):
            assert np.isfinite(df.to_numpy()).all() and df.min().min() >= 0 and df.max().max() <= np.pi + 1e-12
        assert len(th) == len(Z) and len(thv) == len(Zv)

        th.to_csv(folder / "theta_train.csv", index=False)
        thv.to_csv(folder / "theta_validation.csv", index=False)

        st, sv = clip_stats(Z, y), clip_stats(Zv)
        (folder / "angle_info.json").write_text(json.dumps({
            "fit_data": folder.name,
            "columns_in_order": cols,
            "formula": f"theta = pi * (clip(z, -{C:g}, {C:g}) + {C:g}) / {2*C:g}",
            "unit": "radian",
            "clip_c": C,
            "train_clipping": st,
            "validation_clipping": sv,
            "test_angles_created": False,
        }, indent=2), encoding="utf-8")

        lines.append(f"| {folder.name} | {st['cells_pct']:.2f} | {st['rows_pct']:.2f} | {st['rows_pct_class0']:.2f} | "
                     f"{st['rows_pct_class1']:.2f} | {sv['cells_pct']:.3f} | {sv['rows_pct']:.2f} |")
        detail.append((folder.name, cols, st, sv, thv))

    lines += ["", "## Chi tiết từng feature (% ô bị clip)", "",
              "| Subset | Feature | Train | Validation | Góc validation trung bình / độ lệch chuẩn (rad) |",
              "| --- | --- | ---: | ---: | --- |"]
    for name, cols, st, sv, thv in detail:
        for c in cols:
            lines.append(f"| {name} | {c} | {st['per_feature_pct'][c]:.2f} | {sv['per_feature_pct'][c]:.3f} | {thv[c].mean():.3f} / {thv[c].std(ddof=0):.3f} |")
    lines += [
        "",
        "## Cách đọc",
        "",
        "- Tỷ lệ clip tổng thể ở train subset nhỏ nhưng dồn vào lớp gian lận: nhiều dòng gian lận bị clip ở ít nhất một tọa độ. Hai giao dịch gian lận khác nhau ở vùng |z|>3 có thể nhận cùng góc; bước sau không khôi phục được chênh lệch này.",
        "- Validation gần như không bị clip, và góc của nó tập trung quanh giữa khoảng (độ lệch chuẩn góc nhỏ). Đó là hệ quả của subset 25% gian lận (xem bước 7), không phải lỗi.",
        "- Quy tắc không đổi theo kết quả validation/test. Nếu nhóm muốn thử khoảng góc khác (nén, tanh) thì là thí nghiệm riêng với phiên bản mới.",
        "",
    ]
    if "--report" in sys.argv:
        REPORT.write_text("\n".join(lines), encoding="utf-8")
    if "--report" in sys.argv:
        print(f"Wrote {REPORT}")


if __name__ == "__main__":
    main()
