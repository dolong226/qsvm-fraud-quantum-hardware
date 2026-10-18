from pathlib import Path
import json
import sys

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.feature_selection import SelectKBest, f_classif


ROOT = Path(__file__).resolve().parents[1]
SUBSETS = ROOT / "data/mlg-ulb/subsets"
CONFIG = ROOT / "configs/pilot.json"
REPORT = ROOT / "reports/chon-dac-trung-buoc-6.md"


def fit_one(folder, k):
    X = pd.read_csv(folder / "X.csv")
    y = pd.read_csv(folder / "y.csv")["Class"]
    cols = list(X.columns)

    constant = [c for c in cols if X[c].nunique() <= 1]
    usable = [c for c in cols if c not in constant]
    if len(usable) < k:
        return None

    selector = SelectKBest(f_classif, k=k).fit(X[usable], y)
    f = pd.Series(selector.scores_, index=usable)
    p = pd.Series(selector.pvalues_, index=usable)
    assert np.isfinite(f).all(), "non-finite F score"

    # Rank: F descending, ties by position in the candidate list (stable sort).
    order = sorted(usable, key=lambda c: (-f[c], cols.index(c)))
    chosen = order[:k]
    assert set(chosen) == set(np.array(usable)[selector.get_support()])

    table = pd.DataFrame({
        "feature": order,
        "F": [f[c] for c in order],
        "p_value": [p[c] for c in order],
        "rank": range(1, len(order) + 1),
        "selected": [c in chosen for c in order],
    })
    table.to_csv(folder / "anova_f.csv", index=False)
    info = {
        "fit_data": folder.name,
        "fit_rows": len(X),
        "sklearn_version": sklearn.__version__,
        "candidate_columns": cols,
        "constant_columns_removed": constant,
        "k": k,
        "selected_by_rank": chosen,
        "selected_original_order": [c for c in cols if c in chosen],
        "qubit_order_rule": "F descending, ties by candidate list position",
    }
    (folder / "selected_columns.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    joblib.dump({"selector": selector, "columns": usable}, folder / "anova_selector.joblib")
    return info, table


def main():
    k = json.loads(CONFIG.read_text(encoding="utf-8"))["features"]["selected_count"]
    results = {}
    for folder in sorted(SUBSETS.glob("pilot_*_seed*")):
        out = fit_one(folder, k)
        if out is None:
            print(folder.name, "skipped: too few usable columns")
            continue
        results[folder.name] = out

    lines = [
        "# Chọn 4 features bằng ANOVA F",
        "",
        "Sinh bởi `scripts/select_features_anova.py`. Mỗi selector được fit chỉ trên X và nhãn của đúng train subset tương ứng; validation/test không được đọc.",
        f"Cấu hình: `features.selector = ANOVA_F_fit_on_each_sampled_train`, k = {k}. scikit-learn {sklearn.__version__}.",
        "",
        "Thứ tự gán qubit theo F giảm dần, hòa điểm theo vị trí trong danh sách 29 ứng viên.",
        "",
        "## Biến được chọn (theo thứ tự F giảm dần)",
        "",
        "| Subset | Biến chọn | F của biến thứ k | F của biến thứ k+1 |",
        "| --- | --- | ---: | ---: |",
    ]
    for name, (info, t) in results.items():
        lines.append(f"| {name} | {', '.join(info['selected_by_rank'])} | {t['F'].iloc[k-1]:.1f} | {t['F'].iloc[k]:.1f} |")

    seeds = sorted({n.split("seed")[1] for n in results}, key=int)
    sizes = sorted({int(n.split("_")[1]) for n in results})
    lines += ["", "## Độ ổn định giữa các subset", ""]
    counts = pd.Series([c for _, (i, _) in results.items() for c in i["selected_by_rank"]]).value_counts()
    lines.append(f"Số lần mỗi biến được chọn trên {len(results)} subset: " + ", ".join(f"{c} ({n})" for c, n in counts.items()) + ".")
    lines.append("")
    lines.append("| Seed | Giao 512 ∩ 1.024 | Ghi chú |")
    lines.append("| --- | ---: | --- |")
    for s in seeds:
        a, b = f"pilot_{sizes[0]}_seed{s}", f"pilot_{sizes[-1]}_seed{s}"
        if a in results and b in results:
            ov = set(results[a][0]["selected_by_rank"]) & set(results[b][0]["selected_by_rank"])
            lines.append(f"| {s} | {len(ov)}/{k} | {', '.join(sorted(ov))} |")
    lines += [
        "",
        "Không lấy giao hay hợp các seed để dựng cấu hình mới. Mỗi subset dùng danh sách riêng của nó.",
        "",
        "## Giới hạn",
        "",
        "- ANOVA chỉ đo khác biệt trung bình giữa hai lớp; nó không bắt được quan hệ chỉ xuất hiện qua tương tác giữa các biến.",
        "- Subset đã làm giàu gian lận lên 25%, nên F tính trên phân bố này, không phải phân bố tự nhiên.",
        "- Chưa chuẩn hóa, chưa tạo bảng 4 cột cho validation/test (thuộc bước 7).",
        "",
    ]
    if "--report" in sys.argv:
        REPORT.write_text("\n".join(lines), encoding="utf-8")
    if "--report" in sys.argv:
        print(f"Wrote {REPORT}")


if __name__ == "__main__":
    main()
