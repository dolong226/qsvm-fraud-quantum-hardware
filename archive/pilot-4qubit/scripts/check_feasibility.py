"""Inspect readiness and measure exact kernels; never report fraud accuracy.

The small NumPy simulator follows H, P(2*x), and linear CX-P-CX layers.
It has independent analytic checks but is not yet cross-validated with Qiskit.
Random inputs have no fraud labels and are used only for resource measurements.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import importlib.metadata
import importlib.util
import json
from pathlib import Path
import platform
import statistics
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
MODULES = {
    "numpy": "numpy",
    "scipy": "scipy",
    "pandas": "pandas",
    "sklearn": "scikit-learn",
    "qiskit": "qiskit",
    "qiskit_machine_learning": "qiskit-machine-learning",
    "xgboost": "xgboost",
}


def inspect_environment(config: dict) -> dict:
    packages = {}
    for module, distribution in MODULES.items():
        present = importlib.util.find_spec(module) is not None
        version = None
        if present:
            try:
                version = importlib.metadata.version(distribution)
            except importlib.metadata.PackageNotFoundError:
                version = "metadata unavailable"
        packages[module] = {"discoverable": present, "version": version}
    data_path = ROOT / config["data"]["path"]
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "packages": packages,
        "data_file": str(data_path),
        "data_file_present": data_path.is_file(),
        "data_file_size_bytes": data_path.stat().st_size if data_path.is_file() else None,
        "data_contents_validated": False,
        "note": "Package discovery is not a full import/compatibility check; data presence is not validation.",
    }


def estimate_budgets(config: dict) -> dict:
    rows = config["data"]["reference_rows_from_proposal"]
    fraud = config["data"]["reference_fraud_rows_from_proposal"]
    m = config["resources"]["evaluation_rows_for_budget_estimate_only"]
    shots = config["resources"]["shot_count_for_budget_estimate_only"]
    block_rows = config["resources"]["block_rows"]
    cases = []
    for n in config["sampling"]["train_sizes"]:
        for q in (4, 8):
            pairs = n * (n - 1) // 2
            cross = n * m
            cases.append({
                "train_rows": n,
                "qubits": q,
                "assumed_rows_in_one_evaluation_split": m,
                "train_float64_kernel_mib": 8 * n * n / 2**20,
                "one_full_cross_float64_kernel_mib": 8 * n * m / 2**20,
                "cached_train_and_one_evaluation_states_mib": 16 * (n + m) * 2**q / 2**20,
                "cross_block_temporary_upper_estimate_mib": 32 * block_rows * n / 2**20,
                "train_kernel_temporary_upper_estimate_mib": 32 * n * n / 2**20,
                "pairwise_hardware_train_offdiagonal_evaluations": pairs,
                "pairwise_hardware_one_evaluation_split_evaluations": cross,
                "pairwise_hardware_train_plus_validation_plus_test_evaluations": pairs + 2 * cross,
                "hypothetical_shots_at_assumed_count": (pairs + 2 * cross) * shots,
                "shots_assumed": shots,
            })
    return {
        "scope": "Arithmetic estimates, not allocations, timings, or QPU jobs.",
        "notes": [
            "Counts refer to compute-uncompute pair estimation, not cached-statevector preparations.",
            "Hardware count assumes no duplicates, one estimate per unique offdiagonal pair, known diagonal, and symmetry reuse.",
            "Repeated maps, seeds, sizes, calibration, mitigation, and retries would add work.",
            "Actual SVM inference can require only support-vector columns; counts here use every train column.",
            "Memory estimates exclude Python/SDK overhead, model fitting, BLAS workspace, and allocator retention.",
            "The 57000-row evaluation split is a planning approximation, not a measured split.",
        ],
        "reference_prevalence": fraud / rows,
        "expected_fraud_in_1000_random_rows": 1000 * fraud / rows,
        "hypothetical_entire_dataset_kernel": {
            "rows_from_proposal": rows,
            "float64_gib": 8 * rows * rows / 2**30,
            "pairwise_offdiagonal_evaluations": rows * (rows - 1) // 2,
        },
        "cases": cases,
    }


def feature_states(x, kind: str, reps: int):
    import numpy as np

    n, q = x.shape
    basis = np.arange(2**q)
    bits = ((basis[:, None] >> np.arange(q)) & 1).astype(bool)
    state = np.zeros((n, 2**q), dtype=np.complex128)
    state[:, 0] = 1
    for _ in range(reps):
        for wire in range(q):
            stride = 2**wire
            view = state.reshape(n, -1, 2, stride)
            zero = view[:, :, 0, :].copy()
            one = view[:, :, 1, :].copy()
            view[:, :, 0, :] = (zero + one) / np.sqrt(2)
            view[:, :, 1, :] = (zero - one) / np.sqrt(2)
        state *= np.exp(2j * (x @ bits.T))
        if kind == "ZZ":
            # CX(i,j) P_j(theta) CX(i,j) adds theta on odd parity.
            for wire in range(q - 1):
                parity = bits[:, wire] ^ bits[:, wire + 1]
                angle = 2 * (np.pi - x[:, wire]) * (np.pi - x[:, wire + 1])
                state[:, parity] *= np.exp(1j * angle[:, None])
    return state


def exact_kernel(left, right):
    import numpy as np
    overlap = left.conj() @ right.T
    return np.square(np.abs(overlap))


def mathematical_checks() -> dict:
    import numpy as np

    rng = np.random.default_rng(2026)
    x = rng.uniform(0, np.pi, (32, 4))
    errors = {}
    for kind, reps in (("Z", 1), ("ZZ", 1), ("ZZ", 2)):
        states = feature_states(x, kind, reps)
        k = exact_kernel(states, states)
        norm_error = float(np.max(np.abs(np.sum(np.abs(states)**2, axis=1) - 1)))
        diagonal_error = float(np.max(np.abs(np.diag(k) - 1)))
        symmetry_error = float(np.max(np.abs(k - k.T)))
        min_eigenvalue = float(np.linalg.eigvalsh(k).min())
        if max(norm_error, diagonal_error, symmetry_error) > 1e-10:
            raise RuntimeError(f"Normalization/diagonal/symmetry check failed for {kind} r={reps}")
        if k.min() < -1e-10 or k.max() > 1 + 1e-10 or min_eigenvalue < -1e-9:
            raise RuntimeError(f"Kernel range/PSD check failed for {kind} r={reps}")
        errors[f"{kind}_r{reps}"] = {
            "state_norm_max_error": norm_error,
            "diagonal_max_error": diagonal_error,
            "symmetry_max_error": symmetry_error,
            "min_eigenvalue_on_32_rows": min_eigenvalue,
        }
        if kind == "Z":
            analytic = np.prod(np.cos(x[:, None, :] - x[None, :, :])**2, axis=2)
            error = float(np.max(np.abs(k - analytic)))
            if error > 1e-10:
                raise RuntimeError("Z factorized kernel check failed")
            errors["Z_closed_form_max_error"] = error
    # Independent explicit two-qubit vector for one ZZ layer (basis 00,01,10,11).
    x2 = x[:, :2]
    a, b = x2.T
    pair_angle = 2 * (np.pi - a) * (np.pi - b)
    analytic_state = 0.5 * np.column_stack([
        np.ones(len(x2)), np.exp(1j * (2*a + pair_angle)),
        np.exp(1j * (2*b + pair_angle)), np.exp(2j * (a+b)),
    ])
    zz_error = float(np.max(np.abs(feature_states(x2, "ZZ", 1) - analytic_state)))
    if zz_error > 1e-10:
        raise RuntimeError("Two-qubit ZZ analytic-state check failed")
    errors["ZZ_two_qubit_explicit_state_max_error"] = zz_error
    return {"passed": True, "errors": errors, "qiskit_cross_validation": "not performed"}


def timed(function, repetitions: int = 3):
    times = []
    for _ in range(repetitions):
        start = time.perf_counter()
        function()
        times.append(time.perf_counter() - start)
    return statistics.median(times)


def probe_resources() -> dict:
    import numpy as np

    checks = mathematical_checks()
    rng = np.random.default_rng(42)
    # Warm up the numeric backend. Timings are separate from correctness checks.
    warm = feature_states(rng.uniform(0, np.pi, (16, 4)), "ZZ", 1)
    exact_kernel(warm, warm)
    cases = []
    for n in (512, 1024):
        for q, kind, reps in ((4, "Z", 1), (4, "ZZ", 1), (4, "ZZ", 2), (8, "ZZ", 1)):
            x = rng.uniform(0, np.pi, (n, q))
            y = rng.uniform(0, np.pi, (2048, q))
            state_seconds = timed(lambda: feature_states(x, kind, reps))
            left = feature_states(x, kind, reps)
            evaluation = feature_states(y, kind, reps)
            eval_state_seconds = timed(lambda: feature_states(y, kind, reps))
            train_seconds = timed(lambda: exact_kernel(left, left))

            def blocked_cross():
                for start in range(0, len(evaluation), 256):
                    block = exact_kernel(evaluation[start:start+256], left)
                    if not np.isfinite(block).all():
                        raise RuntimeError("Non-finite cross kernel")

            cross_seconds = timed(blocked_cross)
            cases.append({
                "train_rows": n, "evaluation_rows": len(y), "qubits": q,
                "map": kind, "reps": reps,
                "train_state_preparation_seconds_median": state_seconds,
                "evaluation_state_preparation_seconds_median": eval_state_seconds,
                "train_kernel_seconds_median": train_seconds,
                "blocked_evaluation_kernel_seconds_median": cross_seconds,
                "timing_repetitions": 3,
            })
    return {
        "input": "Unlabeled uniform random angles in [0, pi]; not transaction data.",
        "backend": "Handwritten NumPy complex128 exact-state simulator and cached inner products.",
        "scope": "Local resource sanity check only; no SVM, feature selection, fraud metrics, shots, noise, or QPU.",
        "peak_process_memory_measured": False,
        "numpy_version": np.__version__,
        "mathematical_checks": checks,
        "cases": cases,
    }


def render_report(result: dict) -> str:
    env = result["environment"]
    budget = result["budget_estimates"]
    lines = [
        "# Kiểm tra khả thi ban đầu", "", f"Thời điểm: {result['generated_at_saigon']}.", "",
        "**Chưa có kết quả phát hiện gian lận.** Số đo dưới đây chỉ kiểm tra tài nguyên tính kernel; không có dữ liệu giao dịch hay mô hình phân loại.", "",
        "## Môi trường", "", f"Python: {env['python']}; {env['platform']}.", "",
        "| Thư viện | Có thể tìm thấy | Phiên bản |", "| --- | --- | --- |",
    ]
    for name, info in env["packages"].items():
        lines.append(f"| {name} | {'Có' if info['discoverable'] else 'Chưa'} | {info['version'] or '—'} |")
    lines += ["", "Kiểm tra trên chỉ xác định thư viện, chưa kiểm chứng tương thích đầy đủ.", "",
              f"File dữ liệu dự kiến: `{env['data_file']}`. Có file: **{'có' if env['data_file_present'] else 'chưa'}**; chưa kiểm tra nội dung.", "",
              "## Ngân sách theo phép tính", "",
              f"Theo số liệu đề xuất, lấy ngẫu nhiên 1.000 dòng chỉ kỳ vọng {budget['expected_fraud_in_1000_random_rows']:.2f} gian lận.", "",
              f"Nếu lập ma trận float64 trên toàn bộ {budget['hypothetical_entire_dataset_kernel']['rows_from_proposal']:,} dòng, riêng ma trận cần khoảng **{budget['hypothetical_entire_dataset_kernel']['float64_gib']:.1f} GiB**. Đây không phải quy mô train được đề xuất.", "",
              "Ước lượng cho một split đánh giá 57.000 dòng (chưa đo split thực tế):", "",
              "| Train | Qubit | Ma trận train MiB | Cache trạng thái train + split MiB | Ma trận cross đầy đủ MiB | Số cặp train + val + test nếu ước lượng từng cặp |",
              "| ---: | ---: | ---: | ---: | ---: | ---: |"]
    for case in budget["cases"]:
        lines.append(f"| {case['train_rows']:,} | {case['qubits']} | {case['train_float64_kernel_mib']:.1f} | {case['cached_train_and_one_evaluation_states_mib']:.1f} | {case['one_full_cross_float64_kernel_mib']:.1f} | {case['pairwise_hardware_train_plus_validation_plus_test_evaluations']:,} |")
    lines += ["", "Tính cross kernel từng khối giảm bộ nhớ cần giữ. Cache trạng thái chỉ áp dụng cho mô phỏng statevector; QPU không cho đọc toàn bộ statevector bằng một lần chuẩn bị. Số cặp không phải số lần chuẩn bị trạng thái ở cách mô phỏng có cache.", "",
              "Các con số chưa gồm bộ nhớ/thời gian fit SVM, SDK, BLAS workspace, các cấu hình/seed bổ sung hoặc QPU calibration. Suy luận tối ưu có thể dùng ít cột hơn khi biết số support vectors."]
    probe = result.get("probe")
    if probe:
        lines += ["", "## Phép đo trên máy hiện tại", "",
                  "Dữ liệu đo là các góc số ngẫu nhiên không có nhãn, không phải giao dịch. NumPy mô phỏng trạng thái chính xác, lấy trung vị ba lần; chưa đối chiếu triển khai này với Qiskit. Chưa đo đỉnh bộ nhớ tiến trình.", "",
                  "| Train | Map | Qubit | Lặp | Chuẩn bị train (s) | Kernel train (s) | Chuẩn bị 2.048 mẫu đánh giá (s) | Cross theo khối (s) |",
                  "| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for c in probe["cases"]:
            lines.append(f"| {c['train_rows']} | {c['map']} | {c['qubits']} | {c['reps']} | {c['train_state_preparation_seconds_median']:.4f} | {c['train_kernel_seconds_median']:.4f} | {c['evaluation_state_preparation_seconds_median']:.4f} | {c['blocked_evaluation_kernel_seconds_median']:.4f} |")
        e = probe["mathematical_checks"]["errors"]
        lines += ["", "Kiểm tra toán học đã qua: chuẩn trạng thái, đường chéo, đối xứng, miền giá trị và PSD trên khối 32 mẫu; đối chiếu thêm công thức Z và trạng thái ZZ hai qubit một lần lặp.", "",
                  f"Sai lệch tối đa giữa Z một lần lặp và công thức kernel cổ điển: **{e['Z_closed_form_max_error']:.2e}**.", "",
                  "Kết quả này ủng hộ việc bắt đầu pilot statevector nhỏ. Không chứng minh hiệu quả phân loại, ngân sách 30 phút trên toàn split, độ trễ QPU hay ưu thế lượng tử; các phần đó cần dữ liệu và chương trình huấn luyện thật."]
    else:
        lines += ["", "Chưa chạy phép đo kernel; dùng `--probe` khi NumPy có sẵn."]
    lines += ["", "## Việc cần trước thử nghiệm gian lận", "",
              "Có file dữ liệu và điều kiện sử dụng; tạo môi trường riêng với thư viện mô hình tương thích; kiểm tra SDK quantum; khóa split và protocol; chạy đối chứng cổ điển trước. Bộ định hướng chưa có chương trình huấn luyện.", "",
              "Chi tiết máy đọc được: `kha-thi-ban-dau.json`. Cấu hình kế hoạch: `configs/pilot.json`.", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe", action="store_true", help="Measure small exact kernels on random unlabeled inputs")
    args = parser.parse_args()
    config = json.loads((ROOT / "configs" / "pilot.json").read_text(encoding="utf-8"))
    result = {
        "generated_at_saigon": datetime.now(timezone(timedelta(hours=7))).isoformat(timespec="seconds"),
        "protocol_version": config["protocol_version"],
        "environment": inspect_environment(config),
        "budget_estimates": estimate_budgets(config),
        "fraud_classification_results": None,
    }
    if args.probe:
        if not result["environment"]["packages"]["numpy"]["discoverable"]:
            raise SystemExit("NumPy is required for --probe; no packages were installed.")
        result["probe"] = probe_resources()
    output = ROOT / "reports"
    output.mkdir(exist_ok=True)
    (output / "kha-thi-ban-dau.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (output / "kha-thi-ban-dau.md").write_text(render_report(result), encoding="utf-8")
    print(json.dumps({"report": str(output / "kha-thi-ban-dau.md"),
                      "data_present": result["environment"]["data_file_present"],
                      "probe_cases": len(result.get("probe", {}).get("cases", [])),
                      "mathematical_checks_passed": result.get("probe", {}).get("mathematical_checks", {}).get("passed"),
                      "fraud_results": None}, ensure_ascii=False))


if __name__ == "__main__":
    main()
