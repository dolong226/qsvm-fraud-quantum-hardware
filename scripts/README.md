# scripts/

Lệnh chạy và số liệu mong đợi: `HUONG_DAN_CHAY.md`.

| Nhóm | Script |
|---|---|
| Chuẩn bị dữ liệu | `export_for_modeling.py`, `split_by_time.py`, `add_record_id.py`, `make_eval_samples.py` (chọn các dòng gửi lên chip), `evaluate_predictions.py` |
| Mã hóa và mạch | `encoding.py` (góc từ 30 đặc trưng), `quantum_kernel_team.py` (khung mạch chung của đội, theo template của trưởng nhóm: mạch đã khóa, brickwork ZZ, RYRZ+CX; xuất OpenQASM), `kernel_lab.py` (công thức dạng đóng, mô phỏng, kernel), `design_search.py` (mô phỏng statevector dùng chung) |
| Kiểm chứng mạch | `verify_qiskit.py` (công thức dạng đóng so với Qiskit), `draw_blocks.py`, `draw_full_circuit.py` (vẽ và kiểm tra các dạng của mạch) |
| Chạy trên chip | `qi_run.py` (Tuna-17, Quantum Inspire), `qi_health.py` (kiểm tra sức khỏe chip), `sqc_run.py` (Baihua, Quafu SQCLab), `sqc_analyze.py` (so chip với lý tưởng, cho cả hai nền tảng), `eval_hw_valid.py` (chấm AP bằng số đo chip), `pack_chip_data.py` (nén và giải nén số đo thô) |
| Đánh giá | `ensembles.py` (QSVM và cổ điển, nhiều seed), `classical_baseline.py` (mô hình cổ điển, fold theo thời gian, quy tắc chọn `select`), `compare_seeds.py`, `economic_eval.py`, `summary_table.py` (bảng so sánh tổng theo khóa v3), `eval_chip_trained.py` (học và chấm trên số đo chip) |
| Chuẩn so sánh lượng tử | `zz_baseline.py` (ZZ feature map, Havlíček 2019), `knights_baseline.py` (RYRZ+CX của gói Knights), `lead_brickwork.py` (brickwork ZZ của trưởng nhóm) |

Các script thăm dò đã ngừng dùng nằm trong `archive/scripts-explore/`.
