# runs/: các lần chạy chip và file kết quả

Lệnh tạo ra từng file: `HUONG_DAN_CHAY.md`. Khi có lần chạy hoặc thí nghiệm mới, thêm một dòng vào bảng tương ứng.

## Khóa thiết kế

`locked_design.json` gồm:
- thiết kế đang khóa (`design`);
- mô hình và quy tắc chọn (`model`);
- lịch sử các bản khóa kèm lý do (`history`);
- kế hoạch đánh giá v3 (`evaluation_plan_v3`);
- kế hoạch đánh giá trên chip, ghi trước khi có dữ liệu (`chip_evaluation_plan`);
- SHA-256 của các script chính lúc khóa.

## Các lần chạy chip

Mỗi lần chạy có thư mục riêng:
- `config.json`: chuỗi qubit, mã hóa, giờ tạo theo UTC
- `samples.csv`: các dòng đã mã hóa
- `results.jsonl.gz`: số đo thô đã nén; giải nén bằng `scripts/pack_chip_data.py --unpack`

| Thư mục | Chip | Mạch | Nội dung, kết quả |
|---|---|---|---|
| `qi/tuna17-pilot` | Tuna-17 | 7 | Thí điểm đầu, 10 qubit: 7/7 mạch chạy được |
| `qi/tuna17-main` | Tuna-17 | 360 | Thiết kế cũ 10×3, dừng ở 360 mạch; thiết kế này đã bỏ |
| `qi/tuna17-15x2` | Tuna-17 | 210 | Họ 15×2, bản đầu: ⟨Z⟩ r = 0,997, ⟨ZZ⟩ 0,989, ⟨X⟩ 0,91 |
| `qi/tuna17-15x2-eq-pilot` | Tuna-17 | 185 | Mã hóa xích đạo, 60 mẫu: ⟨Z⟩ 0,991, ⟨ZZ⟩ 0,987; AUC kernel chip 0,960, lý tưởng 0,950 |
| `qi/tuna17-locked-valid500` | Tuna-17 | 300 | Khóa v1 (w⁴), 98 dòng valid: AP chip = lý tưởng, hiệu −0,000 [−0,002; 0,000] |
| `qi/tuna17-locked-train` | Tuna-17 | 140 | Khóa v1, dừng khi đổi sang v2; không dùng |
| `qi/tuna17-locked-train-w2` | Tuna-17 | 4.006 | Train phần 1 của khóa hiện tại: 1.317 giao dịch, đủ. `degraded_20261017/`: 1.045 mạch đo lúc chip hỏng, không dùng |
| `qi/tuna17-w2-recheck` | Tuna-17 | 28 | Đo lại 8 mẫu sau sự cố: ⟨Z⟩ 0,991, ⟨ZZ⟩ 0,991 |
| `qi/tuna17-locked-valid500-w2` | Tuna-17 | 1.521 | 500 dòng valid (57 gian lận) của khóa hiện tại, đủ |
| `qi/tuna17-locked-train-w2-p2` | Tuna-17 | chưa có | Train phần 2 (1.203 giao dịch), mạch 0–2.640 (`--range 0:2641`), tài khoản của thành viên; chỗ đặt bản cuối. Hướng dẫn cho thành viên trong `README.md` của thư mục |
| `qi/tuna17-locked-train-w2-p2-tam` | Tuna-17 | 2.005 | Bản tạm của `p2` (thành viên gửi 19/10 khi chip ngừng): 658 giao dịch đủ 3 mạch. Thư mục riêng để không lẫn với bản cuối |
| `qi/tuna17-locked-train-w2-p2r` | Tuna-17 | 375 | Train phần 2 đo từ cuối lên (`--range 2641:3660 --reverse`), tài khoản thứ nhất: 122 giao dịch; 4 lô chờ chip |
| `qi/tuna17-locked-test500-w2` | Tuna-17 | 45 | 500 giao dịch test (`samples/test500_v1.csv`: 75 gian lận + 425 hợp lệ có trọng số) cho test mức B: 14/500 giao dịch; chờ chip |
| `qi/tuna17_health_*.json` | Tuna-17 | 2 | Kiểm tra sức khỏe chip (`scripts/qi_health.py`) |
| `sqc/dongling30-pilot` | Dongling | 185 | Bị từ chối: cụm qubit đạt ngưỡng trung thực có ít hơn 30 qubit |
| `sqc/baihua30-pilot` | Baihua | 185 | 30 qubit, 60 mẫu train. Server giữ đúng 30 qubit, 29 CZ, không SWAP. ⟨Z⟩ 0,962, ⟨ZZ⟩ 0,951; AUC kernel chip 0,949, lý tưởng 0,950 |
| `quafu/p5-pilot` | ScQ-P5 | 0 | Kẹt hàng đợi, không có kết quả |

Số liệu hiệu chuẩn Baihua và Dongling lúc chạy nằm ở `../quafu/*_chip_info.json`. Mô hình nhiễu ước lượng từ chip: `noise_model_tuna17_15x2.json`.

## Kết quả mô phỏng

Bảng so sánh tổng mọi feature map lượng tử và mô hình cổ điển theo khóa v3: `summary_v3.md`. File này do `scripts/summary_table.py` sinh tự động khi brickwork và ZZ lưới mở rộng chạy xong; muốn sinh lại thì chạy `scripts/summary_table.py --out runs/summary_v3.md`.

Mọi kết quả chấm trên toàn bộ `valid.csv` (56.957 dòng, 57 gian lận), với 360 gian lận + 2.160 hợp lệ của train cho mỗi seed, trừ khi ghi khác.

| Thí nghiệm | File | Script |
|---|---|---|
| **Kết quả chính v3**, seed 0–9 | `v3_orig_s0-9.{csv,txt}` | `ensembles.py --select 1se` |
| v3, bỏ dòng trùng, seed 4–7 (các seed từng sụp) | `v3_dedup_s4-7.*` | `ensembles.py --dedup` |
| v2 (quy tắc chọn cũ), seed 0–9 | `robust_time_split_2160_w2.*` | `ensembles.py --select best` |
| v2, bỏ dòng trùng (phát hiện sụp, dẫn tới v3) | `robust_time_split_2160_w2_dedup.*` | `ensembles.py --select best --dedup` |
| Số qubit 5/10/15/30 (v2) | `scaling_qubits.*` | `ensembles.py` |
| Chia ngẫu nhiên (khóa v1) | `robust_random_split_2160.*` | `ensembles.py --split random_split` |
| ZZ chuẩn v3, 3 seed | `zz_baseline_v3_s0-2.*` | `zz_baseline.py` |
| ZZ không nhân 2 (bản trưởng nhóm) | `zz_lead_alpha1_s0-2.*` | `zz_baseline.py --alpha 1` |
| ZZ lưới độ rộng mở rộng (c = 0,05 … 1): fidelity 0,756, projected 0,729 | `zz_baseline_v3_wide_s0-2.*` | `zz_baseline.py --bandwidths ...` |
| RYRZ+CX (gói Knights) | `knights_ryrz_cx_v3_s0-9.*` | `knights_baseline.py` |
| Brickwork ZZ (trưởng nhóm) | `lead_brickwork_s0-2.*` | `lead_brickwork.py` |
| Kinh tế v3 / v2 | `economic_eval_valid_v3_s0-4.*`, `economic_eval_valid_w2.csv` | `economic_eval.py` |
| Kiểm tra code mô hình học trên số đo chip (697 dòng train): chip 0,738, lý tưởng 0,740 | `eval_chip_trained_codecheck.csv` | `eval_chip_trained.py` |
| Học và chấm trên chip, bản tạm 1.313 / 1.317 dòng train phần 1, 500 valid: chip 0,765, lý tưởng 0,764–0,765 | `eval_chip_trained_interim_1313.csv`, `eval_chip_trained_interim_1317*.csv` | `eval_chip_trained.py` |
| **Học và chấm trên chip, 2.097 dòng train** (phần 1 + `p2-tam` + `p2r`), 500 valid: chip 0,753, lý tưởng 0,723, logistic và SVM-RBF 0,777, RF 0,733; có bản bỏ hiệu chỉnh đọc (`_raw`) | `eval_chip_trained_interim_p2tam*.csv` | `eval_chip_trained.py --train-run ...` |
| Kết quả chính thức học và chấm trên chip (khi đủ train) | `eval_chip_trained.csv` | `eval_chip_trained.py` (bộ chạy nền tự chạy) |
| Trôi lỗi đọc theo từng cửa sổ hiệu chuẩn | `chip_drift.csv` | `chip_drift.py` |
| **Test mức A** (toàn bộ `test.csv`, seed 0–9, chấm một lần): AP, tiền, bootstrap ghép cặp | `test/level_a_s0-9.csv`, `test/level_a_money.csv`, `test/level_a_ci.csv` | `eval_test.py` |
| Thăm dò thiết kế ngày 17/10 (lịch sử) | `design_search.csv`, `kernel_lab*.json`, `compare_seeds*.csv`, `ensembles*.csv`, `learning_*`, `explore_offset.csv`, `sweep_one_layer.csv` | script trong `scripts/` và `archive/scripts-explore/` |

Các file không nằm trong git:
- `cache/`: đặc trưng valid tính sẵn, lớn, tự sinh lại khi chạy
- `**/jobs/`: lô đang chờ trên Quantum Inspire
- `**/results.jsonl`: bản chưa nén của số đo chip
