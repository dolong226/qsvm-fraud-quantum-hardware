# QSVM phát hiện gian lận thẻ trên phần cứng lượng tử thật

AI-Quantum Challenge 2026, hạng mục Ứng dụng lượng tử. Dữ liệu: bộ giao dịch thẻ ULB, gồm 30 đặc trưng `Time`, `V1`–`V28`, `Amount`, chia theo thời gian. Dự án **không tuyên bố ưu thế lượng tử**.

README này là sổ tay của dự án: hiện trạng, quyết định, mọi lần chạy chip, mọi kết quả kèm đường dẫn file, và việc còn dở. Lệnh chạy chi tiết nằm trong `HUONG_DAN_CHAY.md`. Lý thuyết và câu chuyện nằm trong `reports/quy-trinh-4-phase.pdf`.

Cập nhật lần cuối: 18/10/2026, khoảng 18:15 (giờ Việt Nam). Mọi giờ trong file này là giờ Việt Nam (UTC+7). Riêng các tệp `config.json` lưu giờ theo UTC.

---

## 1. Hiện trạng trong một trang

**Mạch đã khóa** (`runs/locked_design.json`, khóa v3, tên `15x2 CZ s2 auc equator +corr w2` trong `SPECS` của `scripts/kernel_lab.py`):
- 15 qubit. Qubit k nhận 2 đặc trưng: RY(a) mang đặc trưng mạnh, RZ(b) mang đặc trưng yếu hơn.
- Sau đó là CZ trên các cạnh chẵn rồi các cạnh lẻ của chuỗi: 14 CZ, độ sâu 5.
- Mỗi mẫu được đo 3 lần (cơ sở X, Y, Z), cho 87 kỳ vọng: ⟨X⟩, ⟨Y⟩, ⟨Z⟩ và tương quan láng giềng.
- Kernel Gauss trên 87 số đó (kernel projected), ghép 25 SVM.
- Siêu tham số chọn trên các fold theo thời gian của train, bằng quy tắc một sai số chuẩn.

**Câu chuyện** (theo hướng của trưởng nhóm):
- Xuất phát từ ZZ feature map (Havlíček 2019).
- Đưa ZZ lên chip thật gặp ba rào cản:
  - một khối ZZ đo theo Z không mang thông tin;
  - mạch sâu (56 CX);
  - kernel fidelity cần một mạch cho mỗi cặp mẫu.
- Mạch đã khóa giữ khung ZZ nhưng cố định góc tương tác, nên mỗi tương tác đúng bằng một CZ (Mệnh đề 1). Nhờ vậy có công thức dạng đóng (Định lý 1), mạch nông, chạy được trên chip.

**Kết quả chính.** Trên toàn bộ `valid.csv`, mô phỏng chính xác, cùng dòng train và cùng quy trình chọn cho mọi mô hình:

| Mô hình | AP | Ghi chú |
|---|---|---|
| QSVM, mạch đã khóa (ghép 25) | **0,748 ± 0,002** | 10 seed, không seed nào sụp |
| QSVM bỏ CZ (ghép 25) | 0,752 ± 0,006 | vướng víu không làm tăng chất lượng |
| RYRZ+CX 6 qubit (gói Knights), kernel fidelity / projected | 0,740 / 0,726 | 10 seed; kernel fidelity không chạy được trên chip ở quy mô này |
| ZZ feature map chuẩn 15 qubit, nhân 2, kernel projected / fidelity | 0,681 / 0,644 | 3 seed |
| ZZ không nhân 2 (bản trưởng nhóm thử trên Quafu), fidelity / projected | 0,586 / 0,537 | 3 seed |
| Brickwork ZZ của trưởng nhóm (16 qubit) | đang chạy | `runs/lead_brickwork_s0-2.*` |
| Rừng ngẫu nhiên / hồi quy logistic / SVM-RBF | 0,765 / 0,762 / 0,715 | 10 seed |

**Phần cứng:**
- **Tuna-17, 15 qubit:** số đo khớp công thức, ⟨Z⟩ và ⟨ZZ⟩ đạt r ≈ 0,99. AP từ số đo chip bằng AP lý tưởng trên 98 dòng valid (bản khóa v1).
- **Baihua, 30 qubit** (mỗi đặc trưng một qubit): kernel trên số đo chip tách lớp ngang kernel lý tưởng (AUC 0,949 so với 0,950).

**Kinh tế (v3):**
- Ở 50 cảnh báo đầu, QSVM và SVM-RBF chặn nhiều hơn RF khoảng 4% số tiền gian lận, tức khoảng một giao dịch lớn.
- Ở 100 cảnh báo, mọi mô hình chặn khoảng 63,4%.
- Chi phí phần cứng 2–19 USD mỗi giao dịch, chưa hòa vốn.

**Tập test chưa được chấm.** Theo gói Knights, tập test ULB từng được xem ở Stage 6, nên không gọi nó là "chưa từng dùng".

---

## 2. Việc đang chạy và việc tiếp theo

| Việc | Trạng thái | Kết quả sẽ nằm ở |
|---|---|---|
| Đo train trên Tuna-17 (2.520 mẫu, 7.663 mạch) | Đang chạy, khoảng 400–500 mạch/giờ, dự kiến xong sáng 19/10 | `runs/qi/tuna17-locked-train-w2/` |
| Đo 500 dòng valid trên Tuna-17 (1.500 mạch) | Tự khởi động khi train xong, khoảng 3–4 giờ | `runs/qi/tuna17-locked-valid500-w2/` |
| ZZ lưới độ rộng mở rộng (c = 0,05 … 1) | Đang chạy | `runs/zz_baseline_v3_wide_s0-2.*` |
| Brickwork ZZ của trưởng nhóm | Đang chạy | `runs/lead_brickwork_s0-2.*` |

**Tiếp theo, theo thứ tự:**
1. Đo xong train và valid, rồi chạy `scripts/eval_chip_trained.py --valid-run runs/qi/tuna17-locked-valid500-w2`. Đây là kết quả chính thức của mô hình học và chấm hoàn toàn trên số đo chip. Tiêu chí đã ghi trước trong `runs/locked_design.json`, mục `chip_evaluation_plan`.
2. Lập bảng so sánh tổng (mọi feature map lượng tử và mô hình cổ điển) khi có đủ ZZ lưới mở rộng và brickwork. Cập nhật `reports/` và README.
3. Nén số đo chip (`scripts/pack_chip_data.py`), commit và đẩy lên GitHub.
4. Tùy chọn:
   - seed 10–19 với v3;
   - thêm gradient boosting vào nhóm cổ điển;
   - chạy brickwork của trưởng nhóm trên Tuna-17 (chip có đường đi 17 qubit) nếu mô phỏng cho kết quả tốt.
5. **Chấm test một lần** khi cả đội đồng ý. Phải đo phần test trên chip trước: 1.575 mẫu, khoảng 4.725 mạch.

---

## 3. Nhật ký quyết định

| Thời điểm | Quyết định | Lý do |
|---|---|---|
| 17/10 sáng | Dùng đủ 30 đặc trưng, chạy trên chip thật | Mục tiêu của đội. Pilot 4 qubit cũ chuyển vào `archive/pilot-4qubit/` |
| 17/10 | Tuna-17 (Quantum Inspire) làm máy chính | Truy cập được từ Việt Nam, miễn phí. Baihua qua pyquafu bị từ chối quyền; ScQ-P5 kẹt hàng đợi |
| 17/10 chiều–tối | Kernel projected, mạch một lớp CZ; mã hóa robust z + arctan, RY quanh xích đạo; đặc trưng mạnh vào RY | Kernel fidelity cần N² mạch. Thí điểm cho thấy chip tái tạo ⟨Z⟩ tốt, nên thiết kế mới là nút thắt, không phải nhiễu |
| 17/10 tối | Chọn siêu tham số bằng fold theo thời gian cho mọi mô hình | Fold ngẫu nhiên làm SVM-RBF sụp trên valid |
| 17/10 23:05 | **Khóa v1** (trọng số w⁴) | |
| 18/10 01:26 | **Khóa v2** (w²) | Kiểm tra 10 seed: với w⁴ bản bỏ CZ tốt hơn |
| 18/10 sáng | Tách riêng 1.045 mạch đo khi Tuna-17 xuống cấp, đo lại từ đầu | Qubit vật lý 0 và 6 đọc sai trạng thái 1 (57% và 16%). Dữ liệu cũ ở `degraded_20261017/` |
| 18/10 trưa | Tài liệu 4 giai đoạn, câu chuyện từ ZZ | Góp ý của trưởng nhóm: chia rõ tạo mạch → mã hóa → chọn máy → chạy, đi từ kiến trúc chuẩn |
| 18/10 13:16 | **Khóa v3**: quy tắc một sai số chuẩn cho mọi mô hình | Kiểm tra bỏ dòng trùng cho thấy QSVM sụp 3/10 seed vì chọn C = 10. Quy tắc chọn sau khi thấy hiện tượng trên valid, nên số liệu v2 được báo cáo song song |
| 18/10 chiều | Rút lại kết luận "CZ giảm dao động" | Với v3, bỏ CZ đạt cùng mức |
| 18/10 chiều | Khung mạch chung `scripts/quantum_kernel_team.py` theo template của trưởng nhóm; script gửi chip lấy mạch từ đây | Trưởng nhóm yêu cầu cả đội code theo một khung. Đã kiểm tra mạch xuất ra trùng mạch đã chạy |
| 18/10 17:55 | Ghi trước kế hoạch đánh giá trên chip | Tránh diễn giải lại sau khi xem số |

Lịch sử khóa đầy đủ, kèm lý do bằng tiếng Anh, nằm trong `runs/locked_design.json`, mục `history`.

---

## 4. Các lần chạy chip

Mỗi lần chạy có thư mục riêng chứa `config.json` (chuỗi qubit, mã hóa), `samples.csv` (các dòng đã mã hóa) và `results.jsonl.gz` (số đo thô đã nén; giải nén bằng `scripts/pack_chip_data.py --unpack`).

| Thư mục | Chip | Mạch | Nội dung, kết quả |
|---|---|---|---|
| `runs/qi/tuna17-pilot` | Tuna-17 | 7 | Thí điểm đầu, 10 qubit: 7/7 mạch chạy được |
| `runs/qi/tuna17-main` | Tuna-17 | 360 | Thiết kế cũ 10×3, dừng ở 360 mạch; thiết kế này đã bỏ |
| `runs/qi/tuna17-15x2` | Tuna-17 | 210 | Họ 15×2, bản đầu: ⟨Z⟩ r = 0,997, ⟨ZZ⟩ 0,989, ⟨X⟩ 0,91 |
| `runs/qi/tuna17-15x2-eq-pilot` | Tuna-17 | 185 | Mã hóa xích đạo, 60 mẫu: ⟨Z⟩ 0,991, ⟨ZZ⟩ 0,987; AUC kernel chip 0,960, lý tưởng 0,950 |
| `runs/qi/tuna17-locked-valid500` | Tuna-17 | 300 | Khóa v1 (w⁴), 98 dòng valid: AP chip = lý tưởng, hiệu −0,000 [−0,002; 0,000] |
| `runs/qi/tuna17-locked-train` | Tuna-17 | 140 | Khóa v1, dừng khi đổi sang v2; không dùng |
| `runs/qi/tuna17-locked-train-w2` | Tuna-17 | đang chạy, 7.663 | Train của khóa hiện tại. `degraded_20261017/` là 1.045 mạch đo lúc chip hỏng, không dùng |
| `runs/qi/tuna17-w2-recheck` | Tuna-17 | 28 | Đo lại 8 mẫu sau sự cố: ⟨Z⟩ 0,991, ⟨ZZ⟩ 0,991 |
| `runs/qi/tuna17-locked-valid500-w2` | Tuna-17 | chờ, 1.500 | 500 dòng valid của khóa hiện tại |
| `runs/qi/tuna17_health_*.json` | Tuna-17 | 2 | Kiểm tra sức khỏe chip (`scripts/qi_health.py`) |
| `runs/sqc/dongling30-pilot` | Dongling | 185 | Bị từ chối: cụm qubit đạt ngưỡng trung thực có ít hơn 30 qubit |
| `runs/sqc/baihua30-pilot` | Baihua | 185 | 30 qubit, 60 mẫu train. Server giữ đúng 30 qubit, 29 CZ, không SWAP. ⟨Z⟩ 0,962, ⟨ZZ⟩ 0,951; AUC kernel chip 0,949, lý tưởng 0,950 |
| `runs/quafu/p5-pilot` | ScQ-P5 | 0 | Kẹt hàng đợi, không có kết quả |

Số liệu hiệu chuẩn Baihua và Dongling lúc chạy: `quafu/*_chip_info.json`. Mô hình nhiễu ước lượng từ chip: `runs/noise_model_tuna17_15x2.json`.

---

## 5. Kết quả mô phỏng và file tương ứng

Mọi kết quả chấm trên toàn bộ `valid.csv` (56.957 dòng, 57 gian lận) với 360 gian lận + 2.160 hợp lệ của train mỗi seed, trừ khi ghi khác.

| Thí nghiệm | File | Script |
|---|---|---|
| **Kết quả chính v3**, seed 0–9 | `runs/v3_orig_s0-9.{csv,txt}` | `ensembles.py --select 1se` |
| v3, bỏ dòng trùng, seed 4–7 (các seed từng sụp) | `runs/v3_dedup_s4-7.*` | `ensembles.py --dedup` |
| v2 (quy tắc chọn cũ), seed 0–9 | `runs/robust_time_split_2160_w2.*` | `ensembles.py --select best` |
| v2, bỏ dòng trùng (phát hiện sụp dẫn tới v3) | `runs/robust_time_split_2160_w2_dedup.*` | |
| Số qubit 5/10/15/30 (v2) | `runs/scaling_qubits.*` | `ensembles.py` |
| Chia ngẫu nhiên (khóa v1) | `runs/robust_random_split_2160.*` | |
| ZZ chuẩn v3 / bản không nhân 2 / lưới mở rộng | `runs/zz_baseline_v3_s0-2.*`, `runs/zz_lead_alpha1_s0-2.*`, `runs/zz_baseline_v3_wide_s0-2.*` | `zz_baseline.py` |
| RYRZ+CX (gói Knights) | `runs/knights_ryrz_cx_v3_s0-9.*` | `knights_baseline.py` |
| Brickwork ZZ (trưởng nhóm) | `runs/lead_brickwork_s0-2.*` | `lead_brickwork.py` |
| Kinh tế v3 / v2 | `runs/economic_eval_valid_v3_s0-4.*`, `runs/economic_eval_valid_w2.csv` | `economic_eval.py` |
| Kiểm tra code mô hình học trên số đo chip (697 dòng train): chip 0,738, lý tưởng 0,740 | `runs/eval_chip_trained_codecheck.csv` | `eval_chip_trained.py` |
| Thăm dò thiết kế ngày 17/10 (lịch sử) | `runs/design_search.csv`, `kernel_lab*.json`, `compare_seeds*.csv`, `ensembles*.csv`, `learning_*.{csv,txt}`, `explore_offset.csv`, `sweep_one_layer.csv` | script trong `scripts/` và `archive/scripts-explore/` |

**Cách đọc nhanh:**
- QSVM gần bằng RF và logistic (thấp hơn khoảng 0,017 ở cả 10 seed). Không nói "ngang" hay "thắng".
- QSVM ổn định nhất và hơn SVM-RBF.
- Trong các kernel đo được trên chip (projected), mạch đã khóa đạt cao nhất trong các feature map lượng tử đã thử.

---

## 6. Kiểm chứng

- **Định lý dạng đóng** trùng với statevector NumPy (khoảng 1e-15) và Qiskit (8,2e-15 trên 40 dòng): `scripts/verify_qiskit.py`.
- **Mạch trong khung chung** trùng mạch đã gửi chip: Tuna-17 600/600 trùng từng cổng; Baihua 180/180 trùng văn bản QASM, chỉ lệch ở chữ số thứ 16 của góc.
- **Mạch vẽ theo form ZZ của trưởng nhóm** cho cùng trạng thái với mạch chạy trên chip, kiểm tra trên 15 qubit với dữ liệu thật: `scripts/draw_full_circuit.py`.
- **Kiểm thử tự động:** `venv-quafu/Scripts/python -m unittest discover -s tests`, 16 kiểm thử.

---

## 7. Cấu trúc repo

| Thư mục | Nội dung |
|---|---|
| `scripts/` | Toàn bộ mã; danh mục theo nhóm trong `scripts/README.md` |
| `runs/` | Khóa thiết kế, kết quả, các lần chạy chip (mục 4, 5) |
| `reports/` | `quy-trinh-4-phase` (câu chuyện, lý thuyết, 4 giai đoạn), `bao-cao-luong-tu` (báo cáo kỹ thuật), `kinh-te-qsvm` (kinh tế); `figures/` chứa hình mạch |
| `quafu/` | Số liệu hiệu chuẩn chip Quafu |
| `tests/` | Kiểm thử tự động |
| `archive/` | `pilot-4qubit/` (pilot ban đầu); `scripts-explore/` (script thăm dò đã ngừng dùng, có README); `incoming/` (gói Knights, template `quantum_kernel.py` và ảnh của trưởng nhóm) |

Không nằm trong repo:
- dữ liệu ULB (`data/`, xem `HUONG_DAN_CHAY.md` mục 2, có SHA-256);
- môi trường ảo (`venv-quafu`, `venv-qi`; cài từ `requirements-*.txt`);
- `docs/` (tài liệu định hướng cũ);
- bộ đệm `runs/cache/`.

Token của Quantum Inspire và Quafu lưu ngoài repo (`~/.quafu/`); không bao giờ commit.

---

## 8. Ghi chú cho người làm tiếp

- **Hai môi trường ảo:** `venv-quafu` (mô phỏng, cổ điển, Quafu) và `venv-qi` (Quantum Inspire). pyquafu và SDK Quantum Inspire cần hai bản numpy khác nhau, nên không gộp được.
- **Script chạy chip chạy tiếp được:** chạy lại đúng lệnh thì chỉ gửi phần còn thiếu.
- **Trước khi chạy chip dài:** chạy `scripts/qi_health.py`. Nếu mạch hiệu chuẩn trong lúc chạy lệch hẳn so với trước, tách dữ liệu đo trong khoảng đó ra (như `degraded_20261017/`) rồi đo lại.
- **Mọi thay đổi thiết kế hoặc quy tắc chọn** phải ghi vào `runs/locked_design.json` (tăng phiên bản, ghi lý do) **trước** khi chạy trên valid. Test chỉ chấm một lần.
- **Nhánh git:** máy chính làm việc ở nhánh `hw-main`, đẩy lên repo private `dolong226/qsvm-fraud-quantum-hardware` qua remote `hw`. Nhánh `main` và remote `origin` là repo cũ, có lịch sử chứa dữ liệu thô; không đẩy nhánh đó sang repo mới.
