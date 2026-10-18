# QSVM phát hiện gian lận thẻ trên phần cứng lượng tử thật

AI-Quantum Challenge 2026, hạng mục Ứng dụng lượng tử. Dữ liệu: bộ giao dịch thẻ ULB (30 đặc trưng: `Time`, `V1`–`V28`, `Amount`), chia theo thời gian. Dự án **không tuyên bố ưu thế lượng tử**.

## Tóm tắt

- **Mạch** (`runs/locked_design.json`, khóa v3): 15 qubit; qubit k nhận 2 đặc trưng qua RY và RZ; một lớp CZ trên chuỗi qubit (14 CZ, độ sâu 5). Mạch là một biến thể của ZZ feature map (Havlíček 2019): tương tác ZZ có góc cố định, nên đúng bằng cổng CZ gốc của chip. Từ mỗi mạch đo được 87 kỳ vọng ⟨X⟩, ⟨Y⟩, ⟨Z⟩ và tương quan láng giềng. Kernel Gauss trên các kỳ vọng đó (kernel projected), ghép 25 SVM.
- **Phần cứng:**
  - Tuna-17 (QuTech, Quantum Inspire): 15 qubit, số đo khớp công thức (⟨Z⟩, ⟨ZZ⟩: r ≈ 0,99).
  - Baihua (BAQIS, Quafu): 30 qubit, mỗi đặc trưng một qubit. Kernel trên số đo chip tách lớp ngang kernel lý tưởng (AUC 0,949 so với 0,950).
- **Kết quả trên `valid.csv`** (mô phỏng chính xác, 10 seed, cùng dữ liệu train, cùng quy trình chọn siêu tham số cho mọi mô hình):

| Mô hình | AP |
|---|---|
| QSVM, mạch đã khóa | 0,748 ± 0,002 |
| RYRZ+CX (6 qubit, gói Knights), kernel fidelity / projected | 0,740 / 0,726 |
| ZZ feature map chuẩn, 15 qubit (3 seed) | 0,64–0,68 |
| Rừng ngẫu nhiên / hồi quy logistic / SVM-RBF | 0,765 / 0,762 / 0,715 |

- **Cách đọc:** QSVM gần bằng các mô hình cổ điển tốt nhất, ổn định nhất, và hơn các feature map lượng tử chuẩn trong cùng điều kiện. Vướng víu không làm tăng độ chính xác. Mạch mô phỏng được bằng máy cổ điển (có công thức dạng đóng). Tập test chưa được chấm.

## Tài liệu

| File | Nội dung |
|---|---|
| `HUONG_DAN_CHAY.md` | Chạy lại toàn bộ: môi trường, dữ liệu (kèm SHA-256), lệnh, số liệu mong đợi, xử lý sự cố |
| `reports/quy-trinh-4-phase.pdf` | Câu chuyện và bốn giai đoạn (tạo mạch, mã hóa, chọn máy, chạy), định lý dạng đóng, nguồn |
| `reports/bao-cao-luong-tu.pdf` | Báo cáo kỹ thuật phần lượng tử |
| `reports/kinh-te-qsvm.pdf` | Bối cảnh kinh tế Việt Nam và thế giới, chi phí phần cứng, hòa vốn |
| `reports/figures/` | Hình mạch (dạng chạy trên chip và dạng ZZ theo khung của trưởng nhóm) |

## Cấu trúc repo

| Thư mục | Nội dung |
|---|---|
| `scripts/` | Toàn bộ mã. `quantum_kernel_team.py` là khung mạch chung của đội (theo template của trưởng nhóm); `encoding.py` mã hóa; `qi_run.py`, `sqc_run.py` gửi mạch lên Tuna-17, Baihua; `ensembles.py`, `classical_baseline.py`, `zz_baseline.py`, `knights_baseline.py`, `lead_brickwork.py` đánh giá |
| `runs/` | Kết quả: bảng so sánh (CSV, TXT), khóa thiết kế, cấu hình và số đo thô từng lần chạy chip (`results.jsonl.gz`; giải nén bằng `scripts/pack_chip_data.py --unpack`) |
| `quafu/` | Số liệu hiệu chuẩn chip Baihua, Dongling tại thời điểm chạy |
| `archive/` | Pilot 4 qubit ban đầu; tài liệu nhận từ thành viên khác (gói Knights, template và ảnh của trưởng nhóm) |
| `tests/` | Kiểm thử cũ của bước đánh giá dự đoán |

Dữ liệu ULB không nằm trong repo; xem `HUONG_DAN_CHAY.md`, mục 2.
