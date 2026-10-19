# QSVM phát hiện gian lận thẻ trên phần cứng lượng tử thật

AI-Quantum Challenge 2026, hạng mục Ứng dụng lượng tử. Dữ liệu: bộ giao dịch thẻ ULB, gồm 30 đặc trưng `Time`, `V1`–`V28`, `Amount`, chia theo thời gian. Dự án **không tuyên bố ưu thế lượng tử**.

Cập nhật: 18/10/2026, 18:20 (giờ Việt Nam).

## Đọc gì ở đâu

| File | Nội dung |
|---|---|
| **`README.md`** (file này) | Tóm tắt, kết quả chính, việc đang làm |
| [`NHAT_KY.md`](NHAT_KY.md) | Nhật ký quyết định theo thời gian, kèm lý do |
| [`runs/README.md`](runs/README.md) | Mọi lần chạy chip và mọi file kết quả, kèm script sinh ra |
| [`HUONG_DAN_CHAY.md`](HUONG_DAN_CHAY.md) | Chạy lại từ đầu: môi trường, dữ liệu (SHA-256), lệnh, số liệu mong đợi, xử lý sự cố |
| [`scripts/README.md`](scripts/README.md) | Danh mục script theo nhóm |
| `reports/paper/paper.pdf` | **Paper đầy đủ** (25 trang): công trình liên quan và các đội đạt giải, lý thuyết, mạch, phần cứng, thực nghiệm, kinh tế (ngân sách shot, lọc hai tầng, ghép mô hình), thảo luận. Hình sinh bằng `scripts/paper_figures.py` |
| `reports/quy-trinh-4-phase.pdf` | Câu chuyện từ ZZ feature map, lý thuyết (định lý dạng đóng), 4 giai đoạn, nguồn |
| `reports/bao-cao-luong-tu.pdf`, `reports/kinh-te-qsvm.pdf` | Báo cáo kỹ thuật lượng tử; bối cảnh kinh tế, chi phí, hòa vốn |
| `reports/slides/slides.pdf` | Slide trình bày (Beamer, 15 trang): bối cảnh kinh tế, câu chuyện từ ZZ, mạch, chip, kết quả, hòa vốn. Sửa trong `slides.tex` rồi biên dịch bằng `pdflatex` |
| `reports/figures/` | Hình mạch, cả dạng chạy trên chip lẫn dạng ZZ theo khung của trưởng nhóm |

## Mạch

`runs/locked_design.json`, khóa v3:
- 15 qubit. Qubit k nhận 2 đặc trưng qua RY(a) và RZ(b).
- Sau đó là CZ trên các cạnh chẵn rồi các cạnh lẻ của chuỗi: 14 CZ, độ sâu 5.
- Mỗi mẫu đo 3 lần (X, Y, Z), được 87 kỳ vọng.
- Kernel Gauss trên các kỳ vọng đó (kernel projected), ghép 25 SVM.
- Siêu tham số chọn trên các fold theo thời gian của train, bằng quy tắc một sai số chuẩn.

Mạch là một biến thể của ZZ feature map (Havlíček 2019): góc tương tác ZZ cố định, nên mỗi tương tác đúng bằng một cổng CZ gốc của chip. Nhờ vậy có công thức dạng đóng, mạch nông và chạy được trên chip. Mạch được viết trong khung chung của đội `scripts/quantum_kernel_team.py`, theo template của trưởng nhóm.

## Kết quả chính

Trên toàn bộ `valid.csv`, mô phỏng chính xác, cùng dòng train và cùng quy trình chọn cho mọi mô hình:

| Mô hình | AP |
|---|---|
| **QSVM, mạch đã khóa** | **0,748 ± 0,002** (10 seed, không seed nào sụp) |
| QSVM bỏ CZ | 0,752 ± 0,006 (vướng víu không làm tăng chất lượng) |
| RYRZ+CX 6 qubit (gói Knights), kernel fidelity / projected | 0,740 / 0,726 (kernel fidelity không chạy được trên chip ở quy mô này) |
| ZZ feature map chuẩn 15 qubit, góc nhỏ (c = 0,05–0,1): fidelity / projected | 0,756 / 0,729 (3 seed; fidelity không chạy được trên chip ở quy mô này) |
| ZZ feature map chuẩn, lưới góc cũ (c ≥ 0,25): projected / fidelity | 0,681 / 0,644 (3 seed) |
| ZZ không nhân 2 (bản trưởng nhóm thử trên Quafu), fidelity / projected | 0,586 / 0,537 (3 seed) |
| Brickwork ZZ của trưởng nhóm (16 qubit, 30 CX), projected | 0,733 ± 0,010 (3 seed; mạch đã khóa hơn ở 2/3 seed) |
| Rừng ngẫu nhiên / hồi quy logistic / SVM-RBF | 0,765 / 0,762 / 0,715 |

**Phần cứng:**
- **Tuna-17, 15 qubit:** số đo khớp công thức (r ≈ 0,99). AP từ số đo chip bằng AP lý tưởng trên 98 dòng valid (khóa v1).
- **Baihua, 30 qubit:** kernel trên số đo chip tách lớp ngang kernel lý tưởng (AUC 0,949 so với 0,950).

**Kinh tế:**
- Ở 50 cảnh báo đầu, QSVM và SVM-RBF chặn nhiều hơn RF khoảng 4% số tiền.
- Ở 100 cảnh báo, mọi mô hình chặn khoảng 63,4%.
- Chi phí phần cứng chưa hòa vốn.

**Cách đọc:** QSVM gần bằng các mô hình cổ điển tốt nhất (thấp hơn khoảng 0,017), ổn định nhất, và đạt cao nhất trong các feature map lượng tử đã thử **với kernel đo được trên chip (projected)**. ZZ chuẩn với kernel fidelity và góc nhỏ nhỉnh hơn khoảng 0,01, nhưng kernel đó cần một mạch cho mỗi cặp mẫu. Mạch mô phỏng được bằng máy cổ điển.

**Tập test chưa được chấm.** Kế hoạch chấm đã ghi trước (`test_plan` trong `runs/locked_design.json`), chấm một lần ở cuối. Tài liệu của gói Knights (từng xem phần test ULB ở Stage 6) không được dự án sử dụng.

## Đang làm (19/10)

| Việc | Trạng thái |
|---|---|
| Valid 500 giao dịch trên Tuna-17 | Xong |
| Train (2.097/2.520 giao dịch đo được trước khi chip ngừng 19/10) | Học trên chip, chấm trên chip: AP QSVM chip 0,753, ngang cổ điển (logistic, SVM-RBF 0,777; RF 0,733; mọi hiệu chứa 0), lý tưởng 0,723 |
| Train phần 2 (1.203 giao dịch) | Đang đo từ hai đầu: thành viên (`p2`) và máy chính (`p2r`) |
| Test 500 giao dịch trên chip | Tạm dừng (45/1.521 mạch), đo tiếp khi còn quota |

**Tiếp theo:** nhận kết quả phần 2, chấm chính thức, cập nhật paper và slide, rồi chấm test khi đội chốt. Hướng dẫn đầy đủ, kể cả cách đọc dữ liệu chip: `HUONG_DAN_HOAN_TAT.md`. Xem nhanh tình trạng: `venv-quafu\Scripts\python scripts\chip_status.py`.

Chi tiết từng bước: `HUONG_DAN_CHAY.md`.

## Cấu trúc repo

| Thư mục | Nội dung |
|---|---|
| `scripts/` | Mã nguồn |
| `runs/` | Khóa thiết kế, kết quả, các lần chạy chip (số đo thô nén `.gz`) |
| `reports/` | Báo cáo PDF và LaTeX, hình mạch |
| `quafu/` | Số liệu hiệu chuẩn chip Quafu |
| `tests/` | Kiểm thử tự động: `venv-quafu/Scripts/python -m unittest discover -s tests` |
| `archive/` | Pilot 4 qubit; script thăm dò đã ngừng dùng; tài liệu nhận từ thành viên khác (gói Knights, template và ảnh của trưởng nhóm) |

Không nằm trong repo:
- dữ liệu ULB (xem `HUONG_DAN_CHAY.md`, mục 2);
- môi trường ảo (cài từ `requirements-*.txt`);
- `docs/` (tài liệu định hướng cũ);
- token Quantum Inspire và Quafu (lưu ngoài repo, không bao giờ commit).

Máy chính làm việc ở nhánh `hw-main`, đẩy lên repo này qua remote `hw`. Nhánh `main` và remote `origin` là repo cũ, có lịch sử chứa dữ liệu thô; không đẩy nhánh đó lên đây.
