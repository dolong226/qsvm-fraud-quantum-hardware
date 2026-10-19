# QSVM phát hiện gian lận thẻ trên phần cứng lượng tử thật

AI-Quantum Challenge 2026, hạng mục Ứng dụng lượng tử. Dữ liệu: bộ giao dịch thẻ ULB, gồm 30 đặc trưng `Time`, `V1`–`V28`, `Amount`, chia theo thời gian. Dự án **không tuyên bố ưu thế lượng tử**.

Cập nhật: 19/10/2026, 18:00 (giờ Việt Nam).

## Đọc gì ở đâu

| File | Nội dung |
|---|---|
| **`README.md`** (file này) | Tóm tắt, kết quả chính, việc đang làm |
| [`NHAT_KY.md`](NHAT_KY.md) | Nhật ký quyết định theo thời gian, kèm lý do |
| [`runs/README.md`](runs/README.md) | Mọi lần chạy chip và mọi file kết quả, kèm script sinh ra |
| [`HUONG_DAN_HOAN_TAT.md`](HUONG_DAN_HOAN_TAT.md) | **Làm tiếp không cần hỏi lại**: đo nốt trên chip, chấm chính thức, sửa paper/slide, chấm test, đọc dữ liệu chip |
| [`HUONG_DAN_CHAY.md`](HUONG_DAN_CHAY.md) | Chạy lại từ đầu: môi trường, dữ liệu (SHA-256), lệnh, số liệu mong đợi, xử lý sự cố |
| [`scripts/README.md`](scripts/README.md) | Danh mục script theo nhóm |
| `reports/paper/paper.pdf` | **Paper đầy đủ** (32 trang): công trình liên quan và các đội đạt giải, lý thuyết, mạch, phần cứng, thực nghiệm (cả học và chấm trên chip, tập test), kinh tế (ngân sách shot, lọc hai tầng, ghép mô hình), thảo luận. Hình sinh bằng `scripts/paper_figures.py` |
| `reports/quy-trinh-4-phase.pdf` | Câu chuyện từ ZZ feature map, lý thuyết (định lý dạng đóng), 4 giai đoạn, nguồn |
| `reports/bao-cao-luong-tu.pdf`, `reports/kinh-te-qsvm.pdf` | Báo cáo kỹ thuật lượng tử; bối cảnh kinh tế, chi phí, hòa vốn |
| `reports/slides/slides.pdf` | Slide trình bày (Beamer, 23 trang): bối cảnh kinh tế, câu chuyện từ ZZ, mạch, chip, kết quả valid và test, hòa vốn. Sửa trong `slides.tex` rồi biên dịch bằng `pdflatex` |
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
- **Tuna-17, 15 qubit:** 9.182 mạch dùng được; ⟨Z⟩, ⟨ZZ⟩ khớp công thức (r ≈ 0,99).
- **Học và chấm hoàn toàn trên Tuna-17** (2.097/2.520 giao dịch train đo được trước khi chip ngừng, 500 giao dịch valid): AP QSVM 0,753, **ngang cổ điển** trên cùng dòng (logistic và SVM-RBF 0,777, RF 0,733; hiệu QSVM − logistic −0,011 [−0,064; +0,030], mọi khoảng chứa 0); lý tưởng 0,723; bỏ hiệu chỉnh lỗi đọc 0,752. Công trình gần nhất (Arora 2026) mất 0,11 PR-AUC khi lên chip; ở đây không mất.
- **Baihua, 30 qubit:** kernel trên số đo chip tách lớp ngang kernel lý tưởng (AUC 0,949 so với 0,950).

**Kinh tế:**
- Ở 50 cảnh báo đầu, QSVM và SVM-RBF chặn nhiều hơn RF khoảng 4% số tiền.
- Ở 100 cảnh báo, mọi mô hình chặn khoảng 63,4%.
- Chi phí phần cứng chưa hòa vốn.

**Cách đọc:** QSVM gần bằng các mô hình cổ điển tốt nhất (thấp hơn khoảng 0,017), ổn định nhất, và đạt cao nhất trong các feature map lượng tử đã thử **với kernel đo được trên chip (projected)**. ZZ chuẩn với kernel fidelity và góc nhỏ nhỉnh hơn khoảng 0,01, nhưng kernel đó cần một mạch cho mỗi cặp mẫu. Mạch mô phỏng được bằng máy cổ điển.

**Tập test** (chấm một lần, 19/10 17:44, theo `test_plan` trong `runs/locked_design.json`; mức A, đặc trưng lý tưởng, 56.962 giao dịch, 75 gian lận, 10 seed): random forest 0,794; SVM tuyến tính 0,790; **QSVM 0,782 ± 0,002**; logistic 0,782; XGBoost 0,771; SVM-RBF 0,761; SVM đa thức 0,752. Mọi hiệu so với QSVM có khoảng tin cậy chứa 0; QSVM dao động ít nhất. Ở 100 cảnh báo đầu QSVM chặn 69% tiền gian lận, ngang mô hình tốt nhất; ở 50 cảnh báo đầu chặn ít hơn (2.163 so với 3.638–4.738). Mức B (học và chấm trên chip) chờ chip. Tài liệu của gói Knights (từng xem phần test ULB ở Stage 6) không được dự án sử dụng.

## Đang làm (19/10)

| Việc | Trạng thái |
|---|---|
| Valid 500 giao dịch trên Tuna-17 | Xong (1.521 mạch) |
| Train trên Tuna-17 | 2.097/2.520 giao dịch: phần 1 (1.317), bản tạm phần 2 của thành viên (`p2-tam`, 658), máy chính đo từ cuối (`p2r`, 122) |
| Chip | Mọi chip phần cứng Quantum Inspire `OFFLINE` từ khoảng 16:27 ngày 19/10; các lô đã gửi nằm chờ trên server |
| Chấm học và chấm trên chip | Xong trên 2.097 giao dịch (bản đang ghi trong paper và slide) |
| Test mức A | Xong (một lần) |
| Test mức B (500 giao dịch trên chip) | Chờ chip (14/500) |

**Tiếp theo:** khi chip hoạt động lại, các bộ chạy nền trên máy chính tự đo nốt train, tự chấm chính thức và tự đo test; thành viên chạy lại đúng lệnh cũ rồi gửi bản cuối. Nếu chip không hoạt động lại trước hạn nộp, paper và slide hiện tại là bản nộp. Hướng dẫn đầy đủ: `HUONG_DAN_HOAN_TAT.md`. Xem nhanh tình trạng: `venv-quafu\Scripts\python scripts\chip_status.py`.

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
