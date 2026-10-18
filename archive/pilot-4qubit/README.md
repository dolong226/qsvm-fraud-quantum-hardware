# Lưu trữ: nhánh thử nghiệm 4 qubit (đã dừng)

Dời vào đây ngày 13/10/2026. Sau buổi họp, nhóm chuyển sang dùng cả 30 đặc trưng trên toàn bộ dữ liệu; phần đang dùng nằm ở `data/mlg-ulb/modeling/` và `scripts/export_for_modeling.py`.

Nhánh này gồm: bảng 29 đặc trưng ứng viên (`log1p_Amount` thay cho `Amount`, không có `Time`), 6 train subset 512/1.024 dòng với 25% gian lận, chọn 4 đặc trưng bằng ANOVA F, StandardScaler, cắt ±3 và mã hóa góc.

| Thư mục | Nội dung |
| --- | --- |
| `data/mlg-ulb/candidates/` | Bảng X/y/metadata 29 đặc trưng của ba tập chia theo thời gian |
| `data/mlg-ulb/subsets/` | 6 subset cùng cột đã chọn, scaler và góc |
| `scripts/` | Script tạo các bảng trên, `verify_handoff.py`, `check_feasibility.py` |
| `configs/pilot.json` | Cấu hình kế hoạch của nhánh này |
| `reports/` | Báo cáo và số liệu chẩn đoán của nhánh này |

Các script dùng đường dẫn tính từ thư mục cha của `scripts/`, và vẫn đọc `data/mlg-ulb/splits/` hoặc `creditcard_with_id.csv` ở thư mục gốc dự án. Muốn chạy lại thì dời `scripts/`, `configs/` và hai thư mục dữ liệu về vị trí cũ ở gốc dự án.
