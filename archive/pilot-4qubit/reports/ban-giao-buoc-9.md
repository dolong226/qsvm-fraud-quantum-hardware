# Bước 9 — Kiểm tra gói bàn giao

Sinh bởi `scripts/verify_handoff.py`. Kết quả: **tất cả kiểm tra đạt**.

| Kiểm tra | Kết quả | Ghi chú |
| --- | --- | --- |
| Split rời nhau | Đạt |  |
| Thứ tự Time: train < validation < test | Đạt |  |
| X không chứa Class/record_id/Time | Đạt |  |
| Validation tự nhiên (không cân bằng) | Đạt | 0.1001% gian lận |
| ID thuộc train (6 subset) | Đạt |  |
| X/y/metadata khớp dòng (6 subset) | Đạt |  |
| Cột và thứ tự khớp pipeline (6 subset) | Đạt |  |
| Số lớp đúng (6 subset) | Đạt |  |
| Không NaN/Inf (6 subset) | Đạt |  |
| Scaler transform lại khớp Z (6 subset) | Đạt |  |
| Theta trong [0, pi] (6 subset) | Đạt |  |
| Validation khớp ID/nhãn (6 subset) | Đạt |  |
| Test chưa transform/tạo góc | Đạt |  |
