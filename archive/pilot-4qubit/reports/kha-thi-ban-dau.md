# Kiểm tra khả thi ban đầu

Thời điểm: 2026-10-06T11:34:02+07:00.

**Chưa có kết quả phát hiện gian lận.** Số đo dưới đây chỉ kiểm tra tài nguyên tính kernel; không có dữ liệu giao dịch hay mô hình phân loại.

## Môi trường

Python: 3.14.5; Windows-11-10.0.26200-SP0.

| Thư viện | Có thể tìm thấy | Phiên bản |
| --- | --- | --- |
| numpy | Có | 2.5.3 |
| scipy | Có | 1.18.1 |
| pandas | Chưa | — |
| sklearn | Chưa | — |
| qiskit | Chưa | — |
| qiskit_machine_learning | Chưa | — |
| xgboost | Chưa | — |

Kiểm tra trên chỉ xác định thư viện, chưa kiểm chứng tương thích đầy đủ.

File dữ liệu dự kiến: `D:\Repositories\HVTC\data\raw\creditcard.csv`. Có file: **chưa**; chưa kiểm tra nội dung.

## Ngân sách theo phép tính

Theo số liệu đề xuất, lấy ngẫu nhiên 1.000 dòng chỉ kỳ vọng 1.73 gian lận.

Nếu lập ma trận float64 trên toàn bộ 284,807 dòng, riêng ma trận cần khoảng **604.4 GiB**. Đây không phải quy mô train được đề xuất.

Ước lượng cho một split đánh giá 57.000 dòng (chưa đo split thực tế):

| Train | Qubit | Ma trận train MiB | Cache trạng thái train + split MiB | Ma trận cross đầy đủ MiB | Số cặp train + val + test nếu ước lượng từng cặp |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 4 | 2.0 | 14.0 | 222.7 | 58,498,816 |
| 512 | 8 | 2.0 | 224.7 | 222.7 | 58,498,816 |
| 1,024 | 4 | 8.0 | 14.2 | 445.3 | 117,259,776 |
| 1,024 | 8 | 8.0 | 226.7 | 445.3 | 117,259,776 |

Tính cross kernel từng khối giảm bộ nhớ cần giữ. Cache trạng thái chỉ áp dụng cho mô phỏng statevector; QPU không cho đọc toàn bộ statevector bằng một lần chuẩn bị. Số cặp không phải số lần chuẩn bị trạng thái ở cách mô phỏng có cache.

Các con số chưa gồm bộ nhớ/thời gian fit SVM, SDK, BLAS workspace, các cấu hình/seed bổ sung hoặc QPU calibration. Suy luận tối ưu có thể dùng ít cột hơn khi biết số support vectors.

## Phép đo trên máy hiện tại

Dữ liệu đo là các góc số ngẫu nhiên không có nhãn, không phải giao dịch. NumPy mô phỏng trạng thái chính xác, lấy trung vị ba lần; chưa đối chiếu triển khai này với Qiskit. Chưa đo đỉnh bộ nhớ tiến trình.

| Train | Map | Qubit | Lặp | Chuẩn bị train (s) | Kernel train (s) | Chuẩn bị 2.048 mẫu đánh giá (s) | Cross theo khối (s) |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | Z | 4 | 1 | 0.0004 | 0.0021 | 0.0024 | 0.0098 |
| 512 | ZZ | 4 | 1 | 0.0007 | 0.0022 | 0.0029 | 0.0099 |
| 512 | ZZ | 4 | 2 | 0.0011 | 0.0021 | 0.0052 | 0.0108 |
| 512 | ZZ | 8 | 1 | 0.0220 | 0.0041 | 0.0992 | 0.0232 |
| 1024 | Z | 4 | 1 | 0.0012 | 0.0076 | 0.0023 | 0.0188 |
| 1024 | ZZ | 4 | 1 | 0.0013 | 0.0069 | 0.0029 | 0.0189 |
| 1024 | ZZ | 4 | 2 | 0.0025 | 0.0070 | 0.0057 | 0.0193 |
| 1024 | ZZ | 8 | 1 | 0.0471 | 0.0140 | 0.1015 | 0.0350 |

Kiểm tra toán học đã qua: chuẩn trạng thái, đường chéo, đối xứng, miền giá trị và PSD trên khối 32 mẫu; đối chiếu thêm công thức Z và trạng thái ZZ hai qubit một lần lặp.

Sai lệch tối đa giữa Z một lần lặp và công thức kernel cổ điển: **1.78e-15**.

Kết quả này ủng hộ việc bắt đầu pilot statevector nhỏ. Không chứng minh hiệu quả phân loại, ngân sách 30 phút trên toàn split, độ trễ QPU hay ưu thế lượng tử; các phần đó cần dữ liệu và chương trình huấn luyện thật.

## Việc cần trước thử nghiệm gian lận

Có file dữ liệu và điều kiện sử dụng; tạo môi trường riêng với thư viện mô hình tương thích; kiểm tra SDK quantum; khóa split và protocol; chạy đối chứng cổ điển trước. Bộ định hướng chưa có chương trình huấn luyện.

Chi tiết máy đọc được: `kha-thi-ban-dau.json`. Cấu hình kế hoạch: `configs/pilot.json`.
