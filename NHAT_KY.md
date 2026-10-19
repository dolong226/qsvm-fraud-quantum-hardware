# Nhật ký quyết định

Mọi giờ là giờ Việt Nam (UTC+7). Lịch sử khóa thiết kế đầy đủ, kèm lý do bằng tiếng Anh, nằm trong `runs/locked_design.json`, mục `history`. Mỗi khi có quyết định mới, thêm một dòng vào cuối bảng.

| Thời điểm | Quyết định | Lý do |
|---|---|---|
| 17/10 sáng | Dùng đủ 30 đặc trưng, chạy trên chip thật | Mục tiêu của đội. Pilot 4 qubit cũ chuyển vào `archive/pilot-4qubit/` |
| 17/10 | Tuna-17 (Quantum Inspire) làm máy chính | Truy cập được từ Việt Nam, miễn phí. Baihua qua pyquafu bị từ chối quyền; ScQ-P5 kẹt hàng đợi |
| 17/10 chiều–tối | Kernel projected, mạch một lớp CZ; mã hóa robust z + arctan, RY quanh xích đạo; đặc trưng mạnh vào RY | Kernel fidelity cần N² mạch. Thí điểm cho thấy chip tái tạo ⟨Z⟩ tốt, nên thiết kế là nút thắt, không phải nhiễu |
| 17/10 tối | Chọn siêu tham số bằng fold theo thời gian cho mọi mô hình | Fold ngẫu nhiên làm SVM-RBF sụp trên valid |
| 17/10 23:05 | **Khóa v1** (trọng số w⁴) | |
| 18/10 01:26 | **Khóa v2** (trọng số w²) | Kiểm tra 10 seed: với w⁴ bản bỏ CZ tốt hơn |
| 18/10 sáng | Có quyền Baihua qua SQCLab; gửi thí điểm 30 qubit | Dongling từ chối mạch 30 qubit |
| 18/10 sáng | Tách riêng 1.045 mạch đo khi Tuna-17 xuống cấp, đo lại từ đầu | Qubit vật lý 0 và 6 đọc sai trạng thái 1 (57% và 16%). Dữ liệu cũ ở `runs/qi/tuna17-locked-train-w2/degraded_20261017/` |
| 18/10 sáng | Không chuyển sang hướng của gói Knights (6 qubit, kernel fidelity) | Không chạy được trên chip ở quy mô train (N² mạch). Chỉ lấy phần kiểm chứng và lưu vết |
| 18/10 trưa | Tài liệu 4 giai đoạn, câu chuyện xuất phát từ ZZ feature map | Góp ý của trưởng nhóm: chia rõ tạo mạch → mã hóa → chọn máy → chạy, và xuất phát từ kiến trúc chuẩn |
| 18/10 13:16 | **Khóa v3**: quy tắc một sai số chuẩn cho mọi mô hình | Kiểm tra bỏ dòng trùng cho thấy QSVM sụp 3/10 seed vì chọn C = 10. Quy tắc được chọn sau khi thấy hiện tượng trên valid, nên số liệu v2 được báo cáo song song |
| 18/10 13:25 | Rút gọn đánh giá v3 thành thí điểm (seed 0–9 gốc; seed 4–7 bỏ trùng) | Hạn chế thời gian; ghi vào file khóa trước khi có kết quả |
| 18/10 chiều | Rút lại kết luận "CZ giảm dao động" | Với v3, bản bỏ CZ đạt cùng mức |
| 18/10 chiều | Giữ hệ số 2 trong ZZ chuẩn; chạy thêm bản không nhân 2 của trưởng nhóm làm đối chứng | Hệ số 2 là exp(iφZ) của bài báo viết thành cổng. Một khối ZZ đo theo Z luôn cho phân bố đều, nên phép thử Quafu không phân biệt được hai cách |
| 18/10 chiều | Khung mạch chung `scripts/quantum_kernel_team.py` theo template của trưởng nhóm; script gửi chip lấy mạch từ đây | Trưởng nhóm yêu cầu cả đội code theo một khung. Đã kiểm tra mạch xuất ra trùng mạch đã chạy |
| 18/10 chiều | Repo GitHub private mới `qsvm-fraud-quantum-hardware`, lịch sử sạch | Lịch sử repo cũ chứa dữ liệu thô |
| 18/10 17:55 | Ghi trước kế hoạch đánh giá trên chip (`chip_evaluation_plan`) | Tránh diễn giải lại sau khi xem số |
| 18/10 18:00 | Tự động đo 500 dòng valid trên Tuna-17 ngay khi đo xong train | Cần valid đo trên chip để có kết quả học và chấm hoàn toàn trên chip |
| 18/10 19:45 | Sửa kết luận so với ZZ: mạch đã khóa cao nhất **trong các kernel đo được trên chip** (projected), không phải mọi ZZ | Khi cho ZZ chuẩn thử góc nhỏ (c = 0,05–0,1), kernel fidelity đạt 0,756 (hơn mạch đã khóa 0,746 ở 3/3 seed) nhưng cần một mạch cho mỗi cặp mẫu; kernel projected 0,729 |
| 18/10 22:42 | Watchdog ngoài session tự khởi động lại các lần chạy qua đêm | 21:20 cả 4 tiến trình nền bị dừng vì máy hết RAM; người dùng yêu cầu tự chạy lại |
| 18/10 23:35 | Brickwork ZZ của trưởng nhóm (16 qubit, 30 CX, projected, 3 seed): AP 0,733 ± 0,010; mạch đã khóa hơn ở 2/3 seed | Giữ thiết kế đã khóa. Kết luận "cao nhất trong các kernel chạy được trên chip" vẫn đúng |
| 19/10 00:45 | Đổi thứ tự đo trên Tuna-17: đo 500 dòng valid trước, đo nốt train sau (đã có 3.965/7.663 mạch) | Tuna chậm còn khoảng 130 mạch/giờ. Có valid sớm thì có kết quả chấm trên chip sớm hơn khoảng một ngày, phòng khi chip hỏng; kết quả cuối và tiêu chí `chip_evaluation_plan` không đổi |
| 19/10 01:32 | Phương án 1 (shot, cơ sở đo): quy tắc ghi trước chọn XY 64 shot, valid không xác nhận (AP 0,65–0,69 so với 0,75). XYZ 64 shot giữ nguyên chất lượng với 0,98 USD/giao dịch (rẻ hơn 6,2 lần). Chỉ đo Z đạt 0,75 | Ghi nguyên kết quả. Phương án 2–3 chạy với cấu hình ghi trước (XY 64) và, dán nhãn "sau khi xem valid", với XYZ 64 |
| 19/10 01:34 | Phương án 2 (lọc hai tầng) và 3 (ghép) không đạt ở cả hai cấu hình. Chấm lại danh sách ngắn bằng QSVM lợi bằng chấm lại bằng SVM-RBF cổ điển (miễn phí) | Kết luận kinh tế: chưa có lợi thế kinh tế của lượng tử; phần lợi ở N = 50 thuộc về họ phương pháp kernel |
| 19/10 02:00 | Ghi trước phép thử entanglement có tương tác phụ thuộc dữ liệu (`entanglement_plan`): thay chuỗi CZ bằng RZZ(λ(π−a_k)(π−a_{k+1})) như ZZ feature map | Hệ số cố định của CZ không mang thông tin dữ liệu; tiêu chí "entanglement có ích": thắng bản bỏ CZ ở ≥ 9/10 seed |
| 19/10 02:08 | Thêm đối chứng proposal đã hứa (XGBoost, SVM tuyến tính, SVM đa thức) và chỉ số vận hành (precision, recall, F1, báo nhầm, ma trận nhầm lẫn ở N = 50/100), 10 seed | SVM tuyến tính AP 0,772 cao nhất; XGBoost 0,757; QSVM 0,748 xếp 5/7. Ở N = 100 mọi mô hình bắt khoảng 44/57, RF 45,4 |
| 19/10 02:23 | Ghi trước thí nghiệm tối ưu kernel (`kernel_optimization_plan`): 30 hệ số góc tối ưu bằng kernel-target alignment, chỉ trên train | Học từ đội giải ba Fujitsu ("optimized quantum kernels"); cùng mạch, không tăng chi phí chip |
| 19/10 02:35 | Phép thử RZZ phụ thuộc dữ liệu không đạt tiêu chí: AP 0,742 (CZ 0,748, không entanglement 0,752), thắng bản không entanglement 1/10 seed | Kết luận "entanglement không đóng góp chất lượng" giữ nguyên, nay với cả tương tác cố định lẫn phụ thuộc dữ liệu |
| 19/10 03:05 | Chẩn đoán (không đổi thiết kế đã khóa): bỏ 15 features ô R_Z, bỏ 15 features ô R_Y; đo mức rò rỉ nhãn trong CV; chất lượng từng qubit trên chip | Trả lời các câu hỏi giám khảo mức Yếu (docs/hoi-dap-giam-khao) |
| 19/10 03:25 | Sửa mốc giờ các dòng 19/10 trong nhật ký và trong `runs/locked_design.json` cho khớp giờ commit git | Bản đầu ghi giờ ước lượng, có dòng muộn hơn cả commit; git là mốc gốc |
| 19/10 03:25 | Bỏ hoàn toàn phần mời doanh nghiệp đánh giá | Phản hồi ẩn danh không kiểm chứng được; dựa vào bằng chứng tái lập được (dữ liệu chip thô, mã, git) |
| 19/10 03:30 | Ablation: bỏ 15 features ô R_Z không đổi AP (0,749, 8/10 seed cao hơn); bỏ 15 features ô R_Y làm AP sụp (0,05). Rò rỉ nhãn trong CV: +0,004 AP trên CV, không đổi valid | Ghi vào giới hạn của paper; sửa câu "gấp 7 lần số features" thành "30 features, thông tin chủ yếu ở 15 features mạnh" |
| 19/10 03:40 | Chất lượng từng qubit: ⟨Z⟩ r ≥ 0,989 trên mọi qubit; qubit vật lý 0, 1 chỉ kém ở ⟨X⟩. Mô phỏng nhiễu từng qubit: chuỗi hiện tại 0,746 (lý tưởng 0,748), chuỗi đảo chiều 0,752 (10/10 seed) | Không đổi bố trí giữa chừng lần đo đang chạy; đảo chiều dành cho lần đo sau |
| 19/10 04:05 | Tối ưu kernel (kernel-target alignment) không đạt tiêu chí: alignment tăng nhưng AP valid 0,742 so với 0,748, thắng 2/10 seed | Giữ mạch đã khóa; báo cáo nguyên trạng |
| 19/10 04:05 | Ngân sách shot trên dữ liệu chip thật (rút bớt shot từ 1.313 giao dịch): 4.096 shot CV 0,8709 = lý tưởng 0,8706; 1.024 shot 0,869; 256 shot 0,856; 64 shot 0,849 | Mô phỏng chỉ có nhiễu shot quá lạc quan; cấu hình khuyến nghị là 1.024 shot, 2,21 USD (rẻ hơn 2,8 lần). Sửa mọi chỗ "64 shot, 6,2 lần" trong paper và slide |
| 19/10 04:35 | Đo train song song: 1.203 giao dịch chưa đo chuyển sang lần chạy `tuna17-locked-train-w2-p2`, do một thành viên tự chạy bằng tài khoản Quantum Inspire của mình (hướng dẫn trong README của thư mục); lần chạy chính giữ 1.317 giao dịch. Thêm `--submit-for` cho `qi_run.py` | Tuna chậm (khoảng 100 mạch/giờ, chip đang benchmarking); tài khoản là cá nhân theo điều khoản nhà cung cấp, nên mỗi người tự chạy, không chia sẻ token |
| 19/10 13:22 | Tài khoản thứ nhất chỉ chạy được 2 lô cùng lúc từ 01:00 do 3 lô rỗng bị kẹt ở trạng thái PLANNED (tiến trình bị dừng giữa lúc gửi hôm 18/10); đã đưa chúng vào hàng đợi để server đóng, `qi_run.py` giờ tự làm việc này khi khởi động. Phần 2 được đo thêm từ đầu kia (lần chạy `tuna17-locked-train-w2-p2r`, `--reverse`) bằng tài khoản thứ nhất, song song với thành viên đo từ đầu | Máy thành viên chạy nhanh hơn khoảng 2,5 lần vì có đủ 5 chỗ trong hàng đợi; bổ sung kế hoạch ghi trước khi gửi mạch p2r |
