# Script thăm dò đã ngừng dùng

Các script này phục vụ giai đoạn thăm dò ngày 17–18/10/2026. Chúng không còn được script nào khác import. Giữ lại để tra cứu cách ra các số liệu cũ. Muốn chạy lại thì chép về `scripts/`, vì chúng import `encoding.py` và `kernel_lab.py` từ thư mục đó.

| Script | Vai trò cũ | Thay bằng |
|---|---|---|
| `sweep_one_layer.py`, `explore_offset.py` | Quét tham số mã hóa cho thiết kế một lớp | `ensembles.py` với `runs/locked_design.json` |
| `train_projected_kernel.py` | Học kernel projected từ số đo chip, bản đầu | `eval_hw_valid.py` |
| `ideal_reference.py` | Tính kỳ vọng lý tưởng cho một lần chạy Tuna-17 | `sqc_analyze.py` (đọc được cả lần chạy Quantum Inspire) |
| `quafu_circuit.py`, `quafu_submit.py`, `quafu_fetch.py` | Gửi mạch qua pyquafu (ScQ-P5). pyquafu 0.4.5 đọc sai `valid_gates`, đã sửa trong `quafu_submit.py` | `sqc_run.py` (Quafu SQCLab, Baihua) |
