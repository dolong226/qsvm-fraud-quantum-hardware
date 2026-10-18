# Hướng dẫn chạy lại thực nghiệm QSVM

Cập nhật 18/10/2026. Tài liệu này dành cho người muốn **tự chạy lại** toàn bộ thực nghiệm: dựng môi trường, lấy dữ liệu, chạy mô phỏng, gửi mạch lên chip, rồi đối chiếu với số liệu đã công bố. Lý thuyết và lý do của từng lựa chọn nằm trong `reports/quy-trinh-4-phase.pdf`. Ở đây chỉ có thao tác.

Mọi lệnh chạy từ thư mục gốc của repo. Ví dụ viết cho Windows (`venv-quafu/Scripts/python`). Trên Linux hoặc HPC, thay bằng `venv-quafu/bin/python`, phần còn lại giữ nguyên.

> **Quy tắc về tập test.** Không lệnh nào dưới đây đụng tới `test.csv`, trừ mục 8. Mục 8 chỉ chạy **một lần**, khi cả đội đã đồng ý.

---

## 1. Môi trường

Cần Python 3.12. Hai môi trường ảo, vì SDK Quantum Inspire cần numpy 2 còn `pyquafu` cần numpy 1:

| Venv | Dùng cho | Cài |
|---|---|---|
| `venv-quafu` | Mô phỏng, mô hình cổ điển, gửi mạch lên Quafu (Baihua) | `requirements-sim.txt` |
| `venv-qi` | Gửi mạch lên Quantum Inspire (Tuna-17) | `requirements-qi.txt` |

```bash
py -3.12 -m venv venv-quafu
venv-quafu/Scripts/python -m pip install -r requirements-sim.txt
py -3.12 -m venv venv-qi
venv-qi/Scripts/python -m pip install -r requirements-qi.txt
```

Phiên bản trong hai file requirements là đúng phiên bản đã dùng để ra số liệu. Thư viện khác phiên bản có thể làm lệch chữ số cuối, nhưng không làm đổi kết luận.

## 2. Dữ liệu

Nguồn gốc: bộ *Credit Card Fraud Detection* của ULB (giao dịch thẻ châu Âu, 9/2013), mô tả trong Dal Pozzolo và cộng sự, IEEE SSCI 2015.

Bản dùng cho mô hình là `data/mlg-ulb/modeling_data.zip` (ngày 13/10/2026). Giải nén để được `data/mlg-ulb/modeling/{time_split,random_split}/`. Thư mục `data/` bị `.gitignore` chặn, nên phải nhận file từ đội.

Sau khi giải nén, kiểm tra SHA-256 (`sha256sum` trên Linux/Git Bash, `Get-FileHash` trên PowerShell):

| File | SHA-256 |
|---|---|
| `data/mlg-ulb/creditcard.csv` (gốc) | `76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89` |
| `data/mlg-ulb/modeling_data.zip` | `9c7d56bbb21a1b6e4bbe58ef7c6202815370c84180fcb44fde462fe292d137d4` |
| `modeling/time_split/train.csv` | `9de05aa811f2911a81623383ad37699e4eb00da4b74881acabb4ed99079e318f` |
| `modeling/time_split/valid.csv` | `2870a55693c2eb235c9d6f9ead8fb7186c303b76f936d45ad0140b24a1f8deae` |
| `modeling/time_split/test.csv` | `18dff2ba80466b453b2ad714c8c5af77c8ac36edc38b231c38f194a20caadb1d` |

Kích thước đúng: train 170.888 dòng (360 gian lận), valid 56.957 (57), test 56.962 (75). Bộ này còn dòng trùng lặp, trong đó 18 dòng gian lận ở train. Không dòng valid hay test nào trùng với một dòng train. Mục 4.4 kiểm tra kết quả khi bỏ các dòng trùng.

## 3. Tài khoản phần cứng (chỉ cần khi chạy chip)

| Nền tảng | Cách đăng nhập | Token lưu ở |
|---|---|---|
| Quantum Inspire (Tuna-17), miễn phí, mở cho Việt Nam | `venv-qi/Scripts/qi login`, xác nhận trên trình duyệt | do SDK tự quản lý |
| Quafu SQCLab (Baihua) | lấy token trên trang SQCLab (hết hạn sau 30 ngày) | `~/.quafu/sqc_token` (một dòng) |

**Không commit token và không dán token vào tài liệu.** Mỗi tài khoản Quafu có hạn mức 1.000 task/ngày. Chỉ dùng tài khoản thật của thành viên đội, không tạo tài khoản phụ để vượt hạn mức.

## 4. Mô phỏng (không cần chip)

Thiết kế đã khóa nằm trong `runs/locked_design.json`, tên `15x2 CZ s2 auc equator +corr w2` trong `SPECS` của `scripts/kernel_lab.py`. Mọi lệnh ở mục này chấm trên **toàn bộ `valid.csv`**, mô phỏng không nhiễu. Chạy lại với cùng seed sẽ ra cùng số.

Có thể giảm `--jobs` nếu thiếu RAM. Mỗi tiến trình tốn khoảng 1–2 GB.

**Quy tắc chọn siêu tham số (khóa v3, 18/10/2026).** Mọi script đánh giá (`ensembles.py`, `zz_baseline.py`, `economic_eval.py`, `eval_hw_valid.py`) mặc định dùng `--select 1se`. Đó là quy tắc một sai số chuẩn: trong các điểm lưới có AP trung bình trên các fold không kém điểm tốt nhất quá một sai số chuẩn, chọn điểm đơn giản nhất. Thêm `--select best` để tái lập số liệu của khóa v1/v2 (chọn điểm có AP trung bình cao nhất). Lý do đổi quy tắc ghi trong `runs/locked_design.json`.

### 4.1. Kết quả chính: QSVM và cổ điển, 10 seed

```bash
venv-quafu/Scripts/python scripts/ensembles.py --split time_split --seeds 10 --jobs 5 --bags 25 --subspace --legit 2160 --designs "B2=15x2 CZ s2 auc equator +corr w2" "B2nocz=15x2 noCZ s2 auc equator +corr w2" --out runs/v3_orig_s0-9.csv
```

Mỗi seed dùng cả 360 dòng gian lận và 2.160 dòng hợp lệ lấy ngẫu nhiên từ train. Siêu tham số của mọi mô hình được chọn trên các fold theo thời gian của train. Thời gian chạy khoảng 1–1,5 giờ.

| Dòng trong kết quả | AP mong đợi, v3 (`--select 1se`) | v2 (`--select best`, file `robust_time_split_2160_w2.csv`) |
|---|---|---|
| `QSVM B2 bagged x25` (mô hình chốt) | 0,748 ± 0,002 | 0,741 ± 0,044 |
| `QSVM B2nocz bagged x25` (bỏ CZ) | 0,752 ± 0,006 | 0,708 ± 0,167 |
| `random_forest` | 0,765 ± 0,004 | 0,756 ± 0,010 |
| `logistic` | 0,762 ± 0,018 | 0,748 ± 0,030 |
| `svm_rbf` | 0,715 ± 0,077 | 0,678 ± 0,121 |

### 4.2. Số qubit: 5, 10, 15, 30

```bash
venv-quafu/Scripts/python scripts/ensembles.py --split time_split --seeds 10 --jobs 4 --bags 25 --subspace --legit 2160 --designs "Q5=5x6 CZ s2 auc equator +corr w2" "Q10=10x3 CZ s2 auc equator +corr w2" "Q15=15x2 CZ s2 auc equator +corr w2" "Q30=30x1 CZ s2 auc equator +corr w2" "Q30nocz=30x1 noCZ s2 auc equator +corr w2" --out runs/scaling_qubits.csv
```

Mong đợi với `--select best` (v2, file đã có): Q5 0,559; Q10 0,640; Q15 0,741; Q30 0,735; Q30nocz 0,757. Chưa chạy lại theo v3.

### 4.3. Đối chứng lượng tử: ZZ feature map

```bash
venv-quafu/Scripts/python scripts/zz_baseline.py --seeds 3 --jobs 3 --valid-jobs 8 --out runs/zz_baseline_v3_s0-2.csv
```

ZZ feature map của Havlíček và cộng sự (Nature 2019) trên 15 qubit, 2 lần lặp có nạp lại dữ liệu. Script chạy cả kernel fidelity và kernel projected, mỗi loại có bản đơn và bản bagging x25, trên cùng các dòng train với mục 4.1.
- **Thời gian:** khoảng 2–3 giờ.
- **Bộ nhớ:** cần khoảng 4 GB cho mỗi seed chạy song song.
- **Bộ đệm:** đặc trưng của valid được lưu ở `runs/cache/`; xóa thư mục này nếu đổi cách mã hóa.
- **Kết quả:** file `--out`; bản thí điểm v3 là `runs/zz_baseline_v3_s0-2.csv` (3 seed).
- **Mong đợi (v3, seed 0–2):** kernel fidelity 0,641 (bagging 0,644); kernel projected 0,681 (bagging 0,669). Độ rộng được chọn luôn là c = 0,25, tức biên dưới của lưới.

### 4.4. Độ nhạy: bỏ dòng trùng lặp

Như mục 4.1, thêm `--dedup`. Với `--select best`, 10 seed (`robust_time_split_2160_w2_dedup.csv`), QSVM sụp ở 3 seed (0,642 ± 0,181). Phát hiện này dẫn tới khóa v3. Với v3, seed 4–7 (`--first-seed 4 --seeds 4`, file `v3_dedup_s4-7.csv`): QSVM 0,749, không còn seed nào sụp.

### 4.5. Kinh tế

```bash
venv-quafu/Scripts/python scripts/economic_eval.py --seeds 10 --select best --out runs/economic_eval_valid_w2.csv
```

Tính số tiền gian lận nằm trong 50/100/200 cảnh báo đầu. Con số và cách đọc nằm trong `reports/kinh-te-qsvm.pdf`.

### 4.6. Kiểm chứng công thức

```bash
venv-qi/Scripts/python scripts/verify_qiskit.py --rows 40
venv-qi/Scripts/python scripts/verify_qiskit.py --rows 20 --no-cz
```

Script dựng từng mạch bằng Qiskit từ `gate_ops` (`scripts/encoding.py`), lấy statevector chính xác, tính 87 kỳ vọng Pauli bằng `Statevector.expectation_value`, rồi so với công thức dạng đóng (`analytic_one_layer` trong `scripts/kernel_lab.py`). Phía Qiskit không gọi tới `kernel_lab`, nên sai ở bên nào cũng lộ ra. Mong đợi: sai lệch lớn nhất khoảng 1e-14 (ngày 18/10: 8,2e-15 với CZ, 5,6e-15 không CZ), và script thoát với mã 0.

Người kiểm chứng độc lập (ví dụ dùng simulator của gói Knights) có thể làm thêm cùng phép so đó với code của mình.

## 4.7. Khung mạch chung của đội (theo template của trưởng nhóm)

`scripts/quantum_kernel_team.py` giữ lớp `QuantumKernel` và hàm `add_zz` trong `quantum_kernel.py` của trưởng nhóm (cú pháp pyquafu). Mọi thiết kế được viết trong cùng lớp này:
- `brickwork_zz`: ý tưởng của trưởng nhóm, 16 qubit, 15 cụm ZZ.
- `locked_design`: mạch đã khóa, 15 qubit; cũng dựng bản 30 qubit đã chạy trên Baihua.
- `knights_ryrz`: mạch RYRZ+CX, 6 qubit.

Các hàm đi kèm:
- `add_basis`: xoay cơ sở trước khi đo.
- `statevector`, `expectations`, `fidelity`: mô phỏng bằng pyquafu.
- `to_qasm`: xuất OpenQASM 2.0, có thể đặt lên qubit vật lý.

Hai script gửi lên chip (`qi_run.py` cho Tuna-17, `sqc_run.py` cho Baihua) lấy mạch của họ đã khóa từ `to_qasm` của khung này. Kiểm tra ngày 18/10:
- **Tuna-17:** 600/600 mạch trùng từng cổng với mạch đã gửi trước đó.
- **Baihua:** 180/180 mạch trùng với văn bản QASM đã gửi. 70 mạch chỉ khác ở chữ số thứ 16 của góc, do đọc lại số từ CSV.

```bash
venv-quafu/Scripts/python scripts/quantum_kernel_team.py      # tự kiểm tra ba thiết kế
```

## 4.8. Kiểm thử tự động

```bash
venv-quafu/Scripts/python -m unittest discover -s tests -v
```

Gồm 16 kiểm thử, chạy khoảng 5 giây:
- Định lý dạng đóng so với statevector, với 3, 5, 8 qubit.
- Mệnh đề 1 (CZ là ZZ với góc cố định).
- Một khối ZZ đo theo Z luôn cho phân bố đều.
- Xuất QASM lên qubit vật lý.
- Quy tắc chọn một sai số chuẩn.
- Mô phỏng brickwork và RYRZ+CX so với khung mạch chung.
- Các kiểm thử cũ của bước đánh giá dự đoán.

## 5. Chuẩn bị mẫu cho chip

Các dòng gửi lên chip được cố định trước, để lượng tử và cổ điển dùng đúng cùng các dòng:

```bash
venv-quafu/Scripts/python scripts/make_eval_samples.py --train-legit 2160
```

Lệnh này tạo `runs/samples/time_split_seed42_v2_legit2160.csv`:
- **Train:** 360 gian lận + 2.160 hợp lệ, theo thứ tự ngẫu nhiên seed 42. Cột `rank` cho biết vị trí, nên tập con nhỏ luôn nằm trong tập lớn.
- **Test:** 75 gian lận + 1.500 hợp lệ có trọng số. Chưa dùng.

Hai file con đã dùng:

```bash
# chỉ phần train (2.520 dòng)
venv-quafu/Scripts/python -c "import pandas as pd; d=pd.read_csv('runs/samples/time_split_seed42_v2_legit2160.csv'); d[d.part=='train'].to_csv('runs/samples/time_split_seed42_train2520.csv', index=False)"
# thí điểm: 20 gian lận + 40 hợp lệ đầu tiên theo rank
venv-quafu/Scripts/python -c "import pandas as pd; d=pd.read_csv('runs/samples/time_split_seed42_v2_legit2160.csv'); d=d[d.part=='train']; pd.concat([d[(d.Class==1)&(d['rank']<20)], d[(d.Class==0)&(d['rank']<40)]]).to_csv('runs/samples/pilot60_v2.csv', index=False)"
```

## 6. Chạy trên Tuna-17 (Quantum Inspire)

### 6.1. Kiểm tra sức khỏe chip trước khi chạy dài

```bash
venv-qi/Scripts/python scripts/qi_health.py --backend Tuna-17
```

Gửi 2 mạch: không làm gì, và lật mọi qubit. Script in tỉ lệ đọc ra 1 của từng qubit vật lý.
- **Bình thường:** đọc sai trạng thái 0 dưới khoảng 5%, đọc đúng trạng thái 1 trên khoảng 90%.
- **Ví dụ bất thường:** ngày 17/10, qubit 0 và 6 chỉ đọc đúng trạng thái 1 ở mức 57% và 16%. Gặp tình trạng như vậy thì chờ chip được hiệu chuẩn lại.

### 6.2. Thí điểm rồi chạy đủ

```bash
# thí điểm 60 mẫu (185 mạch gồm cả kiểm tra bit và hiệu chuẩn, khoảng 30 phút)
venv-qi/Scripts/python scripts/qi_run.py --run tuna17-pilot-<ngày> --qubits 15 --layers ry-rz --angle-scale 2 --order auc --ry-equator --weight-power 2 --samples runs/samples/pilot60_v2.csv --bit-order --readout-cal 50

# đo toàn bộ train (2.520 mẫu, khoảng 7.660 mạch, 15–22 giờ)
venv-qi/Scripts/python scripts/qi_run.py --run tuna17-locked-train-w2 --qubits 15 --layers ry-rz --angle-scale 2 --order auc --ry-equator --weight-power 2 --samples runs/samples/time_split_seed42_train2520.csv --bit-order --readout-cal 50
```

**Cách script làm việc:**
- Lần đầu chạy, script tìm chuỗi 15 qubit trên đồ thị nối của chip. Với Tuna-17 đó là chuỗi 0–1–4–2–5–3–6–9–12–15–16–14–11–7–10.
- Chuỗi và cách mã hóa được ghi vào `runs/qi/<run>/config.json`. Mẫu đã mã hóa ghi vào `samples.csv`.
- **Chạy lại đúng lệnh đó sẽ tiếp tục từ chỗ dừng.** Có `config.json` rồi thì không cần lặp lại các tham số mã hóa.
- Mỗi mẫu là 3 mạch (đo theo X, Y, Z). Thứ tự mẫu được xáo, và cứ 50 mẫu có 2 mạch hiệu chuẩn đọc. Kết quả ghi vào `results.jsonl`.
- Script kiểm tra số CZ sau khi biên dịch để chắc không có SWAP chèn vào.

### 6.3. Đối chiếu chip với lý tưởng

```bash
venv-quafu/Scripts/python scripts/sqc_analyze.py runs/qi/<run>
```

Script in ra:
- Lỗi đọc của từng qubit, tính từ các mạch hiệu chuẩn.
- Với từng loại quan sát (X, Y, Z, XX, YY, ZZ): hệ số tương quan và độ dốc giữa chip và công thức lý tưởng, trước và sau khi hiệu chỉnh lỗi đọc.
- Độ tách lớp của kernel tính trên số đo chip, so với kernel lý tưởng.

Cách đọc:
- **⟨Z⟩ và ⟨ZZ⟩** nên đạt r ≥ 0,98. Lần đo lại 8 mẫu ngày 18/10 cho 0,991 và 0,991.
- **r thấp ở Y và XX là bình thường** khi cột `ideal spread` rất nhỏ (0,05 và 0,01). Các quan sát này gần như không đổi giữa các mẫu, vì đặc trưng ở ô RZ có trọng số nhỏ, nên nhiễu lấn át.
- **⟨X⟩ trên qubit logic q0 luôn lệch**, vì qubit vật lý 0 có lỗi pha cố định. Lỗi này có từ các lần trước và không làm đổi AP.

Riêng các lần đo trên mẫu valid, `scripts/eval_hw_valid.py runs/qi/<run> --spec "<tên SPECS>"` chấm AP bằng số đo chip và so theo cặp với AP lý tưởng.

### 6.4. Mô hình học và chấm hoàn toàn trên số đo chip

Kế hoạch đánh giá được ghi trước trong `runs/locked_design.json`, mục `chip_evaluation_plan` (18/10/2026, 17:55). Ở đó có chỉ số chính, tiêu chí "chip ngang lý tưởng" và cách xử lý khi chip trôi.

```bash
# 1) đo 500 dòng valid (57 gian lận + 443 hợp lệ có trọng số) với đúng cấu hình của lần đo train
mkdir -p runs/qi/tuna17-locked-valid500-w2
cp runs/qi/tuna17-locked-train-w2/config.json runs/qi/tuna17-locked-valid500-w2/
venv-qi/Scripts/python scripts/qi_run.py --run tuna17-locked-valid500-w2 --samples runs/samples/valid500_v1.csv --bit-order --readout-cal 50

# 2) học trên số đo chip của train, chấm trên số đo chip của valid, so với cùng quy trình trên đặc trưng lý tưởng
venv-quafu/Scripts/python scripts/eval_chip_trained.py --train-run runs/qi/tuna17-locked-train-w2 --valid-run runs/qi/tuna17-locked-valid500-w2
```

Bước 1 gồm 1.500 mạch, khoảng 3–4 giờ. Bước 2 in AP có trọng số của từng mô hình và hiệu số chip − lý tưởng kèm khoảng tin cậy bootstrap.

Nếu chưa có `--valid-run`, script vẫn chạy nhưng chỉ để kiểm tra code: mô hình học trên số đo chip sẽ chấm trên đặc trưng lý tưởng của valid. Thử ngày 18/10 với 697 dòng train đã đo: chip 0,738, lý tưởng 0,740, hiệu −0,001 [−0,009; +0,003].

### 6.5. Chạy brickwork ZZ của trưởng nhóm trên Tuna-17 (khi cần)

`qi_run.py` dựng được mạch brickwork ZZ (16 qubit) từ khung chung. Đầu vào tính lại từ các góc đã mã hóa: x = c·(π/2 + arctan(u/s)). Đã kiểm tra trùng với `scripts/lead_brickwork.py`, sai lệch 2×10⁻¹⁶. Cách tạo một lần chạy:

1. Tạo `runs/qi/<tên>/`, chép `config.json` của `tuna17-locked-train-w2` vào.
2. Thêm hai khóa: `"design": "brickwork_zz"` và `"bandwidth": c`. Lấy c đã chọn trong `runs/lead_brickwork_s0-2.csv`.
3. Thay `"chain"` bằng một đường đi 16 qubit trên Tuna-17. Chip có đường đi 17 qubit, ví dụ 1–0–2–4–8–5–3–6–9–12–15–16–14–11–13–10–7; bỏ một đầu và tránh các qubit đang lỗi theo `qi_health.py`.
4. Chạy `qi_run.py --run <tên> --samples <file mẫu> --bit-order --readout-cal 50` như các lần khác.

Script kiểm tra số CZ sau biên dịch: mỗi CX thành đúng một CZ, nên mạch 30 CX phải ra đúng 30 CZ, không có SWAP.

## 7. Chạy trên Baihua (Quafu SQCLab)

```bash
# gửi thí điểm 30 qubit (185 task)
venv-quafu/Scripts/python scripts/sqc_run.py --run baihua30-pilot --qubits 30 --layers ry --order auc --ry-equator --weight-power 2 --samples runs/samples/pilot60_v2.csv --bit-order --readout-cal 30
# lấy kết quả (chạy lại nhiều lần được)
venv-quafu/Scripts/python scripts/sqc_run.py --run baihua30-pilot --fetch
# phân tích khi đủ kết quả
venv-quafu/Scripts/python scripts/sqc_analyze.py runs/sqc/baihua30-pilot
```

**Cách script làm việc:**
- Chuỗi qubit được chọn bằng tìm kiếm chùm, sao cho tích độ trung thực đã hiệu chuẩn của CZ và cổng một qubit là lớn nhất. Số liệu hiệu chuẩn lúc chọn được lưu trong `chip_info.json`.
- Số shot phải là bội của 1024.

**Lưu ý:**
- Server **vẫn biên dịch và đổi chỗ qubit dù gửi `compile=False`**. Khi phân tích, đọc lại mạch đã biên dịch để kiểm tra có SWAP không.
- Hàng đợi Baihua có lúc hơn 9.000 task; thí điểm gửi ngày 18/10 vẫn đang chờ.
- Dongling từ chối mạch 30 qubit, vì cụm qubit đạt ngưỡng độ trung thực có ít hơn 30 qubit.

Kết quả thí điểm `baihua30-pilot` (chạy xong 18/10/2026):
- **Mạch đúng thiết kế:** server dùng đúng 30 qubit đã chọn, 29 CZ đúng các cạnh của chuỗi, không SWAP.
- **Chip so với lý tưởng** (r, chưa hiệu chỉnh lỗi đọc): ⟨Z⟩ 0,962; ⟨ZZ⟩ 0,951; ⟨YY⟩ 0,919; ⟨X⟩ 0,864.
- **Độ tách lớp của kernel:** AUC trên số đo chip 0,949, kernel lý tưởng 0,950.

Kiểm tra mạch server đã biên dịch: trường `qlisp` trong `results.jsonl` liệt kê cổng theo nhãn qubit vật lý `Q<n>`.

## 8. Chấm test (một lần, cần cả đội đồng ý)

**Chưa chạy.** Khi được phép thì làm theo thứ tự:
1. Đo phần test của `time_split_seed42_v2_legit2160.csv` trên Tuna-17: 1.575 mẫu, khoảng 4.725 mạch.
2. Chấm mô hình chốt và các mô hình cổ điển **một lần**.
3. Ghi kết quả kèm thời điểm chấm.

Sau bước này không sửa thiết kế nữa. Lưu ý thêm: theo gói Knights, tập test ULB từng được xem ở Stage 6 của dự án, nên báo cáo không gọi nó là "chưa từng dùng".

## 9. Sự cố thường gặp

| Hiện tượng | Nguyên nhân | Cách xử lý |
|---|---|---|
| HTTP 429 "max 5 batch jobs" trên Quantum Inspire | Đã có 5 lô trong hàng đợi, kể cả lô cũ còn treo | Script tự thử lại; nếu kéo dài, kiểm tra thư mục `jobs/` của các lần chạy khác |
| `ConnectionError` / `RemoteDisconnected` khi gọi Quafu | Server Quafu ngắt kết nối | Chạy lại `--fetch`; kết quả đã lấy không bị mất |
| Tiến trình bị dừng vì thiếu RAM | Chạy nhiều việc mô phỏng song song | Giảm `--jobs`; `zz_baseline.py` tốn nhiều bộ nhớ nhất |
| Mạch hiệu chuẩn đọc lệch hẳn so với lần trước | Chip trôi hoặc đang hỏng | Chạy mục 6.1; nếu chip hỏng, tách các kết quả đo trong thời gian đó ra thư mục riêng (như `degraded_20261017/`) rồi đo lại |
| Lỗi đọc qubit sai trong `pyquafu` (`valid_gates`) | `pyquafu` 0.4.5 đọc sai danh sách cổng | Đã sửa trong `archive/scripts-explore/quafu_submit.py` (đường cũ); với Baihua dùng `sqc_run.py` |

## 9b. Số đo chip trong repo

Số đo thô của mỗi lần chạy chip được lưu nén thành `runs/**/results.jsonl.gz`, vì một file chưa nén vượt giới hạn 100 MB của GitHub. Sau khi clone, giải nén trước khi phân tích:

```bash
venv-quafu/Scripts/python scripts/pack_chip_data.py --unpack
```

Sau mỗi lần chạy chip, nén lại bằng `scripts/pack_chip_data.py` rồi mới commit.

## 10. Bản đồ kết quả

| Đường dẫn | Nội dung |
|---|---|
| `runs/locked_design.json` | Thiết kế đã khóa và lịch sử thay đổi |
| `runs/robust_time_split_2160_w2.{csv,txt}` | Kết quả chính 10 seed (mục 4.1) |
| `runs/scaling_qubits.{csv,txt}` | Thí nghiệm số qubit (mục 4.2) |
| `runs/zz_baseline.csv` | Đối chứng ZZ (mục 4.3) |
| `runs/economic_eval_valid_w2.csv` | Kinh tế (mục 4.5) |
| `runs/qi/<run>/` | Mỗi lần chạy Tuna-17: `config.json`, `samples.csv`, `results.jsonl`, `jobs/` |
| `runs/sqc/<run>/` | Mỗi lần chạy Quafu SQCLab: `config.json`, `chip_info.json`, `tasks.jsonl`, `results.jsonl` |
| `runs/qi/tuna17_health_*.json` | Các lần kiểm tra sức khỏe chip |
| `reports/` | Báo cáo PDF và LaTeX (không nằm trong git) |
