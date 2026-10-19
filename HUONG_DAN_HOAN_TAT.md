# Hướng dẫn hoàn tất: đo nốt, chấm kết quả cuối, chấm test

Tài liệu này dành cho cả đội, để làm tiếp mà không cần hỏi lại. Viết ngày 19/10/2026.

Thứ tự ưu tiên:
1. **Đủ train trên chip.** Là kết quả chính "học trên chip, chấm trên chip".
2. **Chấm chính thức trên valid.**
3. **Cập nhật paper, slide, đẩy dữ liệu lên git.**
4. **Chấm test**, làm cuối cùng, khi đội chốt không thay đổi gì nữa.

Mọi lệnh dưới đây chạy trong PowerShell, đứng ở thư mục gốc của repo. Có hai môi trường Python:
- `venv-qi` cho việc **đo trên chip** (Quantum Inspire);
- `venv-quafu` cho việc **chấm** (chỉ cần CPU, không cần chip hay quota).

## LÀM TỪNG BƯỚC: chip chạy lại, đo đủ toàn bộ train (đọc phần này trước)

Lúc 19/10 18:50: train trên chip có 1.443/2.520 giao dịch đủ 3 mạch (chưa tính bản tạm của thành viên). Paper và slide đang ghi bản 2.097 giao dịch; test mức A đã chấm. Mục tiêu bây giờ: **đủ 2.520 giao dịch train**, chấm lại chính thức, thay số trong paper/slide, rồi chấm test mức B.

Hai máy chia nhau phần 2 tại mạch 2.641:
- **máy thành viên** (Mac, tài khoản của thành viên): mạch 0–2.640, thư mục `runs/qi/tuna17-locked-train-w2-p2`, đang ở 2.005;
- **máy chính** (Windows, tài khoản thứ nhất): mạch 2.641–3.659, chạy tự động (`p2r`), lúc 18:50 ở 385/1.019.

### Bước 1. Máy thành viên: đo tiếp đến khi xong

Mở Terminal, vào thư mục dự án (thư mục có `scripts` và `runs`), chạy **đúng lệnh cũ**:

```bash
cd ~/Downloads/HVTC          # sửa cho đúng chỗ thư mục dự án
venv-qi/bin/python scripts/qi_run.py --run tuna17-locked-train-w2-p2 --range 0:2641 --bit-order --readout-cal 50 --poll 30
```

- Lệnh tự thu các lô đã gửi trước khi chip tắt, rồi đo tiếp. Màn hình hiện `done N/2641`.
- Chip tắt giữa chừng thì màn hình báo `Tuna-17 is offline ... retrying`: cứ để đó, nó tự thử lại.
- **Xong** khi lệnh tự thoát, dòng cuối có `expectations.csv: ...`. Không tắt máy, không cho máy ngủ trong lúc chạy.
- Phải dừng sớm: `Ctrl+C`, rồi vẫn gửi file như bước 2 (máy chính sẽ đo bù phần thiếu).

### Bước 2. Máy thành viên: gửi đúng 1 file

```bash
ls runs/qi/tuna17-locked-train-w2-p2/jobs          # phải trống (không còn file .qpy) nếu đã chạy xong
zip -j ~/Desktop/ket-qua-p2.zip runs/qi/tuna17-locked-train-w2-p2/results.jsonl
```

Gửi `ket-qua-p2.zip` trên Desktop (Zalo, Drive, email), kèm dòng `done N/2641` cuối cùng. File chỉ có số đo và mã job, không có token.

### Bước 3. Máy chính: đặt file vào đúng chỗ

Mở PowerShell **ở thư mục repo** (`D:\Repositories\HVTC`). Chọn một trong hai cách, tùy file nhận được:

```powershell
# a) nhận được file zip, nằm trong Downloads:
Expand-Archive $env:USERPROFILE\Downloads\ket-qua-p2.zip -DestinationPath runs\qi\tuna17-locked-train-w2-p2 -Force

# b) đã giải nén ra results.jsonl ở thư mục repo:
Move-Item results.jsonl runs\qi\tuna17-locked-train-w2-p2\results.jsonl -Force
```

Kết quả phải là file `runs\qi\tuna17-locked-train-w2-p2\results.jsonl` (khoảng 150–200 MB). **Không** đặt vào thư mục `...-p2-tam` (đó là bản tạm, giữ nguyên).

### Bước 4. Máy chính: kiểm tra

```powershell
venv-quafu\Scripts\python scripts\chip_status.py
```

Đọc phần `== train`:
- dòng `tuna17-locked-train-w2-p2`: cột `circuits` phải bằng số `done N` thành viên báo (ví dụ `2641/3660`; mẫu số 3.660 là cả phần 2, bình thường);
- dòng cuối `rows with all three bases, all runs together: X/2520`: số giao dịch train đủ 3 mạch. **Đủ khi X = 2520.**

Nếu X chưa đủ: phần còn thiếu thuộc phía `p2r` (máy chính) và nó đang đo tiếp; không cần làm gì, chỉ chờ.

Cũng trong `chip_status.py`, phần `== redo`: lần **đo lại 50 giao dịch** của một cửa sổ hiệu chuẩn dưới ngưỡng 0,8 (`tuna17-locked-train-w2-redo100`, bổ sung kế hoạch `amendment_drift_window_p2_100`). Máy chính tự đo (153 mạch, khoảng 1 giờ chip). **Đủ khi dòng cuối là `50/50`.** Khi chấm, bản đo lại thay bản cũ của 50 giao dịch đó.

### Bước 5. Chờ máy chính tự làm phần còn lại

Bộ chạy nền (`scripts/ops/keep_p2r.sh`, `scripts/ops/finish_chip.sh`) kiểm tra 5 phút một lần. Khi X = 2520 **và** `redo` đủ 50/50, nó tự:
1. dừng `p2r`;
2. **chấm chính thức** (5–15 phút), ra `runs\eval_chip_trained.csv` và `runs\eval_chip_trained.log`;
3. đo 500 giao dịch test trên chip (khoảng 5 giờ), rồi đóng gói dữ liệu.

Theo dõi:

```powershell
Get-Content runs\ops.log -Tail 5
```

Dòng `evaluation done` nghĩa là đã có kết quả chính thức. Kiểm tra bộ chạy nền còn sống: `Get-CimInstance Win32_Process | ? { $_.CommandLine -like '*scripts/ops/*' }` phải ra ít nhất 2 dòng; nếu không có dòng nào (ví dụ máy đã khởi động lại), chạy lại theo mục 4.

**Không muốn chờ bộ chạy nền**, hoặc nó không chạy: khi X = 2520 và `redo` đủ 50/50, tự chấm bằng tay:

```powershell
New-Item runs\qi\tuna17-locked-train-w2-p2r\STOP -ItemType File      # vòng lặp nền không bật lại p2r nữa
Get-CimInstance Win32_Process -Filter "Name='python.exe'" | ? { $_.CommandLine -like '*tuna17-locked-train-w2-p2r*' } | % { Stop-Process -Id $_.ProcessId -Force }
$env:PYTHONIOENCODING = 'utf-8'
venv-quafu\Scripts\python scripts\eval_chip_trained.py --valid-run runs/qi/tuna17-locked-valid500-w2 > runs\eval_chip_trained.log 2>&1
```

(Lệnh tự dùng các lần chạy train theo thứ tự: phần 1, `redo100`, `p2`, `p2r`. Nếu chạy tay, khi xong thì xóa `runs\qi\tuna17-locked-test500-w2\STOP` và đo test theo mục 8.2.)

### Bước 6. Đọc kết quả chính thức

```powershell
Get-Content runs\eval_chip_trained.log | Select-String -NotMatch warn
```

Từng dòng có nghĩa:

| Dòng | Ý nghĩa | Ví dụ bản 2.097 |
|---|---|---|
| `train rows with all three bases on the chip: X of 2520 (Y fraud)` | số giao dịch train dùng để học; phải là 2520 (360 fraud) | 2097 (297) |
| `valid rows on the chip: 500 of 500 (57 fraud)` | valid dùng để chấm | 500 (57) |
| bảng, cột `ap` | AP có trọng số (chỉ số chính, càng cao càng tốt) | QSVM chip 0,753 |
| cột `ap_lo`, `ap_hi` | khoảng tin cậy 95% của AP | 0,65–0,87 |
| cột `roc_auc`, `caught@50/100/200` | chỉ số phụ: AUC; số gian lận (trên 57) trong 50/100/200 cảnh báo đầu | |
| cột `params` | tham số được chọn (C, gamma) | C=0,1 |
| `QSVM chip - ideal: +a [lo, hi]` | chip trừ lý tưởng. **Đạt tiêu chí** nếu a ≥ −0,02 hoặc khoảng [lo, hi] chứa 0 | +0,025 [−0,062; +0,106] |
| `QSVM chip - logistic / svm_rbf / random_forest: ...` | QSVM chip trừ từng mô hình cổ điển. Khoảng chứa 0 = **ngang, không khác biệt có ý nghĩa thống kê** | −0,011 [−0,064; +0,030] |

Ghi một dòng vào `NHAT_KY.md` (chạy `date` để lấy giờ thật): số dòng train, AP từng mô hình, các hiệu, đạt hay không. Báo nguyên trạng, kể cả khi kém hơn bản 2.097.

### Bước 7. Thay số trong paper và slide

Theo mục 7 (bảng liệt kê đúng từng câu, tìm bằng chữ `2.097` và `0,753`). Thay mọi số bằng số ở bước 6. Thêm câu "bản tạm trên 2.097 giao dịch cho AP 0,753" vào đoạn "Kết quả (19/10)" để không mất dấu bản cũ. Biên dịch (mục 7, cuối), mở PDF xem lại các trang đã sửa.

### Bước 8. Chấm test mức B (khi test đủ 500/500)

Bộ chạy nền tự đo test sau bước 5. Kiểm tra bằng `chip_status.py`, phần `== test`, dòng cuối phải là `500/500`. Khi đủ:

```powershell
venv-quafu\Scripts\python scripts\eval_chip_trained.py --part test --valid-run runs/qi/tuna17-locked-test500-w2 --out runs/test/chip_trained_test.csv > runs\test\level_b.log 2>&1
Get-Content runs\test\level_b.log | Select-String -NotMatch warn
```

Đọc như bước 6 (gian lận trên test là 75 thay vì 57). Chỉ chạy **một lần**, sau khi train đã đủ 2.520 (theo `test_plan.amendment_chip_outage`). Thêm kết quả vào Bảng `tab:test` của paper và trang "Tập test" của slide (dòng "QSVM, học và chấm trên chip, 500 giao dịch test"), kèm một câu ở tóm tắt.

### Bước 9. Lưu lên git

```powershell
venv-quafu\Scripts\python scripts\pack_chip_data.py
git add runs/qi/*/results.jsonl.gz runs/eval_chip_trained.csv runs/test NHAT_KY.md README.md reports/paper/paper.tex reports/paper/paper.pdf reports/slides/slides.tex reports/slides/slides.pdf
git commit -m "Full train on the chip: final chip-trained result"
git push hw hw-main:main
```

Không dùng `git add runs` hay `git add .`: sẽ kéo theo các file tạm (`STOP`, `expectations.csv`, `*.err`). Sửa luôn bảng "Đang làm" trong `README.md` cho khớp.

## Quy trình tóm tắt (làm theo thứ tự)

| # | Việc | Ai làm | Mục |
|---|---|---|---|
| 1 | Máy thành viên chạy `--range 0:2641` đến khi lệnh tự thoát, rồi gửi `ket-qua-p2.zip` | thành viên | 2 |
| 2 | Giải nén file đó vào máy chính | bạn | 3 |
| 3 | Chờ bộ chạy nền: tự dừng `p2r`, **tự chấm chính thức**, rồi tự đo test. Theo dõi `runs\ops.log` | tự động | 2, 3 |
| 4 | Đọc `runs\eval_chip_trained.log`, kiểm tra tiêu chí đạt | bạn | 5 |
| 5 | Thay số tạm trong paper và slide (12 chỗ), biên dịch PDF | bạn | 7 |
| 6 | Đóng gói dữ liệu chip, commit, push | bạn | 6 |
| 7 | Đội chốt: khai báo AI và vai trò, thời điểm chấm test | cả đội | |
| 8 | Chấm test: mức A **đã xong** (19/10 17:44); mức B khi `chip_status.py` báo test đủ 500/500 | bạn | 8 |
| 9 | Đưa kết quả test vào paper và slide, commit, push | bạn | 7, 6 |

Nếu chip ngừng (`OFFLINE`, `CALIBRATING`) thì cứ để các lệnh chạy: các lô đã gửi nằm trong hàng đợi trên server và chạy tiếp khi chip lên lại. Nếu máy chính khởi động lại, chạy lại bộ chạy nền (mục 4).

## 0. Xem tình trạng dữ liệu (làm bất cứ lúc nào)

```powershell
venv-quafu\Scripts\python scripts\chip_status.py
```

Ví dụ kết quả:

```
== train
                       run  circuits rows_full  batches_waiting
    tuna17-locked-train-w2 4006/4006 1317/1317                0
 tuna17-locked-train-w2-p2    0/3660    0/1203                0
tuna17-locked-train-w2-p2r   85/3660   27/1203                5
rows with all three bases, all runs together: 1344/2520 (fraud 191/360)
```

| Cột | Ý nghĩa |
|---|---|
| `circuits` | số mạch đã có kết quả / số mạch của lần chạy (3 mạch X, Y, Z cho mỗi giao dịch, cộng mạch hiệu chuẩn và mạch kiểm tra thứ tự bit) |
| `rows_full` | số giao dịch **đủ cả 3 mạch**. Chỉ những giao dịch này được dùng khi chấm |
| `batches_waiting` | số lô đã gửi nhưng chưa thu về (file `jobs\*.qpy`). Chỉ **tài khoản đã gửi** mới thu được, bằng cách chạy lại đúng lệnh đo trên đúng máy đó |
| dòng cuối | gộp mọi lần chạy của phần đó, đã bỏ giao dịch trùng: **đây là con số quan trọng** |

Các phần cần đủ: **train 2.520 giao dịch** (360 gian lận), **valid 500** (đã đủ), **test 500** (75 gian lận).

## 1. Các lần chạy trên chip

| Thư mục `runs\qi\...` | Nội dung | Tài khoản | Tình trạng lúc 16:45 ngày 19/10 |
|---|---|---|---|
| `tuna17-locked-train-w2` | train phần 1, 1.317 giao dịch | máy chính | **xong** |
| `tuna17-locked-train-w2-p2` | train phần 2, mạch 0–2.640 (`--range 0:2641`), đo từ đầu | thành viên đo song song | đang chạy trên máy bạn ấy, tự dừng khi xong phần mình |
| `tuna17-locked-train-w2-p2r` | cùng phần 2, mạch 2.641–3.659 (`--range 2641:3660`), đo **từ cuối lên** (`--reverse`) | máy chính | đang chạy, tự dừng khi xong phần mình |
| `tuna17-locked-valid500-w2` | 500 giao dịch valid | máy chính | **xong** |
| `tuna17-locked-test500-w2` | 500 giao dịch test (chỉ đo, chưa chấm) | máy chính | **tạm dừng** (có file `STOP`); bộ chạy nền tự đo tiếp khi train đủ (mục 2) |

Ba lần chạy đầu cùng một bộ mạch và cùng config. Khi chấm, script ghép chúng lại: mỗi lần chạy dùng mạch hiệu chuẩn của chính nó, và giao dịch đo trùng chỉ lấy một bản (theo thứ tự phần 1 → p2 → p2r).

## 2. Tự động trên máy chính (từ 19/10 15:33)

Máy chính chạy hai vòng lặp nền, mã nằm trong repo: `scripts/ops/keep_p2r.sh` (giữ `p2r` chạy) và `scripts/ops/finish_chip.sh` (tự hoàn tất). Nhật ký chung: `runs\ops.log`. Bộ này **không cần ai trông**:

1. Đợi đến khi **mọi giao dịch train** có đủ 3 mạch trong ít nhất một lần chạy. Nó kiểm tra 5 phút một lần bằng `chip_status.py --missing train`.
2. Khi đủ:
   - dừng `p2r` đúng cách (đặt file `STOP`, thu hết lô đang chờ);
   - **tự chạy phép chấm chính thức** trên valid, ra `runs\eval_chip_trained.csv` và `runs\eval_chip_trained.log`.
3. Sau đó **đo nốt 500 giao dịch test** trên chip (chỉ đo, không chấm), rồi đóng gói dữ liệu chip.

`p2r` chỉ đo phần của mình (mạch 2.641 trở đi) rồi tự dừng. Khi file của bạn ấy đã được giải nén vào máy chính, `p2r` bỏ giới hạn đó và đo bù mọi chỗ còn thiếu (nếu bạn ấy dừng sớm), cho đến khi bộ chạy nền thấy train đã kín. **Chỉ giải nén file cuối cùng** của bạn ấy, không giải nén bản sao lưu giữa chừng, nếu không `p2r` sẽ đo trùng phần bạn ấy đang đo.

**Không tắt máy chính, không cho máy ngủ.** Nếu máy khởi động lại, bộ chạy nền mất; khi đó làm tay theo mục 4–8.

**Máy thành viên:** từ 19/10 16:01, chạy với `--range 0:2641` và **tự thoát** khi xong phần mình (xem đầu `runs\qi\tuna17-locked-train-w2-p2\README.md`). Nếu phải dừng sớm:
- bấm `Ctrl+C`, chạy lệnh thu nốt, chờ tự thoát (15–30 phút):
  ```bash
  venv-qi/bin/python scripts/qi_run.py --run tuna17-locked-train-w2-p2 --range 0:2641 --bit-order --readout-cal 50 --poll 30 --submit-for 0
  ```
  (máy thành viên là macOS; trên Windows thay `venv-qi/bin/python` bằng `venv-qi\Scripts\python`)
- Sau đó nén và gửi `results.jsonl`, theo Bước 5 trong `runs\qi\tuna17-locked-train-w2-p2\README.md`.
- **Gửi càng sớm càng tốt**, vì bộ chạy nền chỉ biết phần của bạn ấy sau khi file được giải nén vào máy chính (mục 3).

## 3. Nhận file của thành viên (việc tay duy nhất)

```powershell
Expand-Archive ket-qua-p2.zip -DestinationPath runs\qi\tuna17-locked-train-w2-p2 -Force
venv-quafu\Scripts\python scripts\chip_status.py
```

Kiểm tra: dòng `tuna17-locked-train-w2-p2` có số mạch khớp với dòng `done N/2641` cuối cùng bạn ấy báo, và dòng tổng của train tăng lên. **Không sửa tay** file `results.jsonl`.

Giải nén xong là đủ. Trong vòng 5 phút bộ chạy nền sẽ thấy, và nếu phần 2 đã kín thì nó tự dừng `p2r` rồi chấm. Theo dõi:

```powershell
Get-Content runs\ops.log -Tail 5
```

Dòng `evaluation done` nghĩa là đã có kết quả chính thức: đọc `runs\eval_chip_trained.log` theo mục 5.

**Hai lần đo chồng lên nhau không sao.** Nếu một giao dịch có đủ 3 mạch ở cả hai lần chạy, phép chấm lấy bản của lần chạy đứng trước (phần 1 → p2 → p2r). Mỗi bản dùng mạch hiệu chuẩn của chính lần chạy đó, nên bản nào cũng đúng; chỉ cần chọn một bản cố định để không đếm hai lần. Một giao dịch ở chỗ hai bên gặp nhau có thể bị chia, ví dụ p2 có mạch X còn p2r có Y và Z. Giao dịch đó chưa được tính là đủ, và `p2r` sẽ tiếp tục đến khi đo đủ cả 3 mạch của nó.

**Thành viên không chạy tiếp được** (chỉ có bản tạm): chép bản tạm sang chỗ của bản cuối. Bộ chạy nền sẽ thấy file, bỏ giới hạn `--range` của `p2r`, và `p2r` đo nốt mọi giao dịch còn thiếu bằng tài khoản thứ nhất:

```powershell
Copy-Item runs\qi\tuna17-locked-train-w2-p2-tam\results.jsonl runs\qi\tuna17-locked-train-w2-p2\results.jsonl
venv-quafu\Scripts\python scripts\chip_status.py
```

Không làm việc này nếu thành viên vẫn sẽ gửi bản cuối: khi bản cuối về, giải nén đè lên là được (bản cuối chứa toàn bộ bản tạm).

## 4. Làm tay, khi bộ chạy nền không còn (máy khởi động lại) hoặc cần thêm tài khoản

**Chạy lại bộ chạy nền sau khi khởi động lại máy** (PowerShell, ở thư mục repo). Nó tiếp tục đúng chỗ dừng, vì mọi trạng thái nằm trong các file kết quả:
```powershell
foreach ($f in 'keep_p2r.sh','finish_chip.sh') { Start-Process -WindowStyle Hidden -FilePath "C:\Program Files\Git\usr\bin\bash.exe" -ArgumentList '-l',"D:/Repositories/HVTC/scripts/ops/$f" }
Get-Content runs\ops.log -Tail 3
```
Kiểm tra đang chạy: `Get-CimInstance Win32_Process | ? { $_.CommandLine -like '*scripts/ops/*' }` phải ra 2 dòng. Đừng chạy lệnh trên hai lần (sẽ có hai bản).

Làm hoàn toàn bằng tay (không dùng bộ chạy nền):

- **Máy chính** (cùng tài khoản đã chạy `p2r`): xóa file `STOP` rồi chạy lại đúng lệnh, nó tiếp tục từ chỗ dừng:
  ```powershell
  Remove-Item runs\qi\tuna17-locked-train-w2-p2r\STOP
  venv-qi\Scripts\python scripts\qi_run.py --run tuna17-locked-train-w2-p2r --reverse --bit-order --readout-cal 50 --poll 30
  ```
- **Thành viên khác trong đội, tài khoản của chính họ:** dùng một thư mục chạy **mới**, vì lô của tài khoản này không thu được bằng tài khoản khác:
  ```powershell
  New-Item runs\qi\tuna17-locked-train-w2-p3 -ItemType Directory
  Copy-Item runs\qi\tuna17-locked-train-w2-p2\config.json, runs\qi\tuna17-locked-train-w2-p2\samples.csv runs\qi\tuna17-locked-train-w2-p3\
  venv-qi\Scripts\python scripts\qi_run.py --run tuna17-locked-train-w2-p3 --bit-order --readout-cal 50 --poll 30
  ```
  Khi chấm, thêm `runs/qi/tuna17-locked-train-w2-p3` vào cuối `--train-run` (xem mục 5). Giao dịch trùng không sao.

**Quy tắc tài khoản:**
- Mỗi người tự đăng nhập (`venv-qi\Scripts\qi login`) bằng tài khoản của mình.
- **Không gửi token hay mật khẩu cho ai.**
- Chỉ thành viên trong đội chạy.

**Nếu chip không đo tiếp được mà vẫn chưa đủ 2.520:** kế hoạch đã ghi sẵn là "giao dịch thiếu bị bỏ và được đếm". Chấm trên số giao dịch đã đo, và ghi rõ con số đó (ví dụ "2.310/2.520 giao dịch, 330/360 gian lận") trong paper.

## 5. Chấm chính thức: học trên chip, chấm trên chip (valid)

```powershell
venv-quafu\Scripts\python scripts\eval_chip_trained.py --valid-run runs/qi/tuna17-locked-valid500-w2
```

Mặc định script đọc cả ba lần chạy train (phần 1, p2, p2r), mất khoảng 5–15 phút. Nếu có thêm `p3`:

```powershell
venv-quafu\Scripts\python scripts\eval_chip_trained.py --valid-run runs/qi/tuna17-locked-valid500-w2 --train-run runs/qi/tuna17-locked-train-w2 runs/qi/tuna17-locked-train-w2-p2 runs/qi/tuna17-locked-train-w2-p2r runs/qi/tuna17-locked-train-w2-p3
```

Kết quả in ra màn hình và lưu ở `runs\eval_chip_trained.csv`. Bản tạm ngày 19/10 (1.313 giao dịch train) ra như sau:

```
        model               params  label       ap  roc_auc  caught@50  caught@100  caught@200    ap_lo    ap_hi
    QSVM chip gamma_rel=0.25 C=0.1 result 0.764825 0.957586       43.0        43.0        44.0 0.660409 0.867549
   QSVM ideal gamma_rel=0.25 C=0.1 result 0.764568 0.953408       43.0        43.0        44.0 0.660328 0.867426
...
QSVM chip - ideal, weighted AP: +0.000 [-0.000, +0.001] (paired bootstrap, 2,000)
```

| Cột / dòng | Đọc thế nào |
|---|---|
| `QSVM chip` | QSVM học trên đặc trưng đo từ chip, chấm valid cũng đo từ chip |
| `QSVM ideal` | đúng quy trình đó trên đặc trưng mô phỏng không nhiễu của cùng các giao dịch: mốc so sánh |
| `random_forest`, `logistic`, `svm_rbf` | mô hình cổ điển học trên cùng các giao dịch train |
| `params` | tham số chọn bằng quy tắc 1-SE trên các fold theo thời gian |
| `ap` | average precision có trọng số trên valid: **chỉ số chính** |
| `roc_auc` | phụ |
| `caught@N` | số vụ gian lận (trên 57) nằm trong N giao dịch có điểm cao nhất |
| `ap_lo`, `ap_hi` | khoảng tin cậy 95% của AP. Rộng vì valid chỉ có 57 gian lận |
| dòng cuối | chênh lệch AP giữa chip và lý tưởng, kèm khoảng tin cậy |

**Tiêu chí đạt** (ghi trước trong `runs/locked_design.json`): AP chip ≥ AP lý tưởng − 0,02, **hoặc** khoảng tin cậy của hiệu số chứa 0. So sánh giữa các mô hình chỉ có ý nghĩa khi khoảng tin cậy không chồng nhau.

Sau khi chấm, ghi một dòng vào `NHAT_KY.md`. Lấy giờ thật bằng lệnh `Get-Date -Format "dd/MM HH:mm"`, không ước lượng.

## 6. Lưu dữ liệu chip lên git

File `results.jsonl` quá lớn nên git chỉ giữ bản nén `.gz`:

```powershell
venv-quafu\Scripts\python scripts\pack_chip_data.py
git add runs/qi/*/results.jsonl.gz runs/eval_chip_trained.csv runs/test NHAT_KY.md
git commit -m "Chip data and final chip-trained result"
git push hw hw-main:main
```

Sau khi clone mới, chạy `venv-quafu\Scripts\python scripts\pack_chip_data.py --unpack` để giải nén lại.

## 7. Cập nhật paper và slide

**Paper và slide hiện ghi bản 2.097 giao dịch** (19/10 17:23): phần 1 + bản tạm phần 2 của thành viên (2.005 mạch, thư mục riêng `runs\qi\tuna17-locked-train-w2-p2-tam`) + p2r, đo trước khi mọi chip của Quantum Inspire ngừng. Số đang ghi: train **2.097/2.520** (297/360 gian lận); AP chip **0,753**, lý tưởng **0,723**, hiệu **+0,025 [−0,062; +0,106]**; không hiệu chỉnh đọc 0,752; logistic và SVM-RBF 0,777, RF 0,733; QSVM chip trừ logistic −0,011 [−0,064; +0,030], trừ SVM-RBF −0,011 [−0,064; +0,032], trừ RF +0,008 [−0,062; +0,064]. Nguồn: `runs\eval_chip_trained_interim_p2tam.csv`, `runs\eval_chip_trained_interim_p2tam_raw.csv`.

**Nếu chip không hoạt động lại trước hạn nộp:** giữ nguyên, đây là kết quả nộp.

**Nếu chip hoạt động lại và có kết quả chính thức** (`runs\eval_chip_trained.csv`, mục 5), sửa đúng các chỗ sau. Tìm nhanh bằng cách tìm `2.097` và `0,753` trong hai file:

**`reports/paper/paper.tex`**

| Chỗ (tìm theo đoạn chữ) | Sửa |
|---|---|
| Tóm tắt: "Tuna-17 (2.097 giao dịch train và 500 giao dịch valid đo trên chip), QSVM đạt AP 0,753, ngang..." | số dòng train, AP từng mô hình |
| Bảng `tab:compare`, dòng "Chip so với mô phỏng": "AP valid 0,753 so với 0,723 lý tưởng (2.097 giao dịch train..." | như trên |
| Đoạn "Nhận xét" ngay sau bảng đó: "(AP 0,753, ngang mô hình cổ điển..." | như trên |
| Bảng `tab:chippred`, dòng "Tuna-17, học và chấm hoàn toàn trên chip": "đo được 2.097 dòng train (297 gian lận) trước khi chip ngừng" | thay số; nếu đủ 2.520 thì bỏ "trước khi chip ngừng" |
| Đoạn "\paragraph{Kết quả (19/10).}" | thay mọi số (số dòng train và số gian lận lấy từ dòng `train rows with all three bases` mà script in ra; các hiệu lấy từ các dòng `QSVM chip - ...`); câu về $C$ chỉ giữ nếu hai bản vẫn chọn $C$ khác nhau (cột `params`); câu "chip ngừng hoạt động" sửa theo thực tế |
| Mục Giới hạn: "Học và chấm hoàn toàn trên chip dùng 2.097/2.520 dòng train..." | thay số, hoặc bỏ ý này nếu đủ 2.520; giữ ý "valid chỉ có 57 gian lận" |
| Kết luận: "QSVM ngang các mô hình cổ điển (AP 0,753 so với 0,733--0,777..." | thay số |
| Mục Tái lập: "Tuna-17: 9.182 mạch dùng được" | tổng mới (xem dòng cuối bảng slide) |

**`reports/slides/slides.tex`**

| Chỗ | Sửa |
|---|---|
| Trang "Chạy trên chip thật": "(2.097 train, 500 valid): AP 0,753, ngang cổ điển (0,733--0,777)" | thay số |
| Trang so sánh với Arora, dòng "Lên chip": "AP 0,753, lý tưởng 0,723 (2.097 train, 500 valid)" | như trên |
| Trang kết luận: "ngang cổ điển trong khoảng sai số (AP 0,753 so với 0,733--0,777)" | thay số |
| Trang kết luận, dòng "Tiếp theo": "đo nốt 423 giao dịch train..." | bỏ ý này nếu đã đủ |
| Các chỗ ghi "9.182 mạch" (5 chỗ, cả trang bìa) | tổng số dòng của mọi `runs\qi\tuna17-*\results.jsonl` (không tính thư mục `degraded_*`, và không tính `-p2-tam` nếu đã có bản cuối `-p2`, vì hai bản trùng nhau) |

**Khi có kết quả test** (mục 8):
- **Paper:** thêm một tiểu mục "Tập test" ngay sau tiểu mục "Dự đoán từ số đo chip", gồm một bảng giống bảng kết quả chính (AP trung bình ± độ lệch chuẩn của từng mô hình, khoảng tin cậy hiệu với QSVM, số tiền ở 100 cảnh báo đầu), và dòng mức B nếu có. Ghi rõ "kế hoạch ghi trước, chấm một lần", kèm commit `a9804c9`.
- **Slide:** thêm một trang ngay sau trang "Kết quả AP".
- **Tóm tắt và kết luận:** thêm một câu về test.
- **Báo cáo nguyên trạng**, kể cả khi QSVM kém hơn.

Biên dịch (chạy 2 lần để cập nhật tham chiếu):

```powershell
cd reports\paper; pdflatex -interaction=nonstopmode paper.tex; pdflatex -interaction=nonstopmode paper.tex; cd ..\..
cd reports\slides; pdflatex -interaction=nonstopmode slides.tex; pdflatex -interaction=nonstopmode slides.tex; cd ..\..
```

Đóng file PDF đang mở trước khi biên dịch, nếu không sẽ báo lỗi ghi file.

## 8. Chấm test (chỉ một lần, cuối cùng, khi cả đội đồng ý)

**Tình trạng 19/10 17:44:** mức A **đã chấm** (`runs\test\level_a_*.csv`, mục `sec:test` trong paper, trang "Tập test" trong slide); không chạy lại, vì mức A không dùng số đo chip. Mức B chờ chip (test mới đo 14/500), theo `test_plan.amendment_chip_outage`. Khi chip đo đủ test, chạy lệnh mức B bên dưới rồi thêm một dòng vào Bảng `tab:test` và trang "Tập test".

Kế hoạch đã ghi trước: `test_plan` trong `runs/locked_design.json`, commit `a9804c9` ngày 19/10 14:17. **Không sửa mô hình, mã hóa hay quy tắc chọn sau kế hoạch này.** Kết quả báo cáo nguyên trạng, kể cả khi QSVM kém hơn.

### 8.1. Mức A: mô phỏng trên toàn bộ test.csv (không cần chip)

```powershell
venv-quafu\Scripts\python scripts\eval_test.py --jobs 3
```

Mất khoảng 30 phút. Script tự từ chối chạy lần hai; muốn chạy lại phải ghi lý do bằng `--rerun "lý do"`, và lý do được lưu vào `runs\test\RERUNS.md`.

| File | Nội dung |
|---|---|
| `runs\test\level_a_s0-9.csv` | mỗi dòng là một seed × một mô hình: `ap`, `auc`, và các chỉ số ở N = 50 và 100 cảnh báo (`precision@N`, `recall@N`, `f1@N`, `false_alarm_rate@N`, `tp/fp/fn/tn@N`) |
| `runs\test\level_a_money.csv` | `caught_count@N`, `caught_amount@N` (số tiền gian lận trong N cảnh báo đầu), `share@N` (phần trăm trên tổng tiền gian lận) |
| `runs\test\level_a_ci.csv` | hiệu AP (mô hình − QSVM) và khoảng tin cậy 95%. Nếu khoảng chứa 0 thì không phân biệt được hai mô hình |

Màn hình in sẵn bảng trung bình theo seed. Trong paper, báo trung bình ± độ lệch chuẩn của AP, giống bảng valid.

### 8.2. Mức B: học trên chip, chấm 500 giao dịch test đo trên chip

**Cần:** train đã chốt (mục 4–5), và đủ 500/500 giao dịch test trong `chip_status.py`. Bình thường bộ chạy nền (mục 2) tự đo xong test; chỉ làm tay phần đo dưới đây khi bộ chạy nền không còn.

Đo nốt test:
- **Máy chính:** xóa file `STOP`, chạy lại; watchdog sẽ không tự chạy lại sau khi tắt máy:
  ```powershell
  Remove-Item runs\qi\tuna17-locked-test500-w2\STOP
  venv-qi\Scripts\python scripts\qi_run.py --run tuna17-locked-test500-w2 --samples runs/samples/test500_v1.csv --bit-order --readout-cal 50 --poll 30
  ```
- **Tài khoản thành viên khác:** dùng thư mục mới, đo từ cuối lên:
  ```powershell
  New-Item runs\qi\tuna17-locked-test500-w2-b -ItemType Directory
  Copy-Item runs\qi\tuna17-locked-test500-w2\config.json, runs\qi\tuna17-locked-test500-w2\samples.csv runs\qi\tuna17-locked-test500-w2-b\
  venv-qi\Scripts\python scripts\qi_run.py --run tuna17-locked-test500-w2-b --reverse --bit-order --readout-cal 50 --poll 30
  ```

Một tài khoản mất khoảng 5 giờ cho 1.521 mạch; hai tài khoản chạy hai đầu mất khoảng 2,5 giờ.

Chấm:

```powershell
venv-quafu\Scripts\python scripts\eval_chip_trained.py --part test --valid-run runs/qi/tuna17-locked-test500-w2 runs/qi/tuna17-locked-test500-w2-b --out runs/test/chip_trained_test.csv
```

Bỏ `runs/qi/tuna17-locked-test500-w2-b` nếu không có thư mục đó. Đọc kết quả như mục 5, với các thay đổi:
- `caught@N` tính trên 75 vụ gian lận;
- trọng số của giao dịch bình thường là 56.887/425;
- tiêu chí đạt giống valid.

Nếu không đo đủ 500 giao dịch test, **không chấm mức B**. Chỉ báo mức A, kèm ghi chú "mức B chưa hoàn tất: đo được X/500 giao dịch".

## 9. Cách đọc dữ liệu chip

Mỗi thư mục `runs\qi\<lần chạy>\` có:

| File | Nội dung |
|---|---|
| `config.json` | chip, chuỗi qubit vật lý (`chain`: qubit logic k nằm trên qubit vật lý `chain[k]`), mã hóa, số shot (4.096) |
| `samples.csv` | mỗi giao dịch: `record_id`, `part`, `Class` (1 = gian lận), `weight`, và 30 góc quay `theta_0..theta_29` đã mã hóa |
| `results.jsonl` | mỗi dòng là một mạch đã chạy xong (định dạng bên dưới) |
| `results.jsonl.gz` | bản nén để lưu trong git |
| `jobs\*.qpy` | lô đã gửi, chưa thu về |
| `expectations.csv` | ghi mỗi khi lệnh đo kết thúc, kể cả khi dừng giữa chừng: giá trị kỳ vọng thô (chưa hiệu chỉnh lỗi đọc) `X_k`, `Y_k`, `Z_k` của các giao dịch đã đủ 3 mạch. Script chấm không dùng file này mà đọc thẳng `results.jsonl` |
| `run.log` | nhật ký của lệnh đo |

Một dòng `results.jsonl`:

```json
{"key": "101510|X", "record_id": "101510", "basis": "X", "ok": true,
 "counts": {"000000000000000": 331, "000000000000001": 2048, ...}, "batch_job_id": 873047, ...}
```

| Trường | Ý nghĩa |
|---|---|
| `key` | `record_id|basis`; mạch hiệu chuẩn có dạng `cal0_50|Z` (mọi qubit ở 0) và `cal1_50|Z` (mọi qubit ở 1); `bit_order|Z` là mạch kiểm tra thứ tự bit |
| `basis` | trục đo: X, Y hoặc Z; đo X/Y bằng cách xoay trước khi đo |
| `counts` | số lần (trên 4.096 shot) ra mỗi chuỗi bit. **Ký tự thứ k tính từ phải sang là qubit logic k** |
| `batch_job_id` | mã lô trên Quantum Inspire. Tra được trên trang web bằng tài khoản đã chạy, nên mọi con số đều kiểm chứng được |

Từ `counts` ra đặc trưng (`chip_features` trong `scripts/eval_hw_valid.py`):
- **Một qubit:** ⟨P_k⟩ = P(bit k = 0) − P(bit k = 1).
- **Cặp qubit kề nhau:** ⟨P_k P_k+1⟩ = P(00) − P(01) − P(10) + P(11).
- Mỗi trục có 15 giá trị một qubit và 14 giá trị cặp, nhân 3 trục ra **87 đặc trưng** cho mỗi giao dịch.
- **Hiệu chỉnh lỗi đọc:** từ các mạch `cal0`/`cal1`, script dựng ma trận lỗi đọc 2×2 cho từng qubit (4×4 cho cặp) rồi nhân nghịch đảo. Thêm `--raw` vào `eval_chip_trained.py` để xem kết quả không hiệu chỉnh.

Đọc nhanh bằng Python:

```python
import json, pandas as pd
rows = [json.loads(l) for l in open(r"runs\qi\tuna17-locked-valid500-w2\results.jsonl", encoding="utf-8")]
r = next(x for x in rows if x["basis"] == "Z" and not x["key"].startswith(("cal", "bit")))
shots = sum(r["counts"].values())
z0 = sum(c * (1 if b[-1] == "0" else -1) for b, c in r["counts"].items()) / shots   # <Z> của qubit logic 0
print(r["key"], shots, round(z0, 3))
```

## 10. Khi có sự cố

| Tình huống | Cách xử lý |
|---|---|
| Lệnh đo bị dừng (mất mạng, tắt máy) | chạy lại đúng lệnh trên đúng máy; script đọc lại kết quả và lô đang chờ, không gửi trùng |
| Log toàn `ApiException: (429)` | bình thường: hàng đợi của tài khoản đã đủ 5 lô, script tự thử lại |
| Tài khoản chạy chậm bất thường | có thể có lô rỗng bị kẹt; từ ngày 19/10, `qi_run.py` tự dọn lô rỗng kẹt quá 10 phút khi khởi động |
| `chip_status.py` báo `batches_waiting` > 0 sau khi đã dừng | chạy lệnh đo với `--submit-for 0` trên **đúng máy và tài khoản đó** để thu về |
| Biên dịch LaTeX lỗi "permission denied" | đóng file PDF đang mở rồi biên dịch lại |
