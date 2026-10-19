# Hướng dẫn đo phần 2 trên Tuna-17 (dành cho thành viên đo song song)

> **Cập nhật 19/10 16:01: điểm cắt cố định, chạy tự dừng.** Máy bạn đo các mạch **0 đến 2.640**; máy của đội đo phần còn lại từ cuối lên. Làm một lần:
> 1. Bấm `Ctrl+C` để dừng lệnh đang chạy.
> 2. Lấy code mới: `git pull`
> 3. Chạy lại với `--range 0:2641` (không còn `--submit-for`):
>    - Windows: `venv-qi\Scripts\python scripts\qi_run.py --run tuna17-locked-train-w2-p2 --range 0:2641 --bit-order --readout-cal 50 --poll 30`
>    - macOS: `venv-qi/bin/python scripts/qi_run.py --run tuna17-locked-train-w2-p2 --range 0:2641 --bit-order --readout-cal 50 --poll 30`
>
> Màn hình sẽ hiện `done N/2641`. Script đọc lại kết quả và các lô đang chờ, không đo trùng, và **tự thoát** khi đủ 2.641 mạch (dòng `expectations.csv: ...`). Sau đó làm Bước 5 (nén và gửi file). Nếu phải dừng sớm: `Ctrl+C`, chạy lệnh trên thêm `--submit-for 0` để thu nốt, rồi gửi file; phần thiếu máy của đội sẽ đo bù.

Cảm ơn bạn đã giúp đội đo song song. Bạn sẽ chạy **đúng mạch đội đang chạy**, trên **chip Tuna-17**, bằng **tài khoản Quantum Inspire của chính bạn**, cho 1.203 giao dịch train chưa được đo (3.660 mạch kể cả mạch hiệu chuẩn). Bạn đo được bao nhiêu thì gửi lại bấy nhiêu; phần còn lại, tài khoản của đội đo nốt sau.

**Quy tắc quan trọng:**
- Đăng nhập **bằng tài khoản của chính bạn** và tự bấm chạy. Điều khoản Quantum Inspire quy định tài khoản là của riêng từng người, không chia sẻ. **Không gửi token hay mật khẩu cho ai**, kể cả cho đội.
- Không sửa `config.json` và `samples.csv` trong thư mục này. Chúng quyết định mạch, chuỗi qubit và mã hóa; sửa là số liệu không ghép được.
- Chỉ chạy trên **một máy** tại một thời điểm.
- Không cần tải bộ dữ liệu ULB: góc quay của từng giao dịch đã có sẵn trong `samples.csv`.

## Thời gian

| Bước | Thời gian |
|---|---|
| Cài đặt (lần đầu) | khoảng 15–20 phút |
| Gửi mạch (`--submit-for 6.5`) | 6,5 giờ |
| Chờ các lô cuối trong hàng đợi chạy xong | thường dưới 30 phút |
| **Tổng** | **khoảng 7–7,5 giờ**, nằm gọn trong 8 giờ máy bạn chạy được |

Nếu máy bạn còn ít thời gian hơn, giảm số giờ ở `--submit-for` (ví dụ còn 5 giờ thì dùng `--submit-for 4`). Luôn chừa ít nhất 45 phút cho bước chờ các lô cuối.

## Bước 0. Chuẩn bị máy

1. **Python 3.12.** Tải từ https://www.python.org/downloads/ (Windows: chọn "Windows installer (64-bit)" của bản 3.12.x). Khi cài, **tích "Add python.exe to PATH"**.
   Kiểm tra trong PowerShell:
   ```powershell
   py -3.12 --version
   ```
   Kết quả phải là `Python 3.12.x`.
2. **Git.** Tải từ https://git-scm.com/download/win nếu máy chưa có. Kiểm tra: `git --version`.
3. **Tài khoản Quantum Inspire** của bạn: đăng ký ở https://www.quantum-inspire.com/ nếu chưa có.
4. **Không cho máy ngủ** trong lúc chạy. Windows: Settings → System → Power → "When plugged in, put my device to sleep after" → **Never**. Hoặc chạy trong PowerShell:
   ```powershell
   powercfg /change standby-timeout-ac 0
   ```
   Cắm sạc trong suốt thời gian chạy. Nên tạm dừng Windows Update (Settings → Windows Update → Pause updates) để máy không tự khởi động lại.

## Bước 1. Lấy code

Mở PowerShell, chọn một thư mục làm việc (ví dụ `D:\`), rồi chạy:

```powershell
git clone https://github.com/dolong226/qsvm-fraud-quantum-hardware.git
cd qsvm-fraud-quantum-hardware
```

Kiểm tra thư mục này đã có:
```powershell
dir runs\qi\tuna17-locked-train-w2-p2
```
Phải thấy `config.json`, `samples.csv`, `README.md`.

## Bước 2. Tạo môi trường Python và cài thư viện

```powershell
py -3.12 -m venv venv-qi
venv-qi\Scripts\python -m pip install --upgrade pip
venv-qi\Scripts\python -m pip install -r requirements-qi.txt
```

Bước cài mất vài phút. Nếu PowerShell báo không chạy được script, bạn vẫn dùng được các lệnh trên vì chúng gọi thẳng `python.exe`, không cần "activate".

## Bước 3. Đăng nhập Quantum Inspire bằng tài khoản của bạn

```powershell
venv-qi\Scripts\qi login
```

Trình duyệt sẽ mở trang đăng nhập Quantum Inspire. Đăng nhập **bằng tài khoản của bạn** và xác nhận. Token được lưu trên máy bạn, không ai khác thấy.

Kiểm tra đã đăng nhập và thấy chip:

```powershell
venv-qi\Scripts\python -c "from qiskit_quantuminspire.qi_provider import QIProvider; b = QIProvider().get_backend('Tuna-17'); print(b.name, b.status)"
```

Kết quả có dạng `Tuna-17 BackendStatus.IDLE` (hoặc `CALIBRATING`, `BENCHMARKING`, đều được; chip sẽ chạy khi xong).

## Bước 4. Chạy

Đứng ở thư mục gốc của repo (`qsvm-fraud-quantum-hardware`), chạy **đúng một lệnh**:

```powershell
venv-qi\Scripts\python scripts\qi_run.py --run tuna17-locked-train-w2-p2 --bit-order --readout-cal 50 --poll 30 --submit-for 6.5
```

**Để nguyên cửa sổ PowerShell này** cho tới khi lệnh tự kết thúc. Có thể có vài dòng cảnh báo (warning) màu vàng hoặc đỏ lúc khởi động; bỏ qua được, miễn là sau đó xuất hiện các dòng `done N/3660`.

Màn hình sẽ hiện:
```
Tuna-17 (idle): chain [0, 1, 4, 2, 5, 3, 6, 9, 12, 15, 16, 14, 11, 7, 10], 3660 circuits, 5 per batch, 5 batches in queue
05:10:41 done 0/3660 (failed 0), batches in queue 5
05:11:12 done 0/3660 (failed 0), batches in queue 5
...
05:42:30 done 25/3660 (failed 0), batches in queue 5
```

- `done N/3660` tăng dần là đang chạy tốt. Tốc độ tùy lượng người dùng chip, khoảng 100–450 mạch mỗi giờ.
- Dòng có `ApiException: (429)` và `maximum of 5 batch jobs in the queue` là **bình thường**: hàng đợi của bạn đã đầy 5 lô, script tự thử lại.
- Sau 6,5 giờ, script ngừng gửi lô mới, chờ các lô còn trong hàng đợi chạy xong, in dòng `stopped submitting (--submit-for)...`, rồi tự thoát với dòng `expectations.csv: N samples`.

## Nếu có sự cố

| Tình huống | Cách xử lý |
|---|---|
| Mất mạng, lỗi lạ, cửa sổ bị đóng | Chạy **lại đúng lệnh ở Bước 4**. Script đọc lại kết quả đã lưu và các lô còn trong hàng đợi, chạy tiếp, không gửi trùng. Giảm `--submit-for` bằng số giờ còn lại. |
| Phải tắt máy sớm | Bấm `Ctrl+C` để dừng. Sau đó chạy lệnh dưới đây để **thu nốt các lô đã nằm trong hàng đợi**, chờ đến khi nó tự thoát (thường dưới 30 phút). Chỉ tài khoản của bạn tải được các lô này; bỏ dở thì mất. |
| `qi login` không mở trình duyệt | Chạy lại lệnh; nếu vẫn không được, mở link được in ra trên màn hình bằng trình duyệt. |
| `pip install` báo lỗi phiên bản | Kiểm tra đúng Python 3.12 (`venv-qi\Scripts\python --version`). |

Lệnh thu nốt các lô (không gửi lô mới):
```powershell
venv-qi\Scripts\python scripts\qi_run.py --run tuna17-locked-train-w2-p2 --bit-order --readout-cal 50 --poll 30 --submit-for 0
```

## Bước 5. Gửi kết quả cho đội

1. Kiểm tra thư mục `runs\qi\tuna17-locked-train-w2-p2\jobs` **trống** (không còn file `.qpy`). Nếu còn, chạy lệnh thu nốt ở trên rồi kiểm tra lại.
2. Nén và gửi cho đội file kết quả:
   ```powershell
   Compress-Archive -Path runs\qi\tuna17-locked-train-w2-p2\results.jsonl -DestinationPath ket-qua-p2.zip
   ```
   Gửi file `ket-qua-p2.zip` (qua Zalo, Drive hoặc email). File này chỉ chứa kết quả đo và mã job, **không chứa token** hay thông tin đăng nhập.
3. Báo cho đội số dòng `done N/3660` cuối cùng.

Mỗi dòng trong `results.jsonl` có mã job của Quantum Inspire (`batch_job_id`), nên ban giám khảo có thể đối chiếu kết quả với tài khoản đã chạy. Ghi tên bạn vào phần khai báo đóng góp của đội.

## Đội làm gì với kết quả (để bạn biết)

Đội đặt `results.jsonl` vào đúng thư mục này rồi chạy `scripts/eval_chip_trained.py`. Script ghép phần 1 (tài khoản đội) và phần 2 (tài khoản bạn); mỗi phần dùng mạch hiệu chuẩn lỗi đọc của chính nó. Các giao dịch bạn chưa kịp đo sẽ do tài khoản đội đo nốt.
