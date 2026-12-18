# Federated Learning for Intrusion Detection System (IDS)

Bộ mã nguồn tích hợp từ hai Repository, dùng Flower + PyTorch để mô phỏng IDS với MLP, FedAvg và FedProx trên CIC-IDS2017.

## Liên kết nội dung báo cáo

- **2.3.1 MLP:** `task.py` – kiến trúc `MLP`, hai lớp ẩn 128/64, ReLU, Dropout 0.2.
- **2.3.2 Thiết kế/Huấn luyện:** `task.py` – CrossEntropyLoss, SGD không Momentum, hàm `train_local`.
- **2.3.3 Huấn luyện cục bộ:** `task.py` – `train_local`; được Flower Client gọi trong `client_app.py`.
- **2.4.1 Môi trường:** `requirements.txt`, `pyproject.toml`.
- **2.4.2 Flower Server/Client:** `server_app.py`, `client_app.py`, `data.py`.
- **2.4.3 FedAvg:** `server_app.py` chọn `FedAvg`; Client trả tham số và số mẫu để Server tổng hợp.
- **2.4.4 FedProx:** `server_app.py` chọn `FedProx`; Client nhận `proximal_mu` và thêm proximal term trong `task.py`.

## Cấu trúc

- `task.py`: MLP chuẩn, chuyển tham số, chia IID/Non-IID, huấn luyện cục bộ, đánh giá.
- `client_app.py`: Flower ClientApp.
- `server_app.py`: Flower ServerApp, FedAvg/FedProx và đánh giá global test set.
- `data.py`: tải mảng đã tiền xử lý và chia dữ liệu cho Client.
- `prepare_data.py`: đọc CIC-IDS2017 CSV, làm sạch, chia train/test, chuẩn hóa.
- `run_baselines.py`: baseline Centralized và Local-only dùng cùng MLP, optimizer, seed và metric với FL.
- `export_partitions.py`: xuất phân bố nhãn theo client cho analyze/biểu đồ.
- `run_experiments.py`: chạy ma trận thí nghiệm.
- `plot_results.py`: vẽ biểu đồ kết quả.
- `analyze_results.py`: tạo bảng/biểu đồ tổng hợp bổ sung theo định dạng CSV được hỗ trợ.
- `ids_mlp.py`: lớp tương thích tên cũ; triển khai chuẩn nằm trong `task.py`.

## 1. Môi trường

Khuyến nghị Python 3.12. Trên Windows PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Nếu Flower simulation yêu cầu Ray, cài theo dependency `flwr[simulation]` trong requirements.

## 2. Chuẩn bị dữ liệu

Đặt các CSV CIC-IDS2017 vào `data/raw/`, sau đó chạy:

```powershell
python prepare_data.py --source local --input-dir data/raw --task-mode binary
```

Để kiểm tra nhanh pipeline, có thể tạo dữ liệu synthetic cho cả hai chế độ:

```powershell
python prepare_data.py --source synthetic --task-mode both --synthetic-samples 30000
```

**Lưu ý:** kết quả synthetic chỉ dùng kiểm tra kỹ thuật, không dùng làm kết quả thực nghiệm chính thức trong báo cáo CIC-IDS2017.

Pipeline tiền xử lý thực hiện theo đúng thứ tự báo cáo: chuẩn hóa nhãn Web Attack, bỏ cột trùng/cột hằng trên toàn bộ dữ liệu, loại dòng Inf/NaN, loại dòng trùng rồi mới mã hóa nhãn và chia train/test. `--max-samples` mặc định không lấy mẫu; chỉ dùng tùy chọn này để chạy thử nhanh. Sau khi xử lý dữ liệu thật, kiểm tra đối chiếu bằng:

```powershell
python verify_preprocess.py --processed-dir data/processed/binary
```

Công cụ kiểm tra nhất quán theo kích thước thực tế trong `meta.json` và `preprocess_report.json`, nên dùng được cho mọi kích thước input. Thêm `--compare-report` nếu muốn đối chiếu riêng với các số cố định của báo cáo CIC-IDS2017. Công cụ sẽ in PASS/FAIL riêng cho từng kiểm tra và không tự điều chỉnh dữ liệu. Nếu bước loại trùng FAIL, có thể thử thủ công hai biến thể cần ghi nhận riêng: loại trùng trước khi bỏ cột, hoặc phân tầng theo nhãn đa lớp.

## 3. Chạy Flower

Với Flower 1.46.0, kết nối SuperLink local được gọi là `local`. Kiểm tra connection bằng `flwr config list`, sau đó đặt số Client ảo của Simulation Runtime:

```powershell
flwr federation simulation-config --num-supernodes=10
flwr run . local
```

Ví dụ FedProx Non-IID:

```powershell
flwr federation simulation-config --num-supernodes=10
flwr run . local --run-config 'task-mode="binary" partition-type="dirichlet" alpha=0.1 strategy="fedprox" proximal-mu=0.1 num-server-rounds=30 metrics-output="results/custom.csv"'
```

`--num-supernodes` là số Client ảo của Simulation Runtime; nên đặt bằng số Client được dùng trong cấu hình thí nghiệm.

## 4. Chạy ma trận thực nghiệm

Chạy nhanh các cấu hình đại diện (mặc định 10 Client ảo, 2 vòng trong ví dụ):

```powershell
python run_experiments.py --task-mode binary --rounds 2 --num-clients 10 --quick
```

Khi dữ liệu nằm ngoài `data/processed`, truyền rõ thư mục dữ liệu:

```powershell
python run_experiments.py --task-mode binary --data-dir data/processed --rounds 2 --quick
```

Có thể tách kết quả theo seed/thí nghiệm bằng `--results-dir`:

```powershell
python run_experiments.py --task-mode binary --data-dir data/processed --results-dir results/seed42 --rounds 30
```

Chạy toàn bộ cấu hình:

```powershell
python run_experiments.py --task-mode binary --rounds 30
```

`run_experiments.py` tự dùng kết nối `local` và truyền `options.num-supernodes` từ `--num-clients`. Các dependency được ghim trong `requirements.txt`; cài thêm `tabulate` là cần thiết cho `DataFrame.to_markdown` trong `analyze_results.py`.

Vẽ biểu đồ:

```powershell
python plot_results.py --task-mode binary --results-dir results/binary
```

CSV nằm trong `results/<task-mode>/`. Chỉ chạy `analyze_results.py` khi đã chuẩn bị các CSV theo quy ước tên/định dạng mô tả ở đầu file; công cụ này không tự huấn luyện mô hình.

Baseline dùng chung `MLP`, `train_local`, `test` và seed với Flower:

```powershell
python run_baselines.py --task-mode binary --data-dir data/processed --results-dir results/binary --only both --epochs 30
python run_baselines.py --task-mode binary --data-dir data/processed --results-dir results/binary --only local_only --partition-type dirichlet --alpha 0.1 --epochs 30
python analyze_results.py --results results/binary --out analysis_out
```

Baseline mặc định chạy 30 epoch, khớp mục 2.5.1; đổi bằng `--epochs`. Dùng `--only centralized` để chỉ chạy Centralized hoặc `--only local_only` để chỉ chạy Local-only. Centralized chỉ cần chạy một lần; Local-only dùng đúng partition từ `data.py` và ghi `local_only_iid.csv`, `local_only_a0.5.csv` hoặc `local_only_a0.1.csv`, cùng các file `_clients`/`_history` có hậu tố tương ứng. `analyze_results.py` vẫn đọc được `local_only.csv` cũ. `--results-dir` cho phép tách kết quả giữa các seed.

Xuất phân bố nhãn theo client cho các biểu đồ Non-IID:

```powershell
python export_partitions.py --task-mode binary --results-dir results/binary --partition-type iid
python export_partitions.py --task-mode binary --results-dir results/binary --partition-type dirichlet --alpha 0.5
python export_partitions.py --task-mode binary --results-dir results/binary --partition-type dirichlet --alpha 0.1
```

Các lệnh tạo `partition_iid.csv`, `partition_a0.5.csv` và `partition_a0.1.csv`. Khi chạy Flower, vòng cuối cũng tạo `perclass_<tên-kịch-bản>.csv` để `analyze_results.py` tổng hợp recall từng lớp.

## 5. Cấu hình mô hình chuẩn

- Input dimension: đọc từ `meta.json` sau tiền xử lý.
- Hidden layers: 128 và 64.
- Activation: ReLU.
- Dropout: 0.2 sau mỗi lớp ẩn.
- Output: số lớp của bài toán.
- Loss: CrossEntropyLoss.
- Optimizer: SGD, không Momentum.
- Local epochs: 3 (mặc định).
- Learning rate: 0.01 (mặc định).
- Batch size: 64 (mặc định).
- Seed: 42 (mặc định trong cấu hình chạy).

`--seed` cố định cách khởi tạo MLP, thứ tự xáo trộn batch và partition dữ liệu; dùng cùng seed, dữ liệu, cấu hình và phiên bản dependency để tái lập CSV. Đổi seed là một thí nghiệm khác, không phải cách tạo thêm kết quả cho cùng một cấu hình.

Các tham số có thể thay đổi qua cấu hình Flower; khi thay đổi cần cập nhật báo cáo để phản ánh đúng thí nghiệm.

## 6. Chỉ số đánh giá

Ở chế độ nhị phân, lớp dương là `1 = ATTACK`. `task.py` và `server_app.py` ghi Accuracy, Precision, Recall và F1-score của lớp ATTACK, Macro-F1, FPR = `FP/(FP+TN)`, Loss và các phần tử `tn, fp, fn, tp`. Ở chế độ đa lớp, Accuracy, Precision, Recall và F1 là Macro-average; `macro_f1` trùng F1 macro, còn `fpr` là trung bình FPR one-vs-rest và các cột confusion nhị phân để trống.

`run_experiments.py --list` liệt kê 15 cấu hình (FedAvg trên IID/a0.5/a0.1 và FedProx với μ = 0.001, 0.01, 0.1, 1.0 trên ba phân phối). Có thể chạy tiếp sau gián đoạn bằng `--skip-existing`, hoặc giới hạn bằng `--only name1,name2`.

## 8. Ánh xạ mã nguồn với các mục báo cáo

- **2.2 Tiền xử lý:** `prepare_data.py`, `verify_preprocess.py`, `preprocess_report.json`; thứ tự làm sạch, loại cột, loại Inf/NaN, loại trùng, mã hóa nhãn và StandardScaler.
- **2.3 Mô hình và huấn luyện:** `task.py` (`MLP`, `train_local`, `compute_metrics`); kiến trúc, loss, optimizer và siêu tham số chuẩn.
- **2.4 Federated Learning:** `data.py`, `client_app.py`, `server_app.py`, `pyproject.toml`; IID/Dirichlet, Flower, FedAvg và FedProx.
- **2.5 Chỉ số:** `task.py:test`, `task.py:test_per_class`, CSV metrics và `perclass_*.csv`; binary dùng ATTACK là lớp dương, multiclass dùng macro.
- **3.1 Dữ liệu/thực nghiệm:** `prepare_data.py`, `export_partitions.py`, các file `partition_*.csv` và cấu hình trong `run_experiments.py`.
- **3.2 Kết quả FL:** `run_experiments.py`, `results/<task-mode>/*.csv`, `summary.csv`; chỉ dùng kết quả sau khi chạy thực nghiệm.
- **3.3 Phân bố và recall theo lớp:** `partition_*.csv`, `perclass_*.csv`, `analyze_results.py`.
- **3.4 Tổng hợp/hội tụ:** `analyze_results.py`, `table_3_4_1_metrics.csv`, `table_3_4_2_convergence.csv` và các hình PNG.

## 9. Giới hạn và kiểm chứng

Bộ mã nguồn chỉ xác nhận pipeline kỹ thuật trên synthetic khi chưa có CIC-IDS2017 thật. Chưa thể xác minh số dòng sau tiền xử lý, phân bố lớp thật, mức mất cân bằng, recall từng loại tấn công, thời gian chạy, mức sử dụng tài nguyên, độ hội tụ và các kết luận so sánh FedAvg/FedProx cho dữ liệu CIC-IDS2017. Không có kết quả thực nghiệm thật nào được giả định hoặc tạo sẵn.

Giới hạn còn lại: chưa đánh giá độ ổn định qua nhiều seed trên dữ liệu thật; Flower/Ray trên Windows có thể không bảo đảm CSV FL giống byte-level giữa hai lần chạy do lịch đăng ký/chọn client; cảnh báo font hoặc Ray shutdown có thể xuất hiện dù pipeline hoàn tất.
