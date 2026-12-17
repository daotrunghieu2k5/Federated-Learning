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
- `run_experiments.py`: chạy ma trận thí nghiệm.
- `plot_results.py`: vẽ biểu đồ kết quả.
- `analyze_results.py`: tạo bảng/biểu đồ tổng hợp bổ sung theo định dạng CSV được hỗ trợ.
- `ids_mlp.py`: lớp tương thích tên cũ; triển khai chuẩn nằm trong `task.py`.

## 1. Môi trường

Khuyến nghị Python 3.10 hoặc 3.11. Trên Windows PowerShell:

```powershell
py -3.11 -m venv .venv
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

Để kiểm tra nhanh pipeline, có thể tạo dữ liệu synthetic:

```powershell
python prepare_data.py --source synthetic --task-mode binary --synthetic-samples 30000
```

**Lưu ý:** kết quả synthetic chỉ dùng kiểm tra kỹ thuật, không dùng làm kết quả thực nghiệm chính thức trong báo cáo CIC-IDS2017.

Pipeline tiền xử lý thực hiện theo đúng thứ tự báo cáo: chuẩn hóa nhãn Web Attack, bỏ cột trùng/cột hằng trên toàn bộ dữ liệu, loại dòng Inf/NaN, loại dòng trùng rồi mới mã hóa nhãn và chia train/test. `--max-samples` mặc định không lấy mẫu; chỉ dùng tùy chọn này để chạy thử nhanh. Sau khi xử lý dữ liệu thật, kiểm tra đối chiếu bằng:

```powershell
python verify_preprocess.py --processed-dir data/processed/binary
```

Công cụ sẽ in PASS/FAIL riêng cho từng con số và không tự điều chỉnh dữ liệu. Nếu bước loại trùng FAIL, có thể thử thủ công hai biến thể cần ghi nhận riêng: loại trùng trước khi bỏ cột, hoặc phân tầng theo nhãn đa lớp.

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

Chạy toàn bộ cấu hình:

```powershell
python run_experiments.py --task-mode binary --rounds 30
```

`run_experiments.py` tự dùng kết nối `local` và truyền `options.num-supernodes` từ `--num-clients`. Các dependency được ghim trong `requirements.txt`; cài thêm `tabulate` là cần thiết cho `DataFrame.to_markdown` trong `analyze_results.py`.

Vẽ biểu đồ:

```powershell
python plot_results.py --task-mode binary
```

CSV nằm trong `results/<task-mode>/`. Chỉ chạy `analyze_results.py` khi đã chuẩn bị các CSV theo quy ước tên/định dạng mô tả ở đầu file; công cụ này không tự huấn luyện mô hình.

Baseline dùng chung `MLP`, `train_local`, `test` và seed với Flower:

```powershell
python run_baselines.py --task-mode binary --partition-type iid --epochs 2
python analyze_results.py --results results/binary --out analysis_out
```

Mặc định baseline chạy `rounds * local-epochs = 30 * 3` epoch. Có thể đổi bằng `--epochs`. Centralized dùng toàn bộ train set; local-only dùng đúng partition từ `data.py` và ghi thêm `local_only_clients.csv` (chi tiết từng client), `centralized_history.csv` và `local_only_history.csv` để theo dõi từng epoch. Hai file `centralized.csv` và `local_only.csv` giữ schema metric của CSV Flower để `analyze_results.py` tạo bảng có hàng Centralized và Local-only.

Xuất phân bố nhãn theo client cho các biểu đồ Non-IID:

```powershell
python export_partitions.py --task-mode binary --partition-type iid
python export_partitions.py --task-mode binary --partition-type dirichlet --alpha 0.5
python export_partitions.py --task-mode binary --partition-type dirichlet --alpha 0.1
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

Các tham số có thể thay đổi qua cấu hình Flower; khi thay đổi cần cập nhật báo cáo để phản ánh đúng thí nghiệm.

## 6. Chỉ số đánh giá

Ở chế độ nhị phân, lớp dương là `1 = ATTACK`. `task.py` và `server_app.py` ghi Accuracy, Precision, Recall và F1-score của lớp ATTACK, Macro-F1, FPR = `FP/(FP+TN)`, Loss và các phần tử `tn, fp, fn, tp`. Ở chế độ đa lớp, Accuracy, Precision, Recall và F1 là Macro-average; `macro_f1` trùng F1 macro, còn `fpr` là trung bình FPR one-vs-rest và các cột confusion nhị phân để trống.

`run_experiments.py --list` liệt kê 15 cấu hình (FedAvg trên IID/a0.5/a0.1 và FedProx với μ = 0.001, 0.01, 0.1, 1.0 trên ba phân phối). Có thể chạy tiếp sau gián đoạn bằng `--skip-existing`, hoặc giới hạn bằng `--only name1,name2`.

## 7. Giới hạn và kiểm chứng

Bộ mã nguồn này là bản tích hợp ở mức mã nguồn. Cần cài dependencies, chuẩn bị dữ liệu CIC-IDS2017 và chạy thực nghiệm trên máy mục tiêu để xác nhận tương thích phiên bản Flower, thời gian chạy và kết quả số. Không có kết quả thực nghiệm nào được giả định hoặc tạo sẵn.
