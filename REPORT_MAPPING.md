# Đối chiếu mã nguồn với báo cáo mục 2.2–2.5 và 3.1–3.4

| Mục báo cáo | File/hàm chính | Nội dung cần mô tả |
|---|---|---|
| 2.3.1 MLP | `task.py: MLP` | d → 128 → 64 → C; ReLU; Dropout 0.2; He initialization |
| 2.3.2 Thiết kế/Huấn luyện | `task.py: train_local` | CrossEntropyLoss; SGD không Momentum; learning rate, batch size, local epochs lấy từ config |
| 2.3.3 Huấn luyện cục bộ | `client_app.py: IDSClient.fit`; `task.py: train_local` | Client nhận w_t, huấn luyện trên dữ liệu riêng và gửi tham số mới cùng số mẫu |
| 2.4.1 Môi trường | `requirements.txt`, `pyproject.toml` | Python, Flower, PyTorch, NumPy, Pandas, scikit-learn, Matplotlib |
| 2.4.2 Server/Client Flower | `server_app.py`, `client_app.py`, `data.py` | Server điều phối; Client fit/evaluate; dữ liệu chia IID/Dirichlet |
| 2.4.3 FedAvg | `server_app.py: FedAvg`; `client_app.py: fit` | tổng hợp tham số theo số mẫu Client |
| 2.4.4 FedProx | `server_app.py: FedProx`; `task.py: train_local` | gửi proximal_mu; thêm (mu/2)||w-w_t||² vào loss cục bộ |
| 2.2 Tiền xử lý | `prepare_data.py`, `verify_preprocess.py` | Làm sạch theo đúng thứ tự báo cáo, tạo `meta.json` và `preprocess_report.json`; verify mặc định linh động theo kích thước thực tế, `--compare-report` mới đối chiếu số cố định |
| 2.5 / 1.5 Chỉ số | `task.py: compute_metrics`, `task.py: test_per_class`, `server_app.py` | Binary: ATTACK là lớp dương; Precision/Recall/F1 của ATTACK, Macro-F1, FPR, Loss và confusion counts. Multiclass: Precision/Recall/F1 là macro, FPR là trung bình one-vs-rest |
| 3.1 Dữ liệu và partition | `data.py`, `export_partitions.py` | Partition IID phân tầng hoặc Dirichlet; `partition_<iid|a0.5|a0.1>.csv` có client, class, count |
| 3.2.1 Kết quả FL | `run_experiments.py`, `server_app.py` | CSV theo round, có metric binary/multiclass đúng quy ước; vòng cuối có `perclass_*.csv` |
| 3.3 Phân bố/recall theo lớp | `analyze_results.py` | Heatmap phân bố nhãn theo client và bảng recall từng lớp từ các CSV tùy chọn |
| 3.4 Tổng hợp và hội tụ | `analyze_results.py` | Bảng metric, FedAvg/FedProx, baseline, communication estimate và thống kê hội tụ; round 0 không dùng trong số vòng hội tụ |

## Các điểm phải kiểm tra trước khi chốt báo cáo

1. Số đặc trưng đầu vào phải lấy từ `data/processed/<task-mode>/meta.json`, không mặc định 78 nếu pipeline đã loại cột hoặc thay đổi dữ liệu.
2. Số lớp C phụ thuộc `task-mode` (binary hoặc multiclass).
3. Cấu hình Flower thực tế có thể ghi đè local-epochs, learning-rate, batch-size, số vòng, số Client.
4. Ở binary, Precision/Recall/F1 là của lớp ATTACK; ở multiclass, các chỉ số này là Macro-average. Không trộn Macro-average với Weighted-average khi lập bảng báo cáo.
5. `train_local` dùng tham số toàn cục nhận từ Server làm mốc proximal cố định trong toàn bộ local training round.
6. Chỉ ghi kết quả và cấu hình phần cứng sau khi chạy thực nghiệm thật.
7. Không suy diễn kết luận từ dữ liệu synthetic; cần CIC-IDS2017 thật để xác minh mọi con số trong báo cáo.

## Thay đổi chính so với hai Repository ban đầu

- `task.py` được chuẩn hóa theo MLP của `ids_mlp.py`: Dropout sau cả hai lớp ẩn, He initialization, SGD không Momentum.
- `client_app.py` gọi trực tiếp `train_local` và truyền tham số toàn cục nhận từ Server để FedProx dùng đúng mốc w_t.
- `server_app.py` giữ Flower FedAvg/FedProx; binary giữ metric lớp ATTACK, multiclass dùng Macro-average; `analyze_results.py` hiển thị đúng hai chế độ.
- Quy ước tên CSV trong `run_experiments.py` được đổi để tương thích với `analyze_results.py`.
- `run_baselines.py` tái sử dụng pipeline FL cho Centralized và Local-only; `export_partitions.py` tạo dữ liệu cho hình phân bố nhãn.

## Giới hạn còn lại

- Chưa có CIC-IDS2017 thật trong môi trường kiểm tra nên chưa xác minh được các số liệu tiền xử lý và kết quả thực nghiệm của báo cáo.
- Chưa đánh giá độ ổn định qua nhiều seed trên dữ liệu thật.
- Flower/Ray trên Windows có thể không bảo đảm CSV FL giống byte-level giữa hai lần chạy do lịch đăng ký/chọn client; cùng seed vẫn là điều kiện cần nhưng không thay thế kiểm tra nhiều lần.
- Cảnh báo font hoặc Ray shutdown trên Windows có thể xuất hiện dù pipeline hoàn tất; cần xác nhận lại trên môi trường Colab/máy mục tiêu.
