# R01 — Kết quả lưu và cách tái lập

Mở [notebook đọc kết quả](../../../notebooks/12_boundary_gradient_audit.ipynb) để xem bảng và biểu đồ. [Báo cáo cuối](../../../docs/research/bgc/R01_FINAL_REPORT.md) diễn giải các gate.

| Thư mục | Nội dung |
|---|---|
| `configs/` | Ảnh chụp cấu hình, môi trường, kết quả kiểm kê split, phân bổ lớp, danh sách ảnh và SHA-256 nội dung trong split. Ghi chú thiết bị ghi nhận việc chuyển MobileNetV2 sang Metal. |
| `raw/<run>/` | `run.json` đánh dấu run hoàn tất, `history.csv` lưu loss và chỉ số validation, `layers.csv` lưu từng batch/layer kể cả frozen, `channels.npz` lưu kernel. |
| `raw/benchmark_*.json` | Thời gian từng bước và peak RSS của mỗi lần benchmark. |
| `tables/` | Các tổng hợp theo seed, giai đoạn, tầng/kernel, hình học, sai số và benchmark. |
| `figures/` | Các biểu đồ PNG từ dữ liệu đã quan sát. |
| `logs/` | Gate 1, log epoch và file XML của pytest. |

Trong `channels.npz`, lấy `values[offsets[i]:offsets[i+1]]` với `i` là `observation_id` ở CSV cùng run. Các hàng theo thứ tự output channel từ 0, cột được ghi trong `columns`. Tensor thống kê được tính float64 rồi lưu kernel dưới dạng float32. NaN ghi chỉ số không xác định. Một hàng frozen có cùng offset đầu và cuối. Bảng `split.csv.gz` có cả định danh split test để kiểm soát nhóm. Runner chỉ mở ảnh train/validation, không tính metric bằng test.

## Lệnh

Chạy trong repo với Python 3.11 và cài `configs/research/r01/requirements.txt`. Cấu hình tái sử dụng PlantVillage `raw/color` và `leaf-map.json` có sẵn ở `data/PlantVillage-Dataset`. Nếu trọng số ImageNet V2 đã rời thư mục tạm, tải lại URL chính thức vào đường dẫn `imagenet_weights` trong cấu hình. Runner kiểm tra SHA-256 trước khi nạp.

```bash
curl -fL https://download.pytorch.org/models/mobilenet_v2-7ebf99e0.pth -o /private/tmp/r01-mobilenet_v2-7ebf99e0.pth

python -m src.research.bgc.experiment_runner prepare --output results/r01_reproduction
python -m src.research.bgc.experiment_runner run --model simplecnn --output results/r01_reproduction
python -m src.research.bgc.experiment_runner validate_device --model mobilenetv2 --device mps --output results/r01_reproduction
python -m src.research.bgc.experiment_runner run --model mobilenetv2 --device mps --output results/r01_reproduction
python -m src.research.bgc.experiment_runner checkpoint --output results/r01_reproduction
python -m src.research.bgc.experiment_runner benchmark --model simplecnn --output results/r01_reproduction
python -m src.research.bgc.experiment_runner benchmark --model mobilenetv2 --device mps --output results/r01_reproduction
python -m src.research.bgc.experiment_runner analyze --output results/r01_reproduction
```

Với hệ thống không có Metal, bỏ cả bước `validate_device` và tùy chọn `--device mps` để chạy trên CPU. MobileNetV2 CPU mất nhiều thời gian hơn. Dùng `--config` trỏ đến bản sao của cấu hình nếu cần đổi đường dẫn dataset/weights. Giữ output riêng để phân biệt dữ liệu tái lập. Jupyter chỉ cần phiên bản NumPy, Pandas và IPython phù hợp để đọc artifact.

## Chẩn đoán và lịch bổ sung

Ở máy có Metal, lệnh `python -m src.research.bgc.backend_check --output results/r01_reproduction` ghi đối chiếu BatchNorm/CPU/MPS sau thực nghiệm chính. Phép đo dùng một batch ở cấu hình khởi tạo MobileNetV2 đã ghi trong báo cáo.

Lịch 36 epoch dùng `--config configs/research/r01/stage_followup.json` cho `prepare`, `run` từng mô hình và `validate_device` cho MobileNetV2 MPS. Dùng cùng `--output results/r01_reproduction/stage_followup` ở ba lệnh này. Lệnh `analyze --output results/r01_reproduction` sẽ đọc các run hoàn tất trong thư mục đó và ghi `long_schedule_stages.csv`. Quy tắc và dữ liệu thực nghiệm chính được giữ trong manifest riêng.
