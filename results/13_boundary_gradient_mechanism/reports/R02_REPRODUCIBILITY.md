# R02 — Dữ liệu và cách tái lập

Chạy lệnh từ thư mục gốc repository với Python 3.11 và thư viện trong `configs/research/r01/requirements.txt`. R02 sử dụng observer, manifest chia nhóm và transform của R01. `configs/research/r02/main.json` khóa data root, phiên bản trọng số qua SHA-256, thiết bị, seed và ngưỡng. Cấu hình của lần chạy thực tế, ID ảnh và checksum nằm trong `configs/` của kết quả R02.

## Chạy lại

Dữ liệu yêu cầu `data/PlantVillage-Dataset/raw/color` và manifest R01 `results/12_boundary_gradient_audit/configs/split.csv.gz`. Tải lại trọng số torchvision nếu thư mục tạm đã bị dọn. Metal cần tiến trình được cấp quyền truy cập GPU trên macOS. Có thể chọn CPU trong một bản sao của cấu hình và một thư mục output mới để chạy tái lập trên thiết bị khác.

```bash
curl -fL https://download.pytorch.org/models/mobilenet_v2-7ebf99e0.pth -o /private/tmp/r01-mobilenet_v2-7ebf99e0.pth

python -m src.research.bgc.mechanism.runner prepare --output results/r02_reproduction
python -m src.research.bgc.mechanism.runner snapshots --output results/r02_reproduction
python -m src.research.bgc.mechanism.runner train --output results/r02_reproduction
python -m src.research.bgc.mechanism.runner finetuned --output results/r02_reproduction
python -m src.research.bgc.mechanism.runner analyze --output results/r02_reproduction
```

`prepare` kiểm tra checksum ảnh và trọng số, nhóm rời nhau và unit test. `snapshots` lưu các biến thể theo seed, kiểm chứng SHA-256 của output từng BN, logits và loss trong mỗi cặp matched. `train` tự kiểm tra Gate 2; `--arm batch|group|followup` cho phép chạy từng nhánh. `finetuned` đo trên checkpoint BatchNorm ở epoch 12. `analyze` tái tạo bảng và biểu đồ từ kết quả đã lưu mà không huấn luyện. Thay biến `results` trong notebook để đọc lần tái lập. [Notebook đã chạy](../../../notebooks/13_boundary_gradient_mechanism.ipynb)

## Dạng dữ liệu

| Artifact | Cách đọc |
|---|---|
| `configs/subset.csv`, `configs/probe_images.csv` | Split và thứ tự batch, có group ID. Probe là tập con validation theo thiết kế đã định. |
| `raw/snapshot_<seed>.csv.gz` | Một hàng mỗi layer–batch–condition–component, kể cả full của pointwise và trường hợp cosine không xác định. Các biến thể dùng lại điều kiện chuẩn EXP01 qua bảng phân tích. |
| `raw/snapshot_<seed>_checks.csv.gz` | Loss, checksum activation trace / logits / loss. Các cặp live/detached có cùng hash theo đúng khóa seed, ảnh, model, padding, affine và checkpoint. |
| `raw/snapshot_<seed>_kernels.npz` | `ids` trỏ tới `record_id` trong CSV. Hàng output channel của ID j nằm trong `values[offsets[j]:offsets[j+1]]`. Tên cột được lưu ở `columns`. Hàng component chiếu không có reconstruction reference độc lập. |
| `raw/train_*`, `raw/long_*` | `run.json` đánh dấu hoàn tất. Lịch CE, accuracy, Macro F1 nằm ở `history.csv`, quan sát batch số 9 nằm ở `layers.csv.gz`. |
| `raw/checkpoints/`, `raw/finetune_*` | State dict của 5 run BN cuối epoch 12, checksum trong run tương ứng. File `.pth` là file cục bộ theo `.gitignore`. Các CSV replay lưu đối chứng trên batch validation đã khóa. |
| `tables/` và `figures/` | Tóm tắt theo seed, ước lượng ghép cặp, các gate và đồ thị. Khoảng tin cậy dựa trên seed; các bảng không dùng hàng kernel làm đơn vị lặp. |
| `logs/` | Dòng tiến trình và báo cáo pytest, kiểm tra audit artifact và notebook. |

[Báo cáo cuối](../../../docs/research/bgc/R02_FINAL_REPORT.md) · [Phản biện](../../../docs/research/bgc/R02_CRITICAL_REVIEW.md)
