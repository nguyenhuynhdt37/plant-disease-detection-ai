# R01 — Khảo sát repository trước triển khai

Ngày 04/12/2026. Repository [`nguyenhuynhdt37/plant-disease-detection-ai`](https://github.com/nguyenhuynhdt37/plant-disease-detection-ai). Khảo sát trên worktree `phase05-enrichment`, HEAD `b524c13`. `origin/main` có 11 notebook. Nhánh hiện tại thêm Phase 05 và đẩy kiểm kê kiến trúc sang số 12. README đã bị xóa cục bộ, Phase 05 và `src/enrichment.py` có thay đổi đang làm. R01 dùng tên được yêu cầu `12_boundary_gradient_audit` với hậu tố riêng, bên cạnh `12_model_architecture_inspection`, và giữ toàn bộ đường dẫn lịch sử.

## Phạm vi đã kiểm kê

| Notebook trên worktree | Mã nguồn và kết quả liên quan |
|---|---|
| 01 Xác định vấn đề | Phân loại 38 lớp PlantVillage, ưu tiên Macro F1, minority recall và worst-class recall cùng accuracy. |
| 02 Kiểm kê dữ liệu | `src/audit.py` quét định dạng, kích cỡ, phân bố và dHash. Báo cáo lưu 30 cặp cùng lớp, 0 cặp khác lớp. |
| 03 Baseline dữ liệu | TinyCNN trong `src/models.py` là baseline nhẹ. So sánh color, grayscale, segmented. Bảng/lịch sử và ma trận nhầm lẫn đã lưu. `PlantDataset` có thể quay về ảnh color nếu thiếu biến thể. |
| 04 Tiền xử lý | Resize và chuẩn hóa ImageNet. So sánh flip, rotation, jitter và erasing trên subset. Lịch sử và biểu đồ lưu riêng. |
| 05 Làm giàu thiểu số | `src/enrichment.py` tạo ảnh tổng hợp bằng ghép vùng tổn thương hoặc thay nền ở thời điểm nạp train. Cấu hình đang lưu dùng seed 42, 128 px và CE/Adam. Có bảy checkpoint SimpleCNN. R01 chỉ sử dụng ảnh color gốc. |
| 06 Mất cân bằng | WeightedRandomSampler theo nghịch đảo tần suất, augmentation nhẹ, early stopping và phân tích lỗi theo lớp. `src/data.py` cung cấp các sampler/subset chung. |
| 07 Loss | Cross-entropy, focal và class-balanced loss. `src/train.py` cung cấp loss, Adam do notebook khởi tạo, checkpoint/early stopping theo validation Macro F1. |
| 08 SimpleCNN hybrid | Kết hợp cấu hình sampler/augmentation với loss thắng. Báo cáo cho thấy cấu hình hybrid có Macro F1 thấp hơn hai cấu hình thắng trước đó. Thư mục transition cũ cũng có kết quả lưu. |
| 09 Kiến trúc pretrained | SimpleCNN, MobileNetV2, EfficientNet-B0. Báo cáo ghi Macro F1 lần lượt 0,9294, 0,9829, 0,9796 theo pipeline cũ. |
| 10 Improved MobileNetV2 | Backbone torchvision cộng nhánh residual và tùy chọn SE/CBAM. Báo cáo residual+SE ghi Macro F1 0,9888. Notebook dùng Grad-CAM/Grad-CAM++ để xem giải thích dự đoán. |
| 11 Tổng hợp | Đọc các bảng dự đoán, lịch sử và kết quả cũ để so sánh theo giai đoạn. Các file được lưu có thể vẫn mang số phase trước khi đổi tên. |
| 12 Kiểm kê kiến trúc | Ghi nhận 63.974 tham số SimpleCNN và 2.272.550 tham số MobileNetV2 với 38 lớp. Dùng `weights=None` để kiểm kê cấu trúc. |

`src/paths.py` phát hiện repo, `src/utils.py` hỗ trợ seed/thiết bị/transform, `src/visualization.py` hỗ trợ plot/ma trận nhầm lẫn và `copy_artifacts.py` tập hợp một số hình có sẵn. Các notebook và kết quả cũ lưu metric đầu ra mô hình. Chúng chưa lưu đóng góp gradient trọng số chia theo receptive field.

## Kiến trúc và quy trình gradient

- `SimpleCNN` có `features.0`, `.4`, `.8`, `.12` với kernel 3×3, stride 1, padding 1 và `groups=1`, lần lượt 12/24/48/96 kênh đầu ra. Ba max-pool giảm nửa kích thước mỗi lần. Conv có BatchNorm và ReLU, sau đó global average pooling, Linear và dropout ở classifier. Toàn bộ conv trainable.
- MobileNetV2 nguyên bản của torchvision có 52 `Conv2d`. Stem 3×3 stride 2 padding 1 là standard. 17 depthwise 3×3 padding 1 có stride 1 hoặc 2. 34 Conv 1×1 pointwise có padding 0. Các block inverted residual nguyên bản là một phần của kiến trúc torchvision. Nhánh residual/attention bổ sung thuộc mô hình Improved và nằm ngoài R01.
- Factory `get_mobilenet_v2` dùng ImageNet `DEFAULT` và thường freeze `features` khi khởi tạo. Notebook 09 đặt lịch tối đa 5 epoch feature extraction (optimizer nhận classifier trainable) rồi mở toàn bộ features, tạo Adam mới với LR 1e-5. `model.train()` trong helper vẫn cập nhật running statistics của BN khi chỉ freeze thông qua `requires_grad`. R01 ghi trạng thái freeze và dùng BN eval trong giai đoạn freeze để cố định backbone đã chọn.
- Helper `train_model` gọi `zero_grad`, forward, CE hoặc loss cấu hình, backward, `optimizer.step`, rồi đánh giá validation và lưu best state. R01 cần vòng lặp riêng để lấy `.grad` sau backward và trước step, theo dõi kênh và benchmark cặp. Dùng lại model, dataset, transform, seed và hàm đánh giá từ `src`.

## Dữ liệu, leakage và tài nguyên

- `data/raw` mặc định rỗng. `data/PlantVillage-Dataset/raw/color` có 54.305 ảnh và 38 lớp, upstream commit `7f7ecc7e1eaca78107e3affe7cb5abd9427e139a`. Grayscale/segmented vắng trong checkout làm việc. Cả 54.305 đường dẫn metadata cũ tồn tại ở thư mục color.
- CSV cũ chứa 43.444/5.430/5.431 ảnh train/val/test, đường dẫn rời nhau. `create_metadata_splits` stratify theo lớp trên từng ảnh. Đối chiếu `leaf-map.json` theo phần tên sau `___` và class tìm thấy 40.490 ảnh có một nhóm khớp. 4.940 nhóm lá xuất hiện ở nhiều split. Có 3/30 cặp dHash đã lưu cắt split, gồm hai cặp train–val và một cặp train–test. Các nhóm lá chưa định danh cũng có thể chứa ảnh tương quan. Độ chính xác cũ không thể dùng để xác nhận chất lượng split R01.
- R01 tạo split mới ở thư mục kết quả, khóa nhóm lá nhận diện, bản sao cùng tên chuẩn hóa, cặp dHash đã lưu và bản sao nội dung SHA-256. Kiểm tra giao chéo nhóm trước khi huấn luyện. Chỉ train/validation tham gia thực nghiệm. Dữ liệu không có ID lá được đánh dấu để nêu giới hạn.
- Bảy checkpoint cục bộ là SimpleCNN Phase 05, seed 42, 128 px. Chọn trước `sampler_aug_earlystop_seed42_128px_best.pth` cho phép đo checkpoint riêng, trên ảnh thuộc train cũ và train mới. Nguồn huấn luyện cũ có nguy cơ leakage theo nhóm; checkpoint chỉ dùng quan sát gradient có điều kiện.
- Không tìm thấy checkpoint MobileNetV2 đã fine-tune trên PlantVillage. Trọng số torchvision ImageNet V2 tải từ `download.pytorch.org/models/mobilenet_v2-7ebf99e0.pth`. SHA-256 `7ebf99e03e254b273379b23edca7ec0da9f48273b23a332b93c1c99d49e86e8f`.
- Máy Apple M1 Pro, 10 lõi, RAM 32 GB. Python hệ thống 3.11.17 thiếu Torch. Tạo venv tạm riêng cho R01. Dùng CPU cho thí nghiệm chính để kiểm soát tính xác định và cùng phép tính gradient tham chiếu.
