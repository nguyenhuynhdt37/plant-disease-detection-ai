# R01 — Kiểm toán gradient vùng biên trong CNN

**Kết luận.** Xung đột gradient giữa boundary và interior xuất hiện ở cả hai kiến trúc qua cả 5 seed. Trong điều kiện fine-tuning MobileNetV2, 99,52% quan sát hợp lệ đồng thời có cosine âm vượt dung sai và gradient tổng lệch ít nhất 10° khỏi interior. SimpleCNN đạt 3,52% với cùng tiêu chí. Chẩn đoán trên một batch cho thấy tỷ lệ MobileNetV2 rất nhạy với chế độ BatchNorm. Kết quả đủ để thiết kế R02 kiểm định nguồn gốc của hiện tượng, còn lợi ích của BGC vẫn là giả thuyết.

## Điều kiện đo

Ảnh PlantVillage color ở 96×96 px, 38 lớp, subset cố định 304 ảnh train và 152 ảnh validation, batch 16, CE/Adam và 9 epoch. Theo dõi batch 1, 9 và 17 mỗi epoch. Hai mô hình dùng seed 11, 23, 37, 53, 71. SimpleCNN khởi tạo ngẫu nhiên. MobileNetV2 dùng ImageNet V2, freeze backbone 2 epoch rồi fine-tune toàn bộ. SimpleCNN chạy CPU, MobileNetV2 chạy Metal/MPS trên Apple M1 Pro 32 GB, PyTorch 2.15.0 và torchvision 0.29.2. Thiết bị MobileNetV2 được đổi vì CPU chậm, trước khi có run MobileNetV2 hoàn chỉnh. [Cấu hình đã khóa](../../../results/12_boundary_gradient_audit/configs/run_config.json) · [Ghi chú thiết bị](../../../results/12_boundary_gradient_audit/configs/EXECUTION_NOTE.md)

Split cũ có 4.940 nhóm lá đã định danh cắt qua nhiều partition, mặc dù đường dẫn ảnh rời nhau. R01 tạo split 43.440/5.432/5.433 ảnh train/validation/test, gom dHash đã kiểm kê, SHA-256 trùng nội dung, tên chuẩn hóa và ID lá trước khi chia. Không phát hiện nhóm đã biết giao split R01. Có 13.815 ảnh chưa ánh xạ được ID lá, nên vẫn có thể bỏ sót quan hệ cùng lá hoặc ảnh gần trùng. Test được giữ riêng trong mọi đánh giá. [Khảo sát repository](R01_REPOSITORY_AUDIT.md) · [Kiểm kê split](../../../results/12_boundary_gradient_audit/configs/split_audit.json)

## Research Gates

| Gate | SimpleCNN | MobileNetV2 |
|---|---|---|
| **1. Đúng đắn** | Đạt. 540 quan sát train khớp Autograd theo dung sai; on/off bằng nhau từng phần tử qua hai bước Adam trên batch ảnh thật. | Đạt. 5.460 quan sát train khớp Autograd theo dung sai; kết quả on/off bằng nhau từng phần tử qua hai bước Adam trên MPS. |
| **2. Tồn tại** | Đạt. 90/540 quan sát hợp lệ có cosine < −10⁻⁶. Tỷ lệ seed trung bình 16,67%, CI 95% 11,46–21,87%. | Đạt. 1.882/1.890 hợp lệ có cosine < −10⁻⁶. Tỷ lệ 99,58%, CI 95% 99,03–100%. |
| **3. Độ lớn** | Chưa đạt. 19/540 quan sát đáp ứng đồng thời cosine < −10⁻⁶ và góc ≥10°. Tỷ lệ 3,52%, CI 95% 1,63–5,41%. Một seed vượt mốc 5%. | Đạt. 1.881/1.890 đáp ứng hai điều kiện. Tỷ lệ 99,52%, CI 95% 99,04–100%. Cả 5 seed vượt mốc 5%. |
| **4. Độ lặp lại** | Đạt tiêu chí lặp về tồn tại. Cả 5 seed có xung đột ở 3 tầng và 3 giai đoạn lịch chính. | Đạt. Cả 5 seed có xung đột ở 18 tầng có padding và 3 giai đoạn trainable đã đo. |

Mỗi tỷ lệ được tính theo seed rồi lấy trung bình của 5 seed. Bảng công bố SD mẫu, phân vị 10/50/90 và CI t 95% giữa seed. Ví dụ SD của tỷ lệ xung đột là 4,19 điểm phần trăm ở SimpleCNN và 0,44 điểm ở MobileNetV2. Các seed dùng chung mẫu ảnh, nên CI phản ánh độ biến thiên theo seed trong thiết kế này. Một quan sát chỉ vào mẫu số xung đột khi chuẩn của cả hai gradient > 10⁻¹². [Đề cương](R01_RESEARCH_PROTOCOL.md) · [Bảng khoảng tin cậy](../../../results/12_boundary_gradient_audit/tables/architecture_intervals.csv) · [Kết quả từng seed](../../../results/12_boundary_gradient_audit/tables/seed_gates.csv)

Gate 1 ban đầu qua 27 kiểm thử độc lập về tọa độ tap, Autograd tách vùng, gradient accumulation, depthwise/grouped, các padding mode và tính bất biến qua 4 bước Adam có BatchNorm, Dropout và activation in-place. Trong thực nghiệm chính, sai số L2 tuyệt đối lớn nhất là 4,88×10⁻⁶ ở SimpleCNN và 7,11×10⁻⁶ ở MobileNetV2. Sai số tương đối lớn nhất lần lượt là 4,90×10⁻⁶ và 1,03×10⁻⁶. Mọi quan sát qua dung sai hỗn hợp theo chuẩn Autograd. Bộ kiểm thử bàn giao có 29 ca, gồm thêm hai ca gradient bằng 0 và triệt tiêu hoàn toàn. [Cơ sở toán học](R01_MATHEMATICAL_FOUNDATION.md) · [Log kiểm thử trước thực nghiệm](../../../results/12_boundary_gradient_audit/logs/exp01_pytest.log) · [Log kiểm thử bàn giao](../../../results/12_boundary_gradient_audit/logs/exp01_final_pytest.log) · [Sai số theo thực nghiệm](../../../results/12_boundary_gradient_audit/tables/reconstruction.csv)

## Tầng, cấu trúc kernel và hình học

- **SimpleCNN.** `features.0` có tỷ lệ toàn tầng cao nhất (30,37%), sau đó `features.4` (20,74%), `features.8` (15,56%) và `features.12` (0%). `features.8` có tỷ lệ vừa xung đột vừa lệch ≥10° cao nhất (12,59%), trong khi `features.0` và `features.4` cùng 0,74%. Ở `features.12`, kênh 73 vẫn có 26,67% xung đột cục bộ qua 135 lần đo. Trên toàn SimpleCNN có 450 quan sát cosine toàn tầng không âm nhưng có ít nhất một kernel xung đột. [Tổng hợp theo tầng](../../../results/12_boundary_gradient_audit/tables/layer_geometry.csv) · [Tổng hợp theo kênh](../../../results/12_boundary_gradient_audit/tables/channel_layer_summary.csv)
- **MobileNetV2.** Stem standard đạt 94,29% xung đột. Depthwise đạt 99,89%, trong đó 16/17 tầng có xung đột ở mọi batch hợp lệ. Cả ba nhóm độ sâu đều trên 99%. 34 tầng 1×1 pointwise có padding 0, nên vùng boundary rỗng và cosine không xác định. Có 1.560 hàng frozen trong hai epoch đầu, với trạng thái được ghi ngay trong dữ liệu. [Kết quả theo loại kernel](../../../results/12_boundary_gradient_audit/tables/kernel_type_intervals.csv) · [Kết quả theo độ sâu](../../../results/12_boundary_gradient_audit/tables/depth_intervals.csv)
- **Tỷ lệ padding.** Với MobileNetV2, phần vị trí output chạm padding trải từ 4,12% đến 88,89%, còn phần tap ngoài input từ 1,38% đến 39,51%. Spearman mô tả giữa tỷ lệ xung đột theo tầng và mỗi tỷ lệ padding là +0,067 ở MobileNetV2 và −1,00 ở SimpleCNN. Tương quan với số vị trí output lần lượt là −0,065 và +1,00. Tỷ lệ MobileNetV2 dồn sát trần, còn SimpleCNN chỉ có 4 tầng; padding, độ sâu và độ phân giải cùng thay đổi. [Tương quan hình học](../../../results/12_boundary_gradient_audit/tables/geometry_correlations.csv)

## Độ lớn và diễn biến

Trong các quan sát xung đột, trung vị góc lệch gộp của SimpleCNN là 5,53°, trung vị tỷ lệ chuẩn boundary trên tổng hai chuẩn là 8,81% và phần triệt tiêu là 8,88%. MobileNetV2 lần lượt đạt 45,90°, 44,31% và 40,42%. Trong 90 xung đột SimpleCNN có 71 quan sát góc dưới 10°. Có thêm 188 quan sát SimpleCNN cosine không âm nhưng góc lệch ≥10°, cho thấy độ lệch hướng và dấu tích vô hướng đo hai thuộc tính khác nhau. Hướng ở đây là hướng gradient loss trước các bước thích nghi và tích lũy moment của Adam. [Phân bố chuẩn](../../../results/12_boundary_gradient_audit/figures/05_boundary_vs_interior_gradient_norm.png) · [Phân bố mức triệt tiêu](../../../results/12_boundary_gradient_audit/figures/06_gradient_cancellation_distribution.png) · [Phân bố góc](../../../results/12_boundary_gradient_audit/figures/07_update_direction_deviation.png)

Theo đầu/giữa/cuối lịch 9 epoch, SimpleCNN có tỷ lệ trung bình 20,00% / 18,33% / 11,67%, còn MobileNetV2 là 100% / 99,38% / 99,63%. Giai đoạn đầu của MobileNetV2 chỉ có conv trainable ở epoch 3. Không run chính nào đạt tiêu chí gần hội tụ dựa trên độ thay đổi của ba val-loss cuối. Ở checkpoint lịch sử SimpleCNN 128 px, `features.0` có 7/19 quan sát xung đột, ba tầng khác 0/19 và không có sự kiện lệch ≥10° ở bất kỳ tầng nào. Checkpoint có nguồn split cũ và được probe ở eval mode trên giao train, nên là một tình huống quan sát riêng. [Bảng theo giai đoạn](../../../results/12_boundary_gradient_audit/tables/stage_intervals.csv) · [Probe checkpoint](../../../results/12_boundary_gradient_audit/tables/historical_checkpoint.csv)

Lịch thăm dò 36 epoch với seed 11 và batch quan sát số 9 cho phép kiểm tra sát hội tụ. MobileNetV2 đạt quy tắc tại epoch 36. Hai thay đổi tương đối của val-loss là 0,39% và 0,65%, dưới ngưỡng 2%. Tại epoch 25–36, có 214/216 quan sát vừa xung đột vừa lệch ≥10°, với góc trung vị 43,91°. SimpleCNN chưa đạt quy tắc (2,72% và 0,26%). Ở phần cuối có 7/48 xung đột, 0/48 vượt ngưỡng lệch 10°. Đây là bằng chứng bổ sung từ một seed. [Thiết kế lịch bổ sung](../../../results/12_boundary_gradient_audit/configs/STAGE_FOLLOWUP_NOTE.md) · [Tổng hợp lịch 36 epoch](../../../results/12_boundary_gradient_audit/tables/long_schedule_stages.csv)

## Thăm dò padding và phản biện

Với SimpleCNN seed 11, giữ khởi tạo, batch, kiến trúc và lịch train, Zero/Reflect/Replicate có xung đột lần lượt 16/108 (14,81%), 4/108 (3,70%) và 8/108 (7,41%). Số sự kiện vừa xung đột vừa lệch ≥10° lần lượt là 2, 0 và 1. Phép so sánh chỉ có một seed và trên SimpleCNN, kiến trúc chưa qua Gate 3. [Bảng so sánh padding](../../../results/12_boundary_gradient_audit/tables/padding_seed_summary.csv) · [Biểu đồ EXP07](../../../results/12_boundary_gradient_audit/figures/14_exploratory_padding.png)

Sau khi xem kết quả, một chẩn đoán bổ sung giữ cố định trọng số khởi tạo, batch thật, seed 11, padding zero và tắt Dropout ở cả hai điều kiện. CPU và MPS đều có xung đột ở 18/18 tầng khi BatchNorm dùng thống kê batch, so với 2/18 khi dùng running statistics. Cosine lệch tối đa 0,00162 giữa backend. Khi BatchNorm train, trung vị tỷ số \(|\langle G_I+G_B,W\rangle|/(|\langle G_I,W\rangle|+|\langle G_B,W\rangle|)\) là 0,000286 trên cả hai backend, so với khoảng 0,988 khi BatchNorm eval. Kết quả phù hợp với khả năng BatchNorm làm triệt tiêu thành phần gradient cùng phương với trọng số, nhưng phép chuyển chế độ cũng đổi activation và loss. Một snapshot chưa xác định được cơ chế chi phối suốt fine-tuning. [Dữ liệu chẩn đoán từng tầng](../../../results/12_boundary_gradient_audit/tables/exploratory_backend_bn_probe.csv)

Các diễn giải cạnh tranh còn mở gồm thống kê BatchNorm, kích thước/stride của receptive field, trọng số ImageNet, phân bố nền và mép lá sau resize, vị trí trong mạng, cũng như sự khác nhau giữa optimizer stage và backend. Bộ ảnh kiểm soát và subset cân bằng 8 ảnh/lớp hạn chế khái quát hóa sang phân bố thực địa. Xung đột có thể đi cùng các ràng buộc chuẩn hóa hữu ích và dấu cosine không xác định tác động đến chất lượng dự đoán. [Tài liệu liên quan có DOI](R01_RELATED_WORK.md)

## Chi phí

| Cấu hình | Tắt / bật, ms mỗi step | Overhead thời gian | Chênh peak RSS |
|---|---:|---:|---:|
| SimpleCNN CPU | 47,26 / 85,22 | +84,98% | +34,06 MiB |
| MobileNetV2 MPS | 44,77 / 242,04 | +440,65% | +9,09 MiB |

Dùng trung vị của 3 cặp tiến trình, mỗi lần gồm 2 bước warm-up và 8 bước đo, observer thu mọi step trong benchmark. Chênh peak RSS dao động −8,30 đến +47,66 MiB với SimpleCNN và −22,92 đến +56,41 MiB với MobileNetV2. MPS driver memory đo cuối bước có chênh lệch trung vị +9,98 MiB, chỉ là snapshot sau bước. Chi phí thực nghiệm chính thấp hơn tỷ lệ đo mọi bước về tần suất quan sát (3/19 batch mỗi epoch). [Các cặp benchmark](../../../results/12_boundary_gradient_audit/tables/benchmark_pairs.csv) · [Biểu đồ chi phí](../../../results/12_boundary_gradient_audit/figures/13_observer_time_and_memory_overhead.png)

## Quyết định về R02

**Tiếp tục R02 dưới dạng kiểm định cơ chế.** Hiện tượng đủ lớn và lặp lại trong cấu hình MobileNetV2 đã fine-tune, còn SimpleCNN chưa đạt ngưỡng thực tiễn. R02 nên thiết kế các đối chứng tách BatchNorm, khởi tạo và hình học padding trên cùng kiến trúc, rồi xác nhận trên lịch huấn luyện dài hơn, nhiều độ phân giải và split độc lập. Đích kiểm định là nguyên nhân hình thành xung đột và quan hệ với metric validation/holdout. R01 chưa cung cấp bằng chứng rằng hiệu chỉnh gradient sẽ cải thiện độ chính xác.

[Notebook](../../../notebooks/12_boundary_gradient_audit.ipynb) · [Dữ liệu, biểu đồ và hướng dẫn tái lập](../../../results/12_boundary_gradient_audit/reports/R01_ARTIFACTS.md)
