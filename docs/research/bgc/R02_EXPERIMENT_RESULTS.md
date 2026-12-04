# R02 — Kết quả thực nghiệm

## Đơn vị phân tích

Cả hai kiến trúc và các cặp kiểm soát chạy trên Apple M1 Pro MPS, torch 2.15.0, float32. Tập con dùng 304 ảnh train và 152 validation. Mỗi seed có hai batch probe 8 ảnh; cặp ghép giữ cùng ảnh và thứ tự. Kết quả báo trung bình giữa 5 seed và CI t 95%. Các bảng lưu SD qua seed, số cặp hợp lệ, chênh tuyệt đối và Cohen d_z của chênh ghép cặp. Tỷ lệ xung đột chính dùng cosine < −10⁻⁶. Trường hợp chuẩn ≤10⁻¹² ghi cosine không xác định. [Cấu hình](../../../results/13_boundary_gradient_mechanism/configs/plan.json) · [Định nghĩa và ngưỡng](R02_RESEARCH_PROTOCOL.md)

## EXP01 · Cô lập đường đạo hàm BatchNorm

| Arm với affine gốc | MobileNetV2 | SimpleCNN |
|---|---:|---:|
| Batch stats, đầy đủ | 99,44% | 15,00% |
| Chỉ mean có đạo hàm | 91,11% | 15,00% |
| Chỉ variance có đạo hàm | 17,22% | 12,50% |
| Detach cả hai | 27,78% | 7,50% |
| Running stats | 10,56% | 12,50% |

Các arm dùng batch stats có cùng checksum output của từng normalization, logits và loss trong mỗi nhóm affine. Ở MobileNetV2, chênh live − detach là **71,67 điểm phần trăm** (CI 95% 64,19–79,14; d_z = 11,90; 5/5 seed cùng chiều). Chỉ giữ đường mean khôi phục phần lớn xung đột trong cấu hình này. Chênh live − mean-only là 8,33 điểm (2,88–13,79), và live − variance-only là 82,22 điểm (76,45–87,99). Tỷ lệ xung đột là một hàm phi tuyến của gradient và các đường đạo hàm còn hợp thành qua nhiều tầng, nên không cộng các chênh này để diễn giải đóng góp riêng. Với affine identity, hiệu ứng MobileNetV2 vẫn là 77,78 điểm (69,69–85,87). SimpleCNN chỉ chênh 7,50 điểm (−16,04–31,04). Affine thừa hưởng của SimpleCNN tại khởi tạo đã là identity. [Bảng EXP01](../../../results/13_boundary_gradient_mechanism/tables/exp01_batchnorm_intervals.csv) · [Hiệu ứng ghép cặp](../../../results/13_boundary_gradient_mechanism/tables/paired_effect_intervals.csv)

## EXP02 · Phần còn lại ngoài phương trọng số

Ở MobileNetV2 BN live, cả hai thành phần radial xung đột ở 100% quan sát toàn tầng hợp lệ. Trung bình các trung vị seed của tỷ số chuẩn radial tổng trên tổng hai chuẩn radial là 0,000706. Điều này phù hợp với ràng buộc scale của Conv–BatchNorm. Sau khi chỉ giữ tangent theo từng kernel, 96,67% quan sát vẫn xung đột và **95,56%** vẫn vừa xung đột vừa lệch ≥10° (CI 95% 90,93–100%). Phần tangent giữ khoảng 94,68% chuẩn interior và 93,43% chuẩn boundary theo trung bình các trung vị seed. Cùng phép chiếu ở arm detach cả hai moment cho 36,11% sự kiện. Chênh này cho thấy moment-gradient thay đổi cả hướng vuông góc với W. Hướng radial bị triệt tiêu mạnh có thể tạo góc lớn dù vector tổng radial rất nhỏ, nên đọc góc radial cùng norm. [Tóm tắt projection](../../../results/13_boundary_gradient_mechanism/tables/exp02_projection_intervals.csv) · [Tách theo đường moment](../../../results/13_boundary_gradient_mechanism/tables/exp02_bn_routes_intervals.csv)

## EXP03 · Loại normalization

Cùng snapshot MobileNetV2, tỷ lệ xung đột là 99,44% với BN, 42,22% với GN, 98,89% với IN và 31,11% khi chỉ áp affine. Chênh BN − GN là 57,22 điểm (36,30–78,15), BN − IN là 0,56 điểm (−2,33–3,44). Ở SimpleCNN, IN tăng tỷ lệ lên 87,50% so với 15,00% với BN. Các kết quả phù hợp với vai trò của thống kê không gian theo từng kênh: cả BN và IN có thể tái tạo xung đột cao, trong khi IN không gộp các ảnh của batch. Thay normalization thay đổi cả forward, nên đây là bằng chứng đối chiếu với EXP01. [Bảng EXP03](../../../results/13_boundary_gradient_mechanism/tables/exp03_normalization_intervals.csv)

Trong huấn luyện MobileNetV2 12 epoch, Macro F1 validation trung bình là 0,6695 với BN và 0,00135 với GN. Chênh ghép cặp BN − GN là +0,6681 (CI 95% 0,6289–0,7074; d_z = 21,13). Accuracy lần lượt 69,34% và 2,63%, chênh +66,71 điểm (63,12–70,30). Đây là kết quả âm của pipeline chuyển trọng số ImageNet sang GN với cùng LR 10⁻⁴ và affine thừa hưởng. Việc GN cho xung đột thấp hơn đồng thời với validation suy giảm cho thấy xung đột thấp không đủ để dùng làm tiêu chí chất lượng. [Bảng hiệu năng ghép cặp](../../../results/13_boundary_gradient_mechanism/tables/training_quality_intervals.csv)

## EXP04 · Padding và tương tác với BatchNorm

MobileNetV2 zero/reflect/replicate lần lượt có tỷ lệ xung đột 99,44% / 100% / 99,44% ở BN live và 27,78% / 22,78% / 24,44% ở arm detach. Tương tác ghép cặp reflect so với zero là +5,56 điểm (CI −9,87–20,98) và replicate so với zero là +3,33 điểm (−1,16–7,83). Hiệu ứng qua moment lớn ở cả ba padding, còn CI tương tác chứa 0. SimpleCNN có tỷ lệ BN live 15,00% / 15,00% / 7,50%; phạm vi CI rộng. [Bảng EXP04](../../../results/13_boundary_gradient_mechanism/tables/exp04_padding_intervals.csv) · [Biểu đồ padding](../../../results/13_boundary_gradient_mechanism/figures/04_padding_batchnorm.png)

## EXP05 · Cấu trúc convolution đối chứng

Standard, grouped và depthwise có cùng 16→16 kênh, lưới 24×24, kernel 3×3, stride 1, padding 1 và chuẩn L2 của kernel đầu ra. Với BN live, tỷ lệ tương ứng là 0%, 10% và 40%; ở arm detach đều 0%. Chênh depthwise − standard là 40 điểm với CI −11,94–91,94. Kết quả cho thấy khả năng nhạy với connectivity nhưng độ phân giải thống kê của block thử nghiệm còn thấp. Cùng norm trọng số cũng chưa bảo đảm cùng phổ activation giữa các group. [Bảng EXP05](../../../results/13_boundary_gradient_mechanism/tables/exp05_groups_intervals.csv)

## EXP06–07 · Khởi tạo, checkpoint và hình học

Xung đột MobileNetV2 xuất hiện ngay với random initialization, 95,56% ở BN live và 41,11% khi detach. ImageNet V2 cho 99,44% và 27,78%. Ở 5 checkpoint BatchNorm cuối epoch 12, tỷ lệ live/detach là 100% / 19,44%. Chênh 80,56 điểm (CI 73,66–87,45; d_z = 14,50; 5/5 seed cùng chiều). Hiệu ứng có trước fine-tuning và tái lập sau fine-tuning.

Cùng trọng số ImageNet và ảnh, tỷ lệ ở BN live là 99,44% / 100% / 100% tại 96/128/224 px. Chênh live − detach là 71,67 / 77,22 / 75,56 điểm. Cả 5 seed cùng chiều tại từng độ phân giải. Với tỷ lệ sát trần, Spearman theo layer không có đủ biến thiên ở một số arm. File geometry ghi riêng tỷ lệ vị trí có tap ngoài, tỷ lệ tap ngoài, độ sâu và H×W. [Bảng EXP06](../../../results/13_boundary_gradient_mechanism/tables/exp06_initialization_intervals.csv) · [Bảng EXP07](../../../results/13_boundary_gradient_mechanism/tables/exp07_resolution_intervals.csv) · [Geometry](../../../results/13_boundary_gradient_mechanism/tables/layer_geometry.csv)

## EXP08 · Lịch huấn luyện và liên hệ hiệu năng

Tỷ lệ xung đột BatchNorm đầu/giữa/cuối lịch 12 epoch lần lượt là 99,72% / 100% / 99,72%, còn GroupNorm là 41,67% / 43,61% / 41,39%. Validation CE BatchNorm giảm trong khi conflict rate sát trần, làm Spearman không xác định ở 3/5 seed. GroupNorm có accuracy validation hầu như cố định, nên tương quan với accuracy cũng không xác định ở 3/5 seed. Không metric nào qua tiêu chí Gate 5 ở dữ liệu thô hoặc sau lấy sai phân. Cả 5 run GN đều đạt tiêu chí plateau loss ở cuối lịch dù chưa học được phân loại hữu ích.

Lịch BatchNorm 36 epoch seed 11 đạt accuracy 79,61%, Macro F1 0,7773 và validation CE 0,8711. Cả 54 quan sát hợp lệ ở epoch 34–36 đồng thời xung đột và lệch ≥10°. Hai thay đổi tương đối cuối là 2,013% và 0,185%. Lần đầu nhỉnh hơn ngưỡng 2%, nên cửa sổ cuối chưa đạt tiêu chí gần hội tụ đăng ký. Khi áp cùng quy tắc cho mọi cửa sổ ở phần cuối lịch, các cửa sổ kết thúc tại 26, 30, 31, 32, 33 và 34 có độ thay đổi trong ngưỡng. Tỷ lệ xung đột tại những mốc này từ 94,44% đến 100%. Đây là chẩn đoán ổn định cục bộ, không thay kết luận về cửa sổ cuối. [Lịch huấn luyện](../../../results/13_boundary_gradient_mechanism/tables/training_history.csv) · [Tương quan theo run](../../../results/13_boundary_gradient_mechanism/tables/trajectory_correlation_intervals.csv) · [Cửa sổ ổn định](../../../results/13_boundary_gradient_mechanism/tables/training_stability_windows.csv)

[Kết quả tái lập và cách đọc raw data](../../../results/13_boundary_gradient_mechanism/reports/R02_REPRODUCIBILITY.md)
