# R02 — Cơ chế xung đột gradient Boundary–Interior

**Quyết định PIVOT.** Tiếp tục nghiên cứu gradient có kiểm soát normalization, với residual vuông góc trọng số là đối tượng kiểm định. Chuyển trọng tâm từ việc giảm xung đột tổng sang việc xác định residual nào có liên hệ ổn định với tối ưu hóa.

Trên MobileNetV2 ImageNet, bật đường đạo hàm qua mean và variance làm tỷ lệ xung đột tăng từ **27,78% lên 99,44%** với cùng activation, logits, loss và trọng số. Chênh **71,67 điểm phần trăm** (CI 95% 64,19–79,14; d_z = 11,90; 5/5 seed cùng chiều). Arm chỉ giữ đạo hàm qua mean đạt 91,11%, cao hơn arm chỉ variance (17,22%). Hiệu ứng lặp qua random initialization, 5 checkpoint đã fine-tune và độ phân giải 96/128/224. [Đối chứng và hiệu ứng ghép cặp](R02_EXPERIMENT_RESULTS.md#exp01--cô-lập-đường-đạo-hàm-batchnorm)

## Kết quả theo gate

| Gate | Quyết định và bằng chứng |
|---|---|
| 1. Đúng đắn | **Đạt.** 34 ca pytest pass. Các đối chứng cùng forward được xác minh checksum của output từng BN, logits và loss. Cả 20.172 quan sát gradient đầy đủ nằm trong dung sai Autograd đã định. |
| 2. Cơ chế | **Đạt cho MobileNetV2.** Đường đạo hàm qua thống kê giải thích phần lớn chênh lệch trong phép can thiệp Jacobian cùng forward. Hiệu ứng vẫn thấy khi affine là identity. SimpleCNN chỉ chênh +7,50 điểm, CI −16,04 đến +31,04. |
| 3. Residual | **Có residual đáng kể.** Sau khi bỏ thành phần song song W theo từng kernel, 95,56% quan sát MobileNetV2 BN live vẫn vừa xung đột vừa lệch hướng ≥10° (CI 90,93–100%). Arm detach còn 36,11% theo cùng cách đo. |
| 4. Độ lặp lại | **Đạt trong phạm vi cấu hình.** Live − detach cùng chiều ở cả 5 seed trên checkpoint fine-tuned (+80,56 điểm, CI 73,66–87,45) và ở cả ba độ phân giải. |
| 5. Liên hệ thực tiễn | **Chưa đạt.** Tương quan trong lịch train không qua ngưỡng đã đăng ký. GroupNorm có xung đột thấp hơn nhưng Macro F1 validation trung bình 0,00135, so với 0,6695 của BatchNorm trong thiết lập dùng trọng số ImageNet. |

[Ngưỡng đăng ký](R02_RESEARCH_PROTOCOL.md) · [Bảng gate](../../../results/13_boundary_gradient_mechanism/tables/gates.json) · [Log kiểm thử](../../../results/13_boundary_gradient_mechanism/logs/gate1_pytest.log) · [Kiểm tra artifact](../../../results/13_boundary_gradient_mechanism/logs/artifact_verification.log)

## Phần giải thích được và phần còn mở

Phép chuẩn hóa batch gần bất biến khi nhân mỗi output kernel với một hằng số dương. Hai gradient radial vì thế thường triệt tiêu trong tổng. R02 xác nhận ràng buộc này đồng thời cho thấy **tangent vẫn xung đột tại MobileNetV2** và cũng nhạy với đạo hàm qua thống kê. Do đó, chỉ loại phương radial không giải thích được hiện tượng. InstanceNorm cũng tạo tỷ lệ cao, gợi ý vai trò của normalization không gian theo kênh bên cạnh việc BN gộp nhiều ảnh. [Cơ sở toán học](R02_MATHEMATICAL_FOUNDATION.md) · [Bảng phân rã](../../../results/13_boundary_gradient_mechanism/tables/exp02_projection_intervals.csv)

Zero, reflect và replicate đều cho tỷ lệ ≥99,44% khi BN live trên MobileNetV2. Các CI tương tác padding × BN bao gồm 0. Block standard/grouped/depthwise cho tỷ lệ 0%/10%/40% dưới cùng geometry và norm kernel, với CI depthwise − standard từ −11,94 đến +91,94 điểm. R02 tìm thấy hiệu ứng của đường moment rõ hơn hiệu ứng của padding mode hoặc group count. Nguồn gốc chính xác của phần tangent còn lại sau detach vẫn chưa phân định. [Kết quả EXP04–05](R02_EXPERIMENT_RESULTS.md) · [Phản biện](R02_CRITICAL_REVIEW.md)

MobileNetV2 BatchNorm duy trì xung đột cao khi validation loss giảm qua 12 epoch. Lịch bổ sung 36 epoch có 54/54 quan sát vừa xung đột vừa lệch ≥10° trong 3 epoch cuối. Mốc cuối chưa qua tiêu chí gần hội tụ vì một trong hai thay đổi val-loss là 2,013%, so với ngưỡng 2%. Các cửa sổ ổn định cục bộ ở phần cuối lịch cũng có tỷ lệ xung đột 94,44–100%. Phân tích dựa trên một split theo nhóm, subset 304 train/152 validation, cùng thiết bị Metal cho các arm. Gate 5 giới hạn kết luận về tác động dự đoán. [Diễn biến huấn luyện](../../../results/13_boundary_gradient_mechanism/figures/08_independent_training_dynamics.png) · [Audit dữ liệu và tài nguyên](R02_REPOSITORY_AUDIT.md)

## Hướng kiểm định tiếp theo

Một nghiên cứu tiếp theo có thể tách normalization cục bộ khỏi adjoint của các tầng sau và kiểm tra residual trên nhiều dataset/split, kích thước batch và điều kiện khởi tạo. Tiêu chí tiến triển là liên hệ lặp lại với tốc độ tối ưu hoặc chất lượng validation sau khi kiểm soát xu hướng epoch và hiệu ứng kiến trúc. Tỷ lệ cosine âm đơn lẻ không đủ để quyết định hiệu chỉnh cập nhật.

[Notebook thực nghiệm](../../../notebooks/13_boundary_gradient_mechanism.ipynb) · [Raw data và cách tái lập](../../../results/13_boundary_gradient_mechanism/reports/R02_REPRODUCIBILITY.md) · [Tài liệu đã đối chiếu DOI](R02_RELATED_WORK.md)
