# R02 — Phản biện kết quả

## Kết luận đứng vững dưới đối chứng nào?

EXP01 giữ nguyên đầu ra từng BN, logits, loss, trọng số và ảnh trong mỗi cặp. Chênh thay một đường tính đạo hàm chỉ ra đóng góp của mean và variance vào tín hiệu quan sát tại snapshot. Train/eval đổi giá trị moment nên mức chênh từ phép đo đó không quy trực tiếp cho Jacobian. Áp detach đồng thời ở nhiều tầng làm thay đổi cả adjoint đi xuống trước khi observer đo từng Conv2d. EXP05 dùng một BN trực tiếp sau một convolution để bổ sung đối chứng cục bộ, với khoảng tin cậy rộng qua năm seed. [Giao thức](R02_RESEARCH_PROTOCOL.md) · [Bảng hiệu ứng](../../../results/13_boundary_gradient_mechanism/tables/paired_effect_intervals.csv)

Xung đột radial phù hợp với bất biến scale và phép cộng gradient. Dù vậy, điều kiện trực giao theo W chỉ bỏ một hướng trên mỗi kernel. Tỷ lệ tangent cao ở MobileNetV2 và mức hạ khi bỏ đạo hàm moment cho thấy cơ chế normalization còn tác động theo các phương khác. Mean-centering phân phối lại adjoint qua batch và không gian, và dấu dot có thể thay đổi giữa hai vùng đáp ứng cùng một loss. Số liệu hiện tại chưa quy phần tangent còn lại cho một yếu tố duy nhất. Trong BN detach, tangent vẫn có 36,11% sự kiện xung đột và lệch ≥10°, và các liên hệ riêng với padding/geometry có CI rộng hoặc bị bão hòa. [Cơ sở toán học](R02_MATHEMATICAL_FOUNDATION.md) · [EXP02](../../../results/13_boundary_gradient_mechanism/tables/exp02_projection_intervals.csv)

## Các cách diễn giải cạnh tranh

- Residual có thể phản ánh đặc trưng nội dung ảnh, phương hướng gradient từ tầng sâu hoặc topology của mạng. Việc giữ cùng ảnh ở ba độ phân giải thiết lập đối chứng resize, nhưng đồng thời đổi kích thước feature map, receptive field tương đối và độ chi tiết. Blur/chi tiết ảnh và geometry cần tách thêm.
- Tỷ lệ chuẩn hóa theo kênh rất cao với IN cả trên SimpleCNN. Đây là bằng chứng chống cách quy hiện tượng chỉ cho zero padding, ImageNet hoặc depthwise. IN và GN thay cả kích hoạt, tính phụ thuộc giữa kênh và Jacobian. Nó không thay thế được đối chứng cùng forward.
- Ở EXP05, groups thay mật độ kết nối và phân bố activation theo kênh dù geometry, head và norm kernel được giữ. Mỗi seed chỉ có hai quan sát toàn tầng. CI rộng không cho phép xem mức 40% depthwise là ước lượng phổ quát.
- Phép chiếu đo hình học Euclid tại cùng tọa độ W. Giá trị góc phụ thuộc norm, nhất là khi tổng radial gần 0. Thay đổi quan sát trong không gian tangent chưa phải đo update sau Adam, độ cong loss, độ ổn định khi fine-tune hoặc hiệu quả ngoài PlantVillage.
- Khoảng tin cậy phản ánh độ biến thiên qua 5 seed trên một split. Nhiều layer, kernel hoặc các batch chung dữ liệu không làm tăng số đơn vị độc lập. Một số tỷ lệ sát 0/100% khiến CI t bị cắt biên; không diễn giải CI suy biến thành chắc chắn ngoài cấu hình.
- Test chỉ được dùng để kiểm tra metadata. Chưa có replication ở tập ảnh thực địa, dataset khác, hoặc split mới có tất cả ID lá. Val probe dùng một subset với lớp cân bằng gần đều và ảnh được resize.

Cả 5 run GN có accuracy cuối lịch 2,63%. Đây là trường hợp transfer cùng tham số khởi đầu ở convolution và affine, nhưng đổi phân phối activation trong một backbone học với BN. LR cố định, dữ liệu nhỏ, và việc giữ affine thừa hưởng đều có thể hạn chế GN. Cần một thiết kế riêng nếu muốn kết luận GN yếu hơn BN nói chung. Hiện tượng plateau ở tất cả run GN cũng cho thấy tiêu chí thay đổi val-loss thấp chỉ đo ổn định cục bộ. [Bảng lịch huấn luyện](../../../results/13_boundary_gradient_mechanism/tables/training_runs.csv)

## Hàm ý cho quyết định

Các chẩn đoán cùng forward cho phép quy một phần lớn hiện tượng ở MobileNetV2 cho đạo hàm qua thống kê, nhất là mean. Chúng đồng thời bác bỏ cách giải thích chỉ dựa vào projection radial. Một kết quả giảm xung đột do đổi normalization cũng mang theo thay đổi forward, running statistics và khả năng chuyển trọng số ImageNet. Các so sánh về validation không nhận dạng tác động nhân quả của xung đột. Một quyết định hướng BGC cần dựa trên residual có liên hệ ổn định với chất lượng tối ưu trong những đối chứng này. [Kết luận và quyết định](R02_FINAL_REPORT.md)
