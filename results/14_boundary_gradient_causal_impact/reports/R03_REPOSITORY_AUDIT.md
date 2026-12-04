# R03 — Kiểm toán trước thực nghiệm

R01 tách gradient trọng số Conv2d theo vị trí output có receptive field lấy tap ngoài input. Hook giữ nguyên grad Autograd và được kiểm thử trên các kiểu padding, grouped/depthwise cùng các trường hợp gradient rỗng. R02 chiếu theo từng kernel trong float64, đo cùng forward khi detach mean/variance và xác nhận residual tangent 95,56% trong cấu hình MobileNetV2. Gate 5 về hiệu năng R02 chưa đạt. [R01](../../../docs/research/bgc/R01_FINAL_REPORT.md) · [R02](../../../docs/research/bgc/R02_FINAL_REPORT.md)

| Kiểm tra | Hệ quả cho R03 |
|---|---|
| Projection | Dùng từng hàng kernel W, kể cả grouped. Kernel W=0 không có phương radial. Kiểm tra cả tính trực giao toán học lẫn bước thực sự sau khi ghi tham số float32. |
| BatchNorm | Với variance nhỏ, epsilon làm yếu bất biến scale. R02 đổi Jacobian đồng thời ở mọi BN, nên khó lấy riêng hiệu ứng cục bộ. EXP01 khóa forward ở từng epsilon và đặt đối chứng sau từng convolution đích. |
| Optimizer | Checkpoint R02 chứa state dict mô hình nhưng không có moment Adam. R03 dùng chúng cho snapshot normalization. Đối chứng cập nhật dùng checkpoint R03 có model, optimizer, epoch và seed đã lưu. Adam precondition từng tọa độ và dùng moment, nên việc giữ radial của raw gradient chưa đủ để giữ radial của bước thực. |
| So sánh normalization | GroupNorm R02 thay forward, running stats và điều kiện transfer ImageNet. Hiệu năng yếu của lần train đó không quy được cho một biến về xung đột. R03 so sánh hai cơ chế Jacobian cùng forward ở EXP01 và can thiệp một bước dung lượng cố định tại cùng root ở EXP02. |
| Dataset | Manifest R01 phân nhóm theo lá, tên và duplicate; 13.815 ảnh chưa có ID lá. R03 loại mọi group đã xuất hiện trong subset R02 và mọi group test R01, rồi chia bốn fold theo group cho development update/probe và confirmation update/probe. Kiểm tra lại SHA-256 và group không giao nhau. |
| Đơn vị độc lập và công suất | Layer, kernel, checkpoint và batch được lồng trong seed. R03 dùng hai bộ seed rời nhau. Tập con train mở rộng, và mỗi root có probe từ các group chưa được checkpoint train sử dụng. |

Không có dataset thứ hai được chuẩn bị trong workspace. SimpleCNN là kiến trúc xác nhận bổ sung. Apple M1 Pro và GPU Metal đã chạy được observer ở R01/R02. Các artifact R03 dùng notebook số 14 và cây kết quả độc lập.
