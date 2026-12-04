# R03 — Phản biện

## Phạm vi nhân quả

Checkpoint, optimizer state, batch, giá trị BN dùng cho eval và mọi bước ở tham số ngoài layer đích giữ chung trong một case. Điểm khác biệt được kiểm soát là hướng update tangent tại layer đích. Khớp norm/radial sau optimizer loại nhiễu đơn giản do giảm LR. Control random còn kiểm tra liệu xoay hướng có cấu trúc có lợi hơn xoay ngẫu nhiên cùng độ lệch. Đối chứng này không đại diện can thiệp nhiều layer cùng lúc, LR lớn hơn, loss khác hoặc tích lũy gradient qua nhiều bước.

Trong EXP01, local detach và downstream detach đều có thể thay hướng adjoint mà không đổi loss. Hiệu ứng tại depthwise giữa và tương tác tại depthwise cuối cho thấy cơ chế không giống nhau qua layer. Residual ở stem sau khi detach cả hai đường có thể liên quan tới dữ liệu, đường gradient không qua BN hoặc cấu trúc receptive field. Thiết kế chỉ đổi phần đạo hàm qua thống kê BN tại vị trí định trước, nên chưa định danh một nguyên nhân duy nhất cho residual. Đổi epsilon là phép độ nhạy có thay forward.

## Độ nhạy và các trường hợp âm

Hiệu ứng trung bình chính rất gần 0 so với ngưỡng định trước dù phép can thiệp đổi hướng bước rõ ràng. Những CI hẹp trong thiết kế ghép cặp không phản ánh các kiến trúc hoặc lịch chưa đo. Thay đổi probe nhỏ ở 224 px có CI âm và giảm interior làm CE tăng trên batch train, nhưng độ lớn thấp hơn ngưỡng thực tiễn và các đối chiếu là phụ. Probe 32 ảnh theo seed hữu ích cho ghép cặp CE, ít nhạy với thay đổi accuracy/F1 của một bước. Float32 cũng giới hạn đọc chênh lệch dưới cỡ micro-nat.

Gradient variance là ước lượng hai batch train riêng tại cùng root. Nó trộn sự khác nhau do mẫu và BN batch stats. Predictor chỉ có 45 trạng thái development và 45 confirmation lồng trong 5 seed mỗi nhóm. Feature geometry còn đồng tuyến với độ sâu, nên hệ số Ridge và tương quan mô tả không xác lập cơ chế.

## Giới hạn khái quát và quyết định

Cohort xác nhận loại nhóm đã thấy ở R01/R02 và nhóm test R01, có seed, checkpoint và probe riêng. Cả hai cohort vẫn đến từ PlantVillage; 625 ảnh đã chọn chưa có ID lá upstream. Kết quả ở SimpleCNN là kiểm tra kiến trúc chứ chưa có dataset chụp thực địa. Phụ thuộc vào training subset còn trộn với khác biệt cohort. R03 không chạy dài hạn theo quy tắc dừng, nên không ngoại suy chênh trung bình một bước thành hệ quả 100 bước.

Kết quả cho phép tiếp tục khảo sát cơ chế normalization và adjoint cục bộ, đồng thời dừng mở rộng hiệu chỉnh gradient trong thiết kế hiện tại. [Quyết định](R03_FINAL_REPORT.md)
