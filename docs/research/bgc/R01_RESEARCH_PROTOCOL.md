# R01 — Đề cương và tiêu chí đánh giá trước thực nghiệm

Đóng băng trước khi đọc dữ liệu gradient PlantVillage. Cấu hình nghiên cứu ở `configs/research/r01/main.json`. RQ01–RQ05 lần lượt xét dấu tích vô hướng, phân bố theo lớp convolution, liên hệ hình học, độ lặp lại, và độ lớn ảnh hưởng trên hướng gradient loss. Phép thử định lượng dùng gộp theo seed, với batch và kênh là quan sát lồng trong một run.

| Gate | Tiêu chí đã định trước |
|---|---|
| 1. Đúng đắn | Unit test độc lập đối chiếu masked Autograd và tổng Autograd, kể cả kiểm thử chuẩn/độ lệch bằng 0. Float64 sai số theo chuẩn L2 ≤ 1e-10 + 1e-10 × chuẩn tham chiếu; float32 ≤ 5e-7 + 5e-4 × chuẩn tham chiếu. Chạy train observer on/off cùng seed và so sánh đúng từng phần tử của output, loss, gradient, state optimizer và state model. Runner dừng nếu một batch quan sát chính vi phạm dung sai float32. |
| 2. Tồn tại | Ghi sự tồn tại nếu có ít nhất một quan sát toàn tầng hợp lệ với cosine < −1e-6. Tolerance 1e-6 tách chứng cứ khỏi dấu ngay cạnh 0. Conflict rate mô tả dùng dot < 0. |
| 3. Độ lớn | Sự kiện đồng thời cosine < −1e-6 và góc lệch ≥ 10°. Ngưỡng 10° tương ứng thành phần vuông góc bằng khoảng 17% chuẩn gradient tổng. Mức phổ biến tối thiểu định trước là 5% các quan sát toàn tầng hợp lệ trên mỗi kiến trúc. Xác nhận trong cấu hình đã chạy khi cận dưới CI 95% giữa seed vượt 5%. Báo riêng độ phổ biến xung đột, góc, ratio, triệt tiêu và sự kiện đồng thời. |
| 4. Độ lặp lại | Gate tồn tại lặp nếu mỗi seed trong 5 seed có sự kiện ở ≥2 tầng có padding trên từng kiến trúc, và ở ≥2 giai đoạn có trainable conv. Độ lặp thực tiễn được báo riêng bằng tỷ lệ seed vượt 5% sự kiện Gate 3, từng kiến trúc. |

Chi tiết EXP01–07 ở [thiết kế thực nghiệm](R01_EXPERIMENT_DESIGN.md). Phân tích tầng/kênh, so sánh padding và các tương quan hình học có tính mô tả, không hồi quy để suy ra nhân quả. Giữ tất cả seed cấu hình và công bố kết quả thiếu điều kiện. R01 chỉ đo gradient, không áp dụng BGC, gradient surgery hay thay đổi trọng số từ đóng góp từng vùng.

## Tài liệu liên quan

Các DOI đã xuất bản hoặc định danh preprint được ghi trong phần tài liệu liên quan của báo cáo cuối. [Cơ sở toán học và định nghĩa metric](R01_MATHEMATICAL_FOUNDATION.md)
