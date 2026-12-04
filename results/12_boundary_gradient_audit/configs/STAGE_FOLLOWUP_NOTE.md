# EXP04 bổ sung — Kiểm tra lịch dài hơn

Ghi trước khi chạy EXP04 bổ sung, sau khi thấy 10/10 run chính không đạt tiêu chí gần hội tụ đã đăng ký. Đây là kiểm tra thăm dò riêng, không đổi gate hoặc thay run nào ở EXP02–06.

Giữ seed 11, dữ liệu, split, lịch freeze, optimizer, kích thước đầu vào và thiết bị của mỗi kiến trúc. Chạy lại từ khởi tạo đến epoch 36 và quan sát batch 9 ở mỗi epoch để giới hạn chi phí. Định nghĩa ba giai đoạn epoch 1–12, 13–24 và 25–36. Xét cặp thay đổi tương đối giữa ba val-loss cuối theo rule ≤2% của đề cương gốc. Báo đạt hoặc không đạt ở epoch 36, kèm số liệu diễn biến từng epoch. Một seed trên mỗi kiến trúc chỉ có ý nghĩa thăm dò.
