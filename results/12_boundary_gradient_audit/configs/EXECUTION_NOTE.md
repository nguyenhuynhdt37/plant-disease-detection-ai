# Cập nhật thực thi R01 — 04/12/2026

Kế hoạch đã khóa ban đầu dùng CPU. SimpleCNN, checkpoint lịch sử và so sánh padding đã thực hiện trên CPU. MobileNetV2 trên CPU mất hơn một phút mỗi epoch fine-tuning. Đã dừng run CPU trước khi hoàn tất seed đầu tiên, theo log `mobilenetv2_cpu_stopped.log`. Chưa có bản ghi gradient hoàn chỉnh của MobileNetV2 lúc chọn thiết bị thay thế.

MobileNetV2 chạy lại từ đầu trên GPU Apple M1 Pro qua MPS cho toàn bộ năm seed. Gate 1 bổ sung dùng batch PlantVillage thật và Adam trên MobileNetV2, hai bước on/off đồng nhất từng phần tử output, loss, gradient gốc, model và optimizer. Sai số phân rã nằm trong dung sai đăng ký. Chỉ thiết bị thực thi thay đổi, theo `device_mps_validation.json`. Seed, mẫu ảnh, lịch freeze, lịch train, batch quan sát và ngưỡng gate theo cấu hình đã khóa. Tensor thống kê được chuyển về CPU float64 trước khi tính metric.

Benchmark từng mô hình chạy trên thiết bị nó dùng trong thí nghiệm chính và dùng các cặp tiến trình riêng. Chênh giữa kiến trúc có thể phản ánh cả backend CPU/MPS.
