# R01 — Cơ sở toán học

Với input \(H\times W\), vị trí output \((i,j)\) và kernel tap \((u,v)\), tọa độ gốc là \((i s_h-p_t+u d_h, j s_w-p_l+v d_w)\). Vị trí thuộc interior nếu mọi tap đều nằm trong miền \([0,H)\times[0,W)\). Các vị trí còn lại là boundary. Mask phụ thuộc hình học và dùng chung giữa batch, group và output channel. Số tap hợp lệ tại mỗi vị trí là tích hai số tap hợp lệ theo trục. Padding 'same' chia tổng padding \(d(k-1)\) với phần dư ở cuối trục. 'valid' có padding 0.

Gọi \(D\) là đạo hàm loss theo output convolution và \(X_P\) là cách mở rộng input theo padding mode. Tại mỗi output channel \(o\), chỉ input channel trong group của \(o\) đóng góp. Gradient của trọng số \((o,c,u,v)\) là tổng \(D_{n,o,i,j} X_{P,n,c,i s_h-p_t+u d_h,j s_w-p_l+v d_w}\) trên batch và vị trí. Vì hai mask rời nhau và phủ hết output, thay \(D\) bằng hai phiên bản masked rồi cộng sẽ khôi phục gradient trọng số do Autograd tính.

Hiện thực tính hai phép `torch.nn.grad.conv2d_weight` cùng stride, dilation và groups. Với zero padding đối xứng, backend dùng padding tích hợp. Với padding bất đối xứng hoặc reflect/replicate/circular, input được mở rộng rõ ràng bằng `F.pad`. Dùng hàm kernel PyTorch giảm bộ nhớ trung gian so với unfold toàn bộ receptive field. Tensor hook trên output thu \(D\), trả về None. Autograd vẫn tự tính gradient dùng trong optimizer. Phép tính bổ sung dùng tensor detach trong ngữ cảnh không ghi đồ thị. R01 đo float32/float64 Conv2d thực, không AMP hay loss scaling. Bias và regularization trực tiếp theo trọng số nằm ngoài phân rã.

## Định nghĩa chỉ số

| Metric | Công thức hoặc đơn vị |
|---|---|
| Interior, Boundary, Total Gradient Norm | L2 của \(G_I\), \(G_B\), \(G_I+G_B\), theo loss của batch. |
| Cosine và Conflict Rate | \(G_I\cdot G_B/(\|G_I\|\|G_B\|)\). Conflict khi dot < 0. Mẫu số rate chỉ gồm quan sát có hai chuẩn > 1e-12. |
| Boundary Gradient Ratio | \(\|G_B\|/(\|G_I\|+\|G_B\|)\). Báo cáo thêm tỷ lệ trên chuẩn tổng để nhận diện triệt tiêu. |
| Position Count và Ratio | Số vị trí không gian mỗi ảnh. Boundary ratio là số vị trí biên chia tổng vị trí output. |
| Padding Element Ratio | Số tap ngoài input chia \(H_{out}W_{out}K_hK_w\). Reflect/replicate vẫn tính tap xuất phát ngoài input. |
| Gradient Norm per Position | Chuẩn gradient mỗi vùng chia số vị trí của vùng qua toàn batch. Loss CE đã reduction mean, nên chỉ số phụ thuộc batch size và reduction. |
| Gradient Cancellation | \(1-\|G_I+G_B\|/(\|G_I\|+\|G_B\|)\), trong [0,1] tới sai số số học. |
| Update Direction Deviation | Góc độ giữa \(G_I+G_B\) và \(G_I\), khi cả hai có norm > 1e-12. Đo hướng gradient loss trước các bước thích nghi của Adam. |
| Reconstruction | Chuẩn sai số tuyệt đối của \(G_I+G_B-G_{autograd}\) và tương đối trên chuẩn Autograd nếu chuẩn > 1e-12. |
| Observer overhead | Chênh lệch ms/step, % so với tắt, MiB peak RSS tiến trình trong benchmark cặp. |

Tính dot, norm và góc trên float64, clamp cosine trước acos, lưu giá trị không xác định dưới dạng trống/NaN. Mỗi output channel là một vector kernel theo input channel trong group. Các chỉ số theo kênh dùng cùng phép tính. Với shared Conv2d hoặc gradient accumulation, cộng các đóng góp theo layer qua mọi lần backward đã quan sát sau khi reset, rồi đối chiếu với grad tích lũy trong cùng cửa sổ. Tổng số vị trí được chuẩn hóa qua batch/lượt; cấu hình R01 dùng một lần gọi mỗi layer và một backward cho mỗi step.
