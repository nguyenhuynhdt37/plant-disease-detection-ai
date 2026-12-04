# R02 — Cơ sở toán học

## Đạo hàm qua thống kê BatchNorm

Xét một output channel, gom batch và không gian thành m phần tử. Đặt μ = mean(x), c = x − μ, v = mean(c²), s = √(v + ε), x̂ = c/s và y = γx̂ + β. Với u = γ ∂L/∂y, đạo hàm đầy đủ là

```text
∂L/∂x = (u − mean(u) − x̂ mean(u x̂)) / s
```

Nếu detach cả μ và v, logits và loss giữ cùng giá trị nhưng ∂L/∂x = u/s. Detach chỉ v giữ phép trừ mean(u). Detach chỉ μ giữ số hạng x̂ mean(u x̂). Cả bốn arm dùng cùng thứ tự phép tính, cùng affine và cùng batch. Đối chứng running statistics cũng dùng u/s theo thống kê cố định, với forward thường khác. Với affine identity, so sánh full–detach được ghép riêng để giữ forward trong cặp.

## Ràng buộc theo phương trọng số

Nhân kernel từng output channel với α > 0 trước BatchNorm train làm tín hiệu centered tăng α và variance tăng α². Bias cố định của convolution biến mất khi lấy centered values. Khi ε = 0, normalized activation bất biến theo α, suy ra ⟨G_total, W⟩ = 0 ở kernel đó nếu loss chỉ phụ thuộc vào output qua BN. Với ε > 0, đạo hàm của x̂(α) tại α = 1 bằng x̂ ε/(v + ε). Nền tảng này dự đoán gradient tổng gần trực giao với W nếu v lớn hơn ε. Điều kiện có thể thay đổi khi weight sharing, loss trực tiếp theo W, frozen moments hoặc variance rất nhỏ.

Vì G_total = G_I + G_B, hai projection radial của G_I và G_B sẽ thường bù nhau khi G_total gần trực giao. Sự bù này chỉ ràng buộc một phương của mỗi kernel. Tích vô hướng ở không gian còn lại vẫn có thể âm. Mean centering và variance normalization tác động đến nhiều tọa độ của gradient, nên số liệu theo W không phải mô tả đầy đủ Jacobian BN.

## Phép chiếu dùng để đo

Với một vector kernel w khác 0, P(g) = (⟨g,w⟩/⟨w,w⟩)w và T(g) = g − P(g). Tính riêng G_I và G_B trong float64, theo từng output channel. Ghép các kết quả từng kênh thành vector toàn tầng để đo radial/tangent theo không gian trực tiếp. Phép đo bổ sung chiếu toàn tầng lên một vector W phẳng để so với cách gộp R01. Nếu một kernel đúng 0, quy ước P = 0 và đánh dấu không có hướng radial; T = g. Không gán cosine khi bất kỳ chuẩn nào ≤10⁻¹².

Các chỉ số dùng định nghĩa R01 trên từng vector full, radial hay tangent. Dot(full) = dot(radial) + dot(tangent). Báo norm radial và tangent, góc giữa tổng thành phần và interior tương ứng, cosine và triệt tiêu. Chiếu dùng tensor detach để phân tích. Optimizer chỉ nhận gradient Autograd gốc. [Cơ sở phân rã không gian R01](R01_MATHEMATICAL_FOUNDATION.md)
