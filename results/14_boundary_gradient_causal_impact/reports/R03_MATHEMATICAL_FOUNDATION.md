# R03 — Cơ sở toán học và estimand

## Spatial và tangent

Observer R01 tách gradient trọng số theo receptive field output, tạo G = Gᵢ + Gᵦ. Với từng kernel w, P(g) = ⟨g,w⟩w/⟨w,w⟩ và T(g) = g − P(g). R03 dùng tᵢ = T(Gᵢ), tᵦ = T(Gᵦ). Kernel có chuẩn w bằng 0 nhận P=0. Xung đột ở một kernel cần cả hai chuẩn >10⁻¹² và cosine <−10⁻⁶. Mọi biến thể gradient giữ P(G) tại thời điểm tạo gradient đầu vào optimizer.

Đặt d = tᵢ·tᵦ ở các kernel xung đột. Các biến thể cộng vào G một trong các thay đổi sau.

| Arm | Thay đổi ở kernel đủ điều kiện |
|---|---|
| Boundary / Interior | Trừ 0,5 tᵦ / 0,5 tᵢ |
| Chiếu Boundary | Trừ d tᵢ/‖tᵢ‖² |
| Chiếu Interior | Trừ d tᵦ/‖tᵦ‖² |
| Đối xứng | Trừ 0,5(d tᵢ/‖tᵢ‖² + d tᵦ/‖tᵦ‖²) |
| Random gradient | Vector ngẫu nhiên trong tangent, cùng chuẩn với thay đổi raw của arm đối xứng |

## Bước optimizer và độ lớn

Delta gốc D₀ là thay đổi thực từ optimizer PyTorch với toàn bộ tham số và moment ở checkpoint. Dry run chạy đúng optimizer, hyperparameter group và state của riêng tham số đích trong một bản sao, để lấy D₁ khi đổi gradient. Khi tham số khác nhận cùng bước gốc, target dùng D* = P(D₀) + ‖T(D₀)‖ T(D₁)/‖T(D₁)‖. Nếu bước tangent không có hướng xác định, dùng D₀. Điều này giữ từng projection radial của D₀ và chuẩn toàn mô hình, tới dung sai sau khi ghi float32. Đây là kiểm định hướng step dưới ràng buộc, không phải chạy optimizer trên gradient thay thế một cách không ràng buộc.

Random khớp bước quay vector T(D₀) trong không gian tangent theo cùng góc của T(D*), dùng phương ngẫu nhiên trực giao với T(D₀), rồi giữ P(D₀). Vì vậy chuẩn và độ dài dây cung so với D₀ được khớp. Arm random theo chuẩn raw riêng cho biết tác động của control thiết kế trước optimizer. Với Adam, h = g/(√v̂+ε), m̂ lấy từ first moment, update loss dùng m̂/(√v̂+ε). AdamW thêm −lr × decay × W ngoài precondition. SGD Momentum dùng buffer tổng hợp. So sánh chéo optimizer chịu điều kiện LR và trạng thái lịch sử.

Endpoint là loss probe native trừ loss probe của arm, tính trên cùng dữ liệu và root. Một bước đối xứng có thể không cải thiện dù cosine tăng, vì raw negative gradient là hướng dốc nhất bậc nhất của loss trên batch update trong SGD với metric Euclid, còn probe có gradient và curvature khác. Phép matched-step tạo estimand trên layer đích tại điểm đang xét, không đo tương tác sửa đồng thời nhiều layer.

## Jacobian normalization

EXP01 giữ công thức forward BatchNorm và affine, đổi đường đạo hàm qua mean/variance ngay sau layer đích, ở các BN phía sau, hoặc cả hai. Thiết kế 2×2 cho phép so đường cục bộ với phân phối adjoint phía sau. Epsilon chỉ đổi tại BN cục bộ theo nhóm so sánh riêng. Vi phân dưới scale của normalized activation tỉ lệ ε/(variance+ε); thay epsilon cũng đổi giá trị forward. [Cơ sở R02](../../../docs/research/bgc/R02_MATHEMATICAL_FOUNDATION.md)
