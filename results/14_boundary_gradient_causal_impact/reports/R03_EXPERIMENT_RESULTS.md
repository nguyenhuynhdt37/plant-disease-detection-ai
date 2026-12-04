# R03 — Kết quả thực nghiệm

Gain là CE đối chứng trừ CE arm. Gain dương có lợi. 1 µnat = 10⁻⁶ nat. Khoảng tin cậy t 95% tính trên trung bình trong mỗi seed. Phân tích chính dùng 5 seed confirmation, 3 checkpoint và 3 tầng, tạo 45 trường hợp lồng trong seed.

## EXP01 · BatchNorm cục bộ và downstream

Ở epsilon 10⁻⁵, phép detach local thay đổi tangent cosine trung bình tại depthwise giữa thêm +0,328 (CI +0,224 đến +0,432). Chỉ detach upstream adjoint qua các BN phía sau cho −0,049 (−0,128 đến +0,031). Ở depthwise cuối, hai thay đổi riêng lẻ đều nhỏ, trong khi detach cả hai đổi cosine từ −0,0766 lên +0,2875. Hiệu ứng tương tác trên cosine là +0,346 (CI +0,240 đến +0,451). Stem vẫn có cosine −0,281 khi detach cả hai (CI −0,525 đến −0,038). Forward của mỗi nhóm epsilon bằng nhau ở mọi BN, logits và loss.

Khi tăng epsilon cục bộ từ 10⁻⁵ lên 10⁻³, tỷ số radial chưa triệt tiêu ở arm live tăng từ 0,00140 lên 0,07789 ở depthwise giữa và từ 0,00254 lên 0,17526 ở depthwise cuối. Epsilon đổi forward giữa hai nhóm, nên đây là độ nhạy của ràng buộc scale, còn các so sánh Jacobian giữ epsilon cố định. [Hiệu ứng ghép cặp](../tables/exp01_paired_routes.csv) · [Hình](../figures/01_normalization_local_downstream.png)

## EXP02 · Can thiệp một bước trên probe

| Arm | Gain so native (µnat) | Gain so random khớp bước (µnat) |
|---|---:|---:|
| Giảm boundary | +2,85 | +3,97 |
| Giảm interior | −3,08 | +4,86 |
| Chiếu boundary | −0,32 | +4,39 |
| Chiếu interior | −7,31 | +3,63 |
| Đối xứng, endpoint chính | **−0,16** | **+2,37** |

Các CI ở cả hai cột đều chứa 0. CI của arm chính là −6,37 đến +6,05 µnat so native và −9,88 đến +14,61 µnat so random. Ngưỡng lợi ích thực tiễn tương ứng là 2.000 và 1.000 µnat. Đối xứng có góc lệch bước đích trung vị 7,56° và thay đổi bước ở cả 45 trường hợp. Sai lệch tương đối lớn nhất trên norm bước đích là 0,0134%; sai lệch radial lớn nhất là 0,0467%. Nền tangent vẫn có cosine trung vị −0,235 và góc lệch 53,70°.

Gain đối xứng trên batch train hiện tại, batch train độc lập và probe lần lượt +4,65, +2,04 và −0,16 µnat. Giảm interior trên chính batch train cho −60,14 µnat, CI −112,01 đến −8,27 µnat; dấu đó không tái lập trên probe. Accuracy và macro F1 probe của arm đối xứng giữ nguyên trong 45 trường hợp. Trên từng checkpoint 0/2/6, gain probe trung bình là −4,51 / +3,40 / +0,63 µnat. [Kết quả đầy đủ kể cả control random](../tables/exp02_effect_intervals.csv) · [Theo checkpoint và tầng](../tables/exp02_by_checkpoint.csv) · [Probe](../figures/02_confirmation_probe_causal_effect.png)

## EXP03 · Dự báo trước cập nhật

Ridge trên 45 trường hợp development, xác nhận trên 45 trường hợp của seed và group khác. AUROC dấu gain là 0,480 (CI 0,150–0,810). Spearman dự báo với gain là 0,024 (CI −0,534–0,581). MAE 13,30 µnat, so với 10,90 µnat khi dự báo bằng trung vị development, tức sai số tăng 22,0%. Mọi CI Spearman đơn biến trên confirmation gồm 0. Tangent cosine riêng có ρ=0,056 (CI −0,528–0,641). [Dự báo theo case](../tables/exp03_confirmation_predictions.csv) · [Đặc trưng riêng](../tables/exp03_feature_associations.csv)

## EXP04 và EXP07 · Điều kiện mở rộng

Đối xứng chính và mọi arm development đều dưới ngưỡng mở lịch 5, 20, 100 bước. Endpoint một bước đã đo trong EXP02. Hướng chọn lọc chưa được kích hoạt vì chưa có lợi ích lặp lại và predictor chưa đạt Gate 4. Đây là quyết định theo điều kiện dừng đã đăng ký, không phải kết quả đo về tác động dài hạn hoặc hiệu quả chọn lọc. [Quy tắc dừng](R03_RESEARCH_PROTOCOL.md) · [Log quyết định](../tables/gates.json)

## EXP05 · Batch, độ phân giải và kiến trúc

Tại target giữa MobileNetV2 epoch 6, gain probe đối xứng với batch 8/16/32/64 lần lượt là +8,85 / −2,60 / +1,98 / +0,02 µnat. 128/224 px cho −6,01 / −2,29 µnat, trong đó 224 px có CI −4,17 đến −0,41 µnat. Đây là tác hại thăm dò nhỏ hơn nhiều ngưỡng thực tiễn. SimpleCNN checkpoint epoch 4 có gain −48,64 µnat (CI −252,46 đến +155,18). MobileNetV2 khởi tạo random có ΔCE=0 ở độ chính xác được ghi trên 5 seed dù tham số target có dịch chuyển. Các đối chứng này kiểm tra điều kiện, chưa xác nhận một lợi ích có thể khái quát. [Bảng EXP05](../tables/exp05_robustness.csv)

## EXP06 · Optimizer

| Optimizer | Góc giữa −raw và native update | Gain probe đối xứng so native (µnat) |
|---|---:|---:|
| SGD | 0,0018° | −130,65 |
| SGD Momentum | 50,44° | −19,38 |
| Adam | 63,59° | −2,60 |
| AdamW | 63,59° | −2,50 |

Với Adam, góc raw–preconditioned trung bình 29,08° và góc raw–first moment 60,53°. Ở AdamW, chuẩn phần decay decoupled là 8,93×10⁻⁶ so với norm bước native target 1,16×10⁻³. Các CI gain probe đều chứa 0. Giữa optimizer có LR và state khác nhau; mỗi cặp can thiệp chỉ khớp norm bên trong optimizer. SGD trên chính batch train có gain trung bình âm, phù hợp với ưu thế descent bậc nhất trên batch đã dùng tính raw gradient. [Hình học optimizer](../tables/exp06_optimizer_geometry.csv) · [Hiệu ứng CE](../tables/exp06_outcome_intervals.csv)
