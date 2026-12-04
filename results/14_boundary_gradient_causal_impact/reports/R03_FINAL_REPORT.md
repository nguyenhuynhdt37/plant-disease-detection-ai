# R03 — Tác động nhân quả của xung đột tangent Boundary–Interior

**Quyết định PIVOT.** Tiếp tục nghiên cứu vai trò của Jacobian normalization. Chưa có cơ sở triển khai hiệu chỉnh gradient từ dấu cosine tangent ở thiết kế đã kiểm định.

Trên cohort xác nhận MobileNetV2, hiệu chỉnh đối xứng thay đổi CE probe trung bình **−0,16 µnat** so với bước native (CI 95% **−6,37 đến +6,05 µnat**) và **+2,37 µnat** so với random khớp bước (CI **−9,88 đến +14,61 µnat**). Ngưỡng thực tiễn đăng ký là **2.000 µnat** và **1.000 µnat**. Góc lệch bước target trung vị **7,56°**, trong khi norm và phần radial vẫn khớp. Kết quả phù hợp với H0 về tác động bất lợi đo được trong các điều kiện một bước đã thử. [Kết quả đầy đủ](R03_EXPERIMENT_RESULTS.md) · [Hiệu ứng và CI](../tables/exp02_effect_intervals.csv)

| Gate | Kết luận |
|---|---|
| 1. Correctness | **Đạt.** Unit tests và runtime kiểm tra gradient reconstruction, optimizer-state dry run, norm/radial, cùng forward trong 120 snapshot Jacobian. |
| 2. Causal evidence | **Chưa đạt.** Cả lợi ích và tác hại trung bình của arm chính đều dưới ngưỡng thực tiễn ở probe độc lập. |
| 3. Reproducibility | **Chưa đạt.** So native có hai seed dương và ba âm; checkpoint 0/2/6 cho các dấu khác nhau. |
| 4. Predictability | **Chưa đạt.** AUROC xác nhận 0,480. MAE cao hơn 22,0% so với dự báo hằng từ development. |
| 5. Selectivity | **Không kích hoạt** theo điều kiện đăng ký trước. |
| 6. Generalization | **Chưa đạt.** Batch 8/16/32/64, độ phân giải 96/128/224, random initialization, ImageNet, checkpoint fine-tuned và SimpleCNN đều được kiểm tra. Các robustness arm chưa xác nhận lợi ích lặp lại. |

[Xem quy tắc đã khóa](R03_RESEARCH_PROTOCOL.md) · [Kết quả gate](../tables/gates.json)

**Cơ chế phụ thuộc tầng.** Cùng forward, detach BatchNorm cục bộ làm tangent cosine ở depthwise giữa tăng trung bình +0,328. Tầng depthwise cuối có tương tác lớn hơn khi đồng thời detach local và downstream. Stem vẫn còn tangent cosine âm sau khi detach cả hai. Tăng epsilon làm giảm mức triệt tiêu radial. Đối chứng này giải thích vì sao góc xung đột có thể đổi theo layer và normalization mà chưa suy ra ảnh hưởng lên tối ưu hóa. [Cơ sở toán học](R03_MATHEMATICAL_FOUNDATION.md) · [Biểu đồ Jacobian](../figures/01_normalization_local_downstream.png)

**Optimizer đổi hướng cập nhật.** Ở depthwise giữa epoch 6, góc giữa negative raw gradient và bước native là 63,59° với Adam và 50,44° với SGD Momentum, gần 0° với SGD. Khác biệt hướng giữa các optimizer chưa chuyển thành lợi ích probe đáng tin cậy khi áp cùng cách hiệu chỉnh và kiểm soát norm trong từng optimizer. [Đối chứng optimizer](../tables/exp06_optimizer_geometry.csv)

R03 đã dùng hai cohort PlantVillage rời nhóm, 608/912 ảnh train và 304 ảnh probe mỗi cohort, năm seed riêng mỗi bên trên Metal. Kết quả áp dụng cho bước đơn, các tầng được chọn và cỡ update đã đo. EXP04 với 5/20/100 bước và EXP07 dừng theo ngưỡng đăng ký trước. Nghiên cứu tiếp theo có thể kiểm tra residual cục bộ ở các điều kiện normalization khác nếu có endpoint tối ưu hóa độc lập đủ nhạy. [Audit](R03_REPOSITORY_AUDIT.md) · [Phản biện](R03_CRITICAL_REVIEW.md) · [Literature](R03_RELATED_WORK.md) · [Tái lập](R03_REPRODUCIBILITY.md)
