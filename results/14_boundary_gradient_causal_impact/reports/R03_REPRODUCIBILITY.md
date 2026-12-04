# R03 — Tái lập và đọc artifact

Dùng Python 3.11 và dependency trong `configs/research/r01/requirements.txt`. Cần dataset color cục bộ, manifest R01, subset R02 và năm checkpoint model R02 để chạy EXP01. Manifest R03 ghi SHA-256 của ảnh và checkpoint. Trọng số torchvision ImageNet V2 được xác thực bằng SHA-256. Trên macOS dùng tiến trình có quyền Metal. Có thể tạo cấu hình mới với CPU và thư mục output riêng để chạy độ nhạy thiết bị.

```bash
curl -fL https://download.pytorch.org/models/mobilenet_v2-7ebf99e0.pth -o /private/tmp/r01-mobilenet_v2-7ebf99e0.pth
python -m src.research.bgc.causal.roots prepare --output results/r03_reproduction
python -m src.research.bgc.causal.local --output results/r03_reproduction
python -m src.research.bgc.causal.roots train --output results/r03_reproduction
python -m src.research.bgc.causal.counterfactual development --output results/r03_reproduction
python -m src.research.bgc.causal.counterfactual confirmation --output results/r03_reproduction
python -m src.research.bgc.causal.counterfactual robustness --output results/r03_reproduction
python -m src.research.bgc.causal.counterfactual optimizers --output results/r03_reproduction
python -m src.research.bgc.causal.analysis --output results/r03_reproduction
```

`prepare` khóa protocol/config, chia cohort, kiểm tra group/nội dung và chạy pytest. Lệnh `train` lưu model state và optimizer state theo lịch ngắn. `counterfactual` có `--seed` cho chẩn đoán một seed theo cấu hình đã khóa. `analysis` ghi kết quả EXP04/EXP07 theo quy tắc mở rộng. Hai EXP này chưa qua điều kiện kích hoạt trong lần chạy đã giao.

| Artifact | Nội dung |
|---|---|
| `configs/` | Giao thức đã khóa bằng hash, môi trường, cohort và audit no-overlap |
| `raw/normalization_paths.csv` | Jacobian 2×2 ở ba tầng và hai epsilon, cùng hash forward từng nhóm |
| `raw/checkpoints/` | 35 checkpoint state dict và Adam state. File `.pth` bị gitignore theo repo, kèm JSON cho checksum, epoch, nguồn seed và train loss. |
| `raw/{development,confirmation,robustness,optimizers}/` | Kết quả CE trước/sau, accuracy, macro F1, norm/radial, góc bước và ID ảnh của từng case, cùng đặc trưng dự báo trước update |
| `tables/`, `figures/`, `logs/` | Các gate, CI và effect size qua seed, residual, các đồ thị và log kiểm thử |

[Notebook đã chạy](../../../notebooks/14_boundary_gradient_causal_impact.ipynb) · [Báo cáo cuối](R03_FINAL_REPORT.md)
