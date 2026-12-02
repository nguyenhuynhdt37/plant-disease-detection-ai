"""Collect selected, existing research figures for convenient review."""

from pathlib import Path
import shutil

PROJECT_DIR = Path(__file__).resolve().parent
ARTIFACTS = {
    "class_distribution_chart.png": "results/06_imbalance_analysis/class_distribution_chart.png",
    "model_comparison.png": "results/09_modern_pretrained_model_study/phase_09_modern_pretrained_models/figures/phase09_modern_model_comparison.png",
    "gradcam_residual_se.png": "results/10_improved_mobilenetv2_architecture_study/phase_10_improved_mobilenetv2/gradcam/gradcam_comparison_1_mobilenetv2_residual_se.png",
}


def main() -> None:
    missing = [path for path in ARTIFACTS.values() if not (PROJECT_DIR / path).is_file()]
    if missing:
        raise FileNotFoundError("Missing artifacts: " + ", ".join(missing))
    destination = PROJECT_DIR / "reports" / "copied_artifacts"
    destination.mkdir(parents=True, exist_ok=True)
    for name, path in ARTIFACTS.items():
        shutil.copy2(PROJECT_DIR / path, destination / name)
    print(f"Copied {len(ARTIFACTS)} artifacts to {destination}")


if __name__ == "__main__":
    main()
