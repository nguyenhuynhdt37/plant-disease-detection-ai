"""Figures for controlled updates and held-group confirmation."""

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np


GREEN = "#156c71"
RED = "#a14f3b"
BLUE = "#566eaa"
LABELS = {
    "boundary": "Giảm boundary", "interior": "Giảm interior", "boundary_project": "Chiếu boundary",
    "interior_project": "Chiếu interior", "symmetric": "Đối xứng",
    "features.0.0": "Stem", "features.8.conv.1.0": "Depthwise giữa", "features.17.conv.1.0": "Depthwise cuối",
    "reference": "Tham chiếu 96 px · 16", "batch8": "Batch 8", "batch32": "Batch 32",
    "batch64": "Batch 64", "resolution128": "128 px", "resolution224": "224 px",
    "random_init": "MobileNetV2 random", "simplecnn": "SimpleCNN",
    "adam": "Adam", "adamw": "AdamW", "sgd": "SGD", "momentum": "SGD + momentum",
}


def render(config, output, tables):
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10, "axes.titleweight": "bold",
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
        "axes.axisbelow": True, "grid.alpha": .22, "figure.facecolor": "#f9f8f3",
        "axes.facecolor": "#f9f8f3", "savefig.facecolor": "#f9f8f3",
    })
    scope = f"PlantVillage color · {config['device'].upper()} · CI t 95% qua seed độc lập"

    def save(fig, name, title, note, context=scope):
        fig.suptitle(title, ha="left", x=.045, y=.968, fontsize=16, weight="bold", color="#24363c")
        fig.text(.045, .062, note, fontsize=8.9, color="#32484e")
        fig.text(.045, .024, context, fontsize=8.1, color="#4c5b62")
        fig.tight_layout(rect=(.025, .115, .997, .91))
        fig.savefig(output / "figures" / f"{name}.png", dpi=165)
        plt.close(fig)

    def dots(ax, table, labels, *, key, endpoint, scale=1e6, offset=0., color=GREEN, label=None):
        source = table[table.endpoint.eq(endpoint)].set_index(key).reindex(labels)
        point, low, high = [source[column].to_numpy(dtype=float) * scale for column in ("mean", "ci95_low", "ci95_high")]
        y = np.arange(len(labels)) + offset
        ax.errorbar(point, y, xerr=np.maximum(0, np.vstack((point-low, high-point))), color=color,
                    fmt="o", linewidth=1.5, capsize=3, label=label)
        ax.axvline(0, color="#788486", linestyle=":", linewidth=1)
        ax.set_yticks(np.arange(len(labels)), [LABELS.get(key, key) for key in labels])

    fig, axes = plt.subplots(1, 3, figsize=(12.8, 4.6), sharey=True)
    local = tables["exp01_local_intervals"]
    paths = ["live", "local", "downstream", "both"]
    names = ["Live", "Local", "Downstream", "Cả hai"]
    for ax, layer in zip(axes, ["features.0.0", "features.8.conv.1.0", "features.17.conv.1.0"]):
        for idx, (eps, color) in enumerate([(1e-5, GREEN), (1e-3, BLUE)]):
            source = local[(local.layer == layer) & np.isclose(local.epsilon, eps) & local.endpoint.eq("tangent_cosine")]
            source = source.set_index("path").reindex(paths)
            p, lo, hi = [source[col].to_numpy() for col in ("mean", "ci95_low", "ci95_high")]
            ax.errorbar(np.arange(4) + (idx-.5)*.19, p, yerr=np.maximum(0,np.vstack((p-lo,hi-p))),
                        fmt="o", color=color, capsize=3, label=f"ε = {eps:g}")
        ax.axhline(0, color="#788486", ls=":", lw=1)
        ax.set(title=LABELS[layer], xticks=np.arange(4), xticklabels=names, ylim=(-1, 1))
        ax.tick_params(axis="x", labelrotation=13)
    axes[0].set_ylabel("Cosine tangent toàn tầng")
    axes[-1].legend(frameon=False, fontsize=9)
    save(fig, "01_normalization_local_downstream", "Đường Jacobian cục bộ và phía sau",
         "Trong từng epsilon, các arm giữ activation, logits và loss bằng nhau.",
         "MobileNetV2 · 5 checkpoint R02 · ε đổi tại BN ngay sau tầng đích")

    rows = tables["exp02_effect_intervals"]
    subset = rows[rows.cohort.eq("confirmation")]
    order = ["boundary", "interior", "boundary_project", "interior_project", "symmetric"][::-1]
    fig, axes = plt.subplots(1, 2, figsize=(11.7, 5))
    for ax, endpoint, title in zip(axes, ["gain_probe_ce", "gain_vs_matched_random"], ["So với native", "So với random khớp bước"]):
        dots(ax, subset, order, key="arm", endpoint=endpoint)
        ax.set(title=title, xlabel="Gain CE probe (µnat)")
    save(fig, "02_confirmation_probe_causal_effect", "Hiệu ứng probe từ một bước đối chứng",
         "Gain dương nghĩa là CE thấp hơn. Ngưỡng thực tiễn là 2.000 µnat so native và 1.000 µnat so random.")

    fig, ax = plt.subplots(figsize=(9.3, 4.6))
    variants = rows[rows.cohort.eq("confirmation") & rows.arm.eq("symmetric")].copy()
    endpoint_labels = {"gain_update_train_ce": "Batch hiện tại · BN train",
                       "gain_update_eval_ce": "Batch hiện tại · eval", "gain_independent_train_ce": "Batch train khác",
                       "gain_probe_ce": "Probe rời nhóm"}
    variants = variants[variants.endpoint.isin(endpoint_labels)].copy()
    variants["measure"] = variants["endpoint"].map(endpoint_labels)
    variants["endpoint"] = "matched"
    dots(ax, variants, list(endpoint_labels.values())[::-1], key="measure", endpoint="matched")
    ax.set_xlabel("Gain CE đối xứng so với native (µnat)")
    save(fig, "03_current_independent_probe", "Batch dùng để tính gradient và probe độc lập",
         "Một bước Adam. Chuẩn bước và thành phần radial được giữ giữa các arm.")

    pred = tables["exp03_confirmation_predictions"]
    if "prediction" in pred:
        fig, ax = plt.subplots(figsize=(8.7, 5))
        for seed, group in pred.groupby("seed"):
            ax.scatter(group.gain_probe_ce * 1e6, group.prediction * 1e6, label=str(seed), alpha=.8, s=36)
        limits = np.concatenate((pred.gain_probe_ce.to_numpy(), pred.prediction.to_numpy())) * 1e6
        ax.plot([limits.min(), limits.max()], [limits.min(), limits.max()], linestyle=":", color="#496068")
        ax.set(xlabel="Gain CE quan sát (µnat)", ylabel="Gain CE dự báo (µnat)")
        ax.legend(title="Seed xác nhận", frameon=False, ncol=2)
        save(fig, "04_predictability_held_cohort", "Dự báo tác động trên cohort xác nhận",
             "Ridge chỉ học trên development. Đường đứt biểu thị dự báo bằng quan sát.")

    robust = tables["exp05_robustness"]
    order = [key for key in ["reference", "batch8", "batch32", "batch64", "resolution128", "resolution224",
                            "random_init", "simplecnn"] if key in set(robust.stress)][::-1]
    fig, ax = plt.subplots(figsize=(9.2, 5.9))
    dots(ax, robust, order, key="stress", endpoint="gain_probe_ce", offset=-.13, color=GREEN, label="So với native")
    dots(ax, robust, order, key="stress", endpoint="gain_vs_matched_random", offset=.13, color=RED, label="So với random")
    ax.legend(frameon=False)
    ax.set_xlabel("Gain CE probe (µnat)")
    save(fig, "05_robustness_scenarios", "Độ bền qua batch, độ phân giải và kiến trúc",
         "Đối xứng, epoch 6 MobileNetV2 trừ arm random init. SimpleCNN dùng checkpoint epoch 4.")

    optim = tables["exp06_optimizer_geometry"]
    gain = tables["exp06_outcome_intervals"]
    order = [name for name in ("adam", "momentum", "sgd", "adamw") if name in set(optim.optimizer)]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    dots(axes[0], optim, order, key="optimizer", endpoint="native_raw_angle", scale=1.)
    axes[0].set_xlabel("Góc giữa −raw gradient và bước native (độ)")
    dots(axes[1], gain, order, key="optimizer", endpoint="gain_probe_ce")
    axes[1].set_xlabel("Gain CE probe so với native (µnat)")
    save(fig, "06_optimizer_dependence", "Optimizer đổi hình học bước cập nhật",
         "So sánh trong optimizer khớp chuẩn bước. LR và optimizer history khác nhau giữa các optimizer.")
