"""Render R01 publication figures from saved observations and summary tables."""

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

LABEL = {"simplecnn": "SimpleCNN", "mobilenetv2": "MobileNetV2"}
COLOR = {"simplecnn": "#12677e", "mobilenetv2": "#a44825"}
GREEN = "#397453"


def percent(axis):
    axis.yaxis.set_major_formatter(PercentFormatter(1))
    axis.set_ylim(0, 1)


def render(output, config, tables):
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10, "axes.titleweight": "bold",
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
        "grid.alpha": 0.18, "grid.linewidth": 0.7, "axes.axisbelow": True,
        "figure.facecolor": "#fbfaf7", "axes.facecolor": "#fbfaf7", "savefig.facecolor": "#fbfaf7",
    })
    frame = tables["main"]
    eligible = frame[frame.cosine.notna()]
    model_names = list(frame["model"].unique())
    seed_names = sorted(frame["seed"].unique())
    scope = (f"EXP02–06 · PlantVillage color · {config['image_size']} px · batch {config['batch_size']} · "
             f"{config['epochs']} epoch · zero padding · seed {', '.join(map(str, seed_names))}")
    eligibility = "Mẫu số gồm tầng–batch có hai chuẩn gradient > ε."

    def save(fig, filename, title, detail, configuration=scope):
        fig.suptitle(title, x=0.035, y=0.975, ha="left", fontsize=16, fontweight="bold", color="#18292f")
        fig.text(0.035, 0.065, detail, fontsize=8.5, color="#35484d")
        fig.text(0.035, 0.025, configuration, fontsize=8, color="#4a5b60")
        fig.tight_layout(rect=(0.025, 0.105, 0.99, 0.92))
        fig.savefig(output / "figures" / f"{filename}.png", dpi=170)
        plt.close(fig)

    def hist(ax, source, column, bins, transform=lambda x: x):
        for model, group in source.groupby("model"):
            x = transform(group[column].dropna().to_numpy())
            if len(x):
                ax.hist(x, bins=bins, weights=np.full(len(x), 1 / len(x)), histtype="step", linewidth=2,
                        color=COLOR[model], label=LABEL[model])
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.set_ylabel("Tỷ lệ quan sát / bin")
        ax.legend(frameon=False)

    fig, axes = plt.subplots(1, len(model_names), figsize=(12, 7.3), squeeze=False)
    for ax, model in zip(axes[0], model_names):
        grid = (eligible[eligible.model == model]
                .groupby(["layer_index", "layer", "epoch", "seed"])["conflict"].mean()
                .groupby(level=[0, 1, 2]).mean().unstack("epoch")
                .reindex(columns=range(1, config["epochs"] + 1)))
        if grid.empty:
            ax.set_axis_off()
            continue
        image = ax.imshow(grid.to_numpy(), vmin=0, vmax=1, cmap="YlGnBu", aspect="auto")
        ax.set(xticks=np.arange(len(grid.columns)), xticklabels=grid.columns, xlabel="Epoch",
               yticks=np.arange(len(grid)), yticklabels=grid.index.get_level_values("layer"), title=LABEL[model])
        ax.grid(False)
        fig.colorbar(image, ax=ax, shrink=0.72, format=PercentFormatter(1))
    save(fig, "01_gradient_conflict_heatmap", "Tỷ lệ xung đột theo tầng và epoch",
         f"Ô trống biểu thị thiếu quan sát hợp lệ. Trung bình đều giữa seed. {eligibility}")

    fig, ax = plt.subplots(figsize=(10, 4.6))
    hist(ax, eligible, "cosine", np.linspace(-1, 1, 41))
    ax.axvline(0, color="#40545a", lw=1, ls="--")
    ax.set_xlabel("Cosine giữa gradient interior và boundary (−1 đến 1)")
    save(fig, "02_cosine_similarity_distribution", "Phân bố cosine giữa hai vùng",
         "Tích vô hướng âm tương ứng với cosine âm. Hai gradient phải có chuẩn L2 vượt ε.")

    fig, axes = plt.subplots(1, len(model_names), figsize=(12, 8.0), squeeze=False)
    for ax, model in zip(axes[0], model_names):
        summary = tables["layer_intervals"]
        summary = summary[(summary.model == model) & (summary.metric == "conflict_rate")].dropna(subset=["mean"])
        summary = summary.sort_values("layer_index", ascending=False)
        xerr = np.maximum(0, np.vstack((summary["mean"] - summary.ci95_low,
                                      summary.ci95_high - summary["mean"])))
        ax.barh(summary.layer, summary["mean"], color=COLOR[model], alpha=0.87)
        if np.isfinite(xerr).any():
            ax.errorbar(summary["mean"], summary.layer, xerr=np.nan_to_num(xerr), ls="none", color="#222d2f",
                        capsize=3, lw=1)
        ax.set(title=LABEL[model], xlim=(0, 1), xlabel="Tỷ lệ xung đột")
        ax.xaxis.set_major_formatter(PercentFormatter(1))
    save(fig, "03_conflict_rate_by_layer", "Tỷ lệ xung đột tại từng tầng có hai vùng",
         f"Điểm là trung bình seed. Thanh sai số là CI t 95%. {eligibility}")

    fig, ax = plt.subplots(figsize=(9, 4.6))
    types = ["standard", "depthwise", "pointwise"]
    for idx, model in enumerate(model_names):
        summary = tables["kernel_type_intervals"]
        summary = (summary[(summary.model == model) & (summary.metric == "conflict_rate")]
                   .set_index("kernel_type").reindex(types))
        x = np.arange(len(types)) + 0.35 * (idx - (len(model_names) - 1) / 2)
        ax.bar(x, summary["mean"], width=0.32, color=COLOR[model], label=LABEL[model])
        valid = summary["ci95_low"].notna()
        if valid.any():
            errors = np.maximum(0, np.vstack((summary["mean"] - summary.ci95_low,
                                           summary.ci95_high - summary["mean"])))
            ax.errorbar(x[valid], summary["mean"][valid], yerr=errors[:, valid], color="#29363b",
                        ls="none", capsize=4, lw=1)
    ax.set(xticks=np.arange(len(types)), xticklabels=types, ylabel="Tỷ lệ xung đột")
    percent(ax)
    ax.legend(frameon=False)
    ax.text(2, 0.025, "Không có vùng biên", ha="center", fontsize=9)
    save(fig, "04_conflict_rate_by_kernel_type", "Xung đột theo loại convolution",
         "Trung bình tỷ lệ trong mỗi seed, CI t 95%. SimpleCNN chỉ có standard convolution.")

    fig, ax = plt.subplots(figsize=(8.7, 5.4))
    for model, part in eligible.groupby("model"):
        ax.scatter(part.interior_norm, part.boundary_norm, alpha=0.34, s=13, color=COLOR[model], label=LABEL[model])
    if not eligible.empty:
        floor = eligible[["interior_norm", "boundary_norm"]].min().min()
        ceiling = eligible[["interior_norm", "boundary_norm"]].max().max()
        ax.plot([floor, ceiling], [floor, ceiling], c="#425453", ls=":", label="Hai chuẩn bằng nhau")
    ax.set(xscale="log", yscale="log", xlabel="Chuẩn L2 gradient interior", ylabel="Chuẩn L2 gradient boundary")
    ax.legend(frameon=False)
    save(fig, "05_boundary_vs_interior_gradient_norm", "Độ lớn gradient boundary và interior",
         "Mỗi điểm là một tầng–batch–seed với hai chuẩn dương. Hai trục dùng thang log.")

    fig, ax = plt.subplots(figsize=(10, 4.8))
    hist(ax, eligible, "cancellation", np.linspace(0, 1, 51))
    ax.set_xlabel("Phần chuẩn gradient bị triệt tiêu khi cộng (0–1)")
    save(fig, "06_gradient_cancellation_distribution", "Phân bố mức triệt tiêu gradient",
         "Triệt tiêu = 1 − ‖Gᵢ + Gᵦ‖/(‖Gᵢ‖ + ‖Gᵦ‖). Giá trị dương có thể xuất hiện khi cosine dương.")

    fig, ax = plt.subplots(figsize=(10, 4.8))
    hist(ax, eligible, "angle_deg", np.linspace(0, 180, 46))
    ax.axvline(config["angle_threshold_degrees"], lw=1.3, ls="--", color=GREEN)
    ax.set_xlabel("Góc giữa gradient toàn phần và gradient interior (độ)")
    save(fig, "07_update_direction_deviation", "Độ lệch hướng gradient tổng",
         f"Đường đứt tại {config['angle_threshold_degrees']}°. Chỉ đo hướng gradient loss trước Adam.")

    geometry = tables["layer_geometry"].dropna(subset=["conflict_rate"])
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.2))
    for ax, key, xlabel in zip(axes, ["boundary_position_ratio", "padding_element_ratio"],
                              ["Vị trí có chạm padding", "Tap kernel nằm ngoài input"]):
        for model, group in geometry.groupby("model"):
            ax.scatter(group[key], group.conflict_rate, s=43, alpha=0.78, c=COLOR[model], label=LABEL[model])
        percent(ax)
        ax.xaxis.set_major_formatter(PercentFormatter(1))
        ax.set(xlabel=xlabel, ylabel="Tỷ lệ xung đột")
    axes[-1].legend(frameon=False)
    save(fig, "08_padding_ratio_vs_gradient_conflict", "Hình học padding và xung đột",
         "Mỗi điểm là một tầng. Tỷ lệ xung đột lấy trung bình qua seed. Hai mẫu số padding được ghi riêng.")

    fig, ax = plt.subplots(figsize=(10, 4.8))
    for model, group in tables["epoch_seed_summary"].groupby("model"):
        series = group.groupby("epoch").conflict_rate.agg(["mean", "min", "max"])
        ax.plot(series.index, series["mean"], marker="o", color=COLOR[model], label=LABEL[model])
        ax.fill_between(series.index, series["min"], series["max"], color=COLOR[model], alpha=0.16)
    ax.set(xticks=range(1, config["epochs"] + 1), xlabel="Epoch", ylabel="Tỷ lệ xung đột")
    percent(ax)
    ax.legend(frameon=False)
    save(fig, "09_conflict_evolution_during_training", "Diễn biến xung đột qua lịch huấn luyện",
         f"Dải min–max giữa seed. Backbone MobileNetV2 freeze {config['mobile_frozen_epochs']} epoch đầu.")

    fig, ax = plt.subplots(figsize=(9, 4.8))
    for model, group in geometry.groupby("model"):
        ax.scatter(group.output_positions, group.conflict_rate, s=49, alpha=0.75,
                   color=COLOR[model], label=LABEL[model])
    percent(ax)
    ax.set(xscale="log", xlabel="Độ phân giải output (vị trí H × W, thang log)", ylabel="Tỷ lệ xung đột")
    ax.legend(frameon=False)
    save(fig, "10_feature_map_resolution_vs_conflict_rate", "Độ phân giải feature map và xung đột",
         "Mỗi điểm là một tầng với hai vùng hợp lệ. Tỷ lệ lấy trung bình qua seed.")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    for ax, key, ylabel in zip(axes, ["conflict_rate", "influential_conflict_rate"],
                              ["Tỷ lệ xung đột", "Tỷ lệ xung đột có lệch hướng"]):
        for model, group in tables["seed_summary"].groupby("model"):
            ax.plot(group.seed, group[key], marker="o", color=COLOR[model], label=LABEL[model])
        ax.set(xticks=seed_names, xlabel="Seed", ylabel=ylabel)
        percent(ax)
    axes[1].axhline(config["prevalence_threshold"], color=GREEN, ls="--", lw=1.3)
    axes[0].legend(frameon=False)
    save(fig, "11_cross_seed_comparison", "Kết quả theo seed độc lập",
         f"Cột phải dùng cosine < {config['existence_cosine']} và góc ≥ {config['angle_threshold_degrees']}°.")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    errors = frame.copy()
    for ax, column, label in zip(axes, ["reconstruction_abs", "reconstruction_rel"],
                                ["Sai số tuyệt đối L2", "Sai số tương đối L2"]):
        positive = errors[errors[column] > 0]
        transformed = np.log10(positive[column])
        bins = np.linspace(transformed.min() - 0.02, transformed.max() + 0.02, 37) if len(positive) else np.arange(-16, 1)
        if len(positive):
            hist(ax, positive, column, bins, np.log10)
        ax.set_xlabel(f"log₁₀({label.lower()})")
    zero_count = int(frame.reconstruction_abs.eq(0).sum())
    save(fig, "12_gradient_reconstruction_error", "Sai số khôi phục gradient Autograd",
         f"Histogram chỉ vẽ sai số dương. Có {zero_count:,} quan sát sai số tuyệt đối bằng 0 trong thực nghiệm chính.")

    pairs = tables["benchmark_pairs"]
    if not pairs.empty:
        fig, axes = plt.subplots(1, 2, figsize=(11, 5.1))
        for ax, off, on, ylabel in zip(
            axes, ["median_step_ms_off", "peak_rss_mib_off"], ["median_step_ms_on", "peak_rss_mib_on"],
            ["Trung vị thời gian mỗi step (ms)", "Peak RSS tiến trình (MiB)"],
        ):
            for idx, (model, group) in enumerate(pairs.groupby("model")):
                for pair in group.itertuples(index=False):
                    y = [getattr(pair, off), getattr(pair, on)]
                    ax.plot([idx * 3, idx * 3 + 1], y, color=COLOR[model], alpha=0.75, marker="o")
            labels = [f"{LABEL[model]} ({group.device.iloc[0].upper()})\n{state}"
                      for model, group in pairs.groupby("model") for state in ("Tắt", "Bật")]
            ax.set(xticks=[0, 1, 3, 4][:len(labels)], xticklabels=labels, ylabel=ylabel)
        save(fig, "13_observer_time_and_memory_overhead", "Chi phí của observer",
             "Mỗi đoạn nối một cặp tiến trình có cùng seed/batch. RSS bao gồm runtime và warm-up.",
             f"Batch {config['batch_size']} × {config['image_size']} px · "
             f"{config['benchmark_warmup']} bước warm-up · {config['benchmark_steps']} bước đo · "
             f"{config['benchmark_repeats']} cặp mỗi kiến trúc")

    padding = tables["padding_seed_summary"]
    padding = padding[(padding.model == "simplecnn") & (padding.seed == config["padding_comparison_seed"])]
    if len(padding) > 1:
        fig, ax = plt.subplots(figsize=(9, 4.7))
        labels = list(padding.padding)
        x = np.arange(len(labels))
        ax.bar(x - 0.18, padding.conflict_rate, 0.36, label="Xung đột", color=COLOR["simplecnn"])
        ax.bar(x + 0.18, padding.influential_conflict_rate, 0.36, label="Xung đột có lệch hướng", color=GREEN)
        ax.set(xticks=x, xticklabels=labels, ylabel="Tỷ lệ tầng–batch hợp lệ")
        percent(ax)
        ax.legend(frameon=False)
        save(fig, "14_exploratory_padding", "Thăm dò ba padding mode trên SimpleCNN",
             "Cùng kích thước output, seed và lịch train. Tỷ lệ trên hai gradient có chuẩn vượt ε.",
             f"EXP07 · seed {config['padding_comparison_seed']} · PlantVillage color · {config['image_size']} px · "
             f"{config['epochs']} epoch")

    fig, ax = plt.subplots(figsize=(8.7, 5.1))
    for model, group in eligible.groupby("model"):
        group = group.dropna(subset=["channel_conflict_rate"])
        ax.scatter(group.cosine, group.channel_conflict_rate, s=14, alpha=0.34, c=COLOR[model], label=LABEL[model])
    ax.axvline(0, color="#40545a", lw=1, ls="--")
    ax.set(xlabel="Cosine toàn tầng", ylabel="Tỷ lệ kernel có xung đột")
    percent(ax)
    ax.legend(frameon=False)
    save(fig, "15_local_kernel_conflict", "Xung đột cục bộ theo output channel",
         "Mỗi điểm là một tầng–batch–seed. Mẫu số gồm kernel có cả hai gradient hợp lệ.")
