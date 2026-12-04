"""Publication figures for the R02 mechanism and training contrasts."""

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np


COLORS = {"live": "#156477", "detached": "#a94c30", "batch": "#156477", "group": "#80559c"}
MODELS = [("mobilenetv2", "MobileNetV2"), ("simplecnn", "SimpleCNN")]


def render(config, output, tables):
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10, "axes.titleweight": "bold",
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
        "axes.axisbelow": True, "grid.alpha": .22, "figure.facecolor": "#faf8f3",
        "axes.facecolor": "#faf8f3", "savefig.facecolor": "#faf8f3",
    })
    seeds = ", ".join(map(str, config["seeds"]))
    default_scope = f"PlantVillage color · {config['device'].upper()} · 2 batch validation × 8 ảnh mỗi seed · seed {seeds}"

    def save(fig, name, title, note, scope=default_scope):
        fig.suptitle(title, ha="left", x=.045, y=.965, fontsize=16, weight="bold", color="#182c32")
        fig.text(.045, .062, note, fontsize=9, color="#263e42")
        fig.text(.045, .023, scope, fontsize=8, color="#4e6065")
        fig.tight_layout(rect=(.025, .115, .995, .91))
        fig.savefig(output / "figures" / f"{name}.png", dpi=165)
        plt.close(fig)

    def pct(ax, label="Tỷ lệ xung đột"):
        ax.set_ylabel(label)
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.set_ylim(0, 1.055)

    def bars(ax, table, key, order, labels, metric="conflict_rate", colors=None, offset=0, width=.7, label=None):
        data = table[table.metric.eq(metric)].set_index(key).reindex(order)
        mean, low, high = [data[column].to_numpy(dtype=float) for column in ("mean", "ci95_low", "ci95_high")]
        positions = np.arange(len(order)) + offset
        ax.bar(positions, mean, width=width, color=colors or COLORS["live"], label=label)
        valid = np.isfinite(low) & np.isfinite(high)
        if valid.any():
            errs = np.maximum(0, np.stack((mean - low, high - mean)))
            ax.errorbar(positions[valid], mean[valid], yerr=errs[:, valid], color="#26343a", lw=1.1,
                        ls="none", capsize=3)
        ax.set_xticks(np.arange(len(order)), labels)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    source = tables["exp01_batchnorm_intervals"]
    for ax, (model, label) in zip(axes, MODELS):
        table = source[(source.model == model) & (source.affine == "inherited")]
        order = ["live", "mean_only", "variance_only", "detached", "running"]
        bars(ax, table, "normalization", order, ["Đầy đủ", "Chỉ mean", "Chỉ variance", "Detach cả hai", "Running"],
             colors=["#156477", "#4d8998", "#6f98a3", "#a94c30", "#81847d"])
        pct(ax)
        ax.set_title(label)
        ax.tick_params(axis="x", labelrotation=14)
    save(fig, "01_batchnorm_gradient_paths", "Đạo hàm qua thống kê BatchNorm",
         "Bốn arm batch stats có activation, logits và loss bằng nhau. Running stats có forward riêng. Thanh sai số là CI 95%.")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.9))
    source = tables["exp02_projection_intervals"]
    for ax, (model, label) in zip(axes, MODELS):
        for mode, offset, legend in [("live", -.18, "BN live"), ("detached", .18, "BN detach")]:
            selection = source[(source.model == model) & (source.normalization == mode)]
            bars(ax, selection, "component", ["full", "radial", "tangent"], ["Toàn gradient", "Song song W", "Vuông góc W"],
                 metric="influence_rate", colors=COLORS[mode], offset=offset, width=.36, label=legend)
        pct(ax, "Tỷ lệ xung đột với góc ≥10°")
        ax.set_title(label)
    axes[0].legend(frameon=False)
    save(fig, "02_weight_projection", "Xung đột còn lại sau khi bỏ phương trọng số",
         "Chiếu theo từng kernel, gộp lên toàn tầng. Mỗi cột dùng mẫu số có cả hai chuẩn > ε.")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    source = tables["exp03_normalization_intervals"]
    for ax, (model, label) in zip(axes, MODELS):
        table = source[source.model == model]
        bars(ax, table, "normalization", ["live", "group", "instance", "none"], ["BatchNorm", "GroupNorm", "InstanceNorm", "Affine-only"],
             colors=["#156477", "#80559c", "#3f7958", "#838781"])
        pct(ax)
        ax.set_title(label)
    save(fig, "03_normalization_snapshots", "Normalization tại cùng snapshot",
         "Giữ tham số convolution và các giá trị affine. Các forward có thể khác khi đổi loại normalization.")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    source = tables["exp04_padding_intervals"]
    for ax, (model, label) in zip(axes, MODELS):
        for mode, offset, legend in [("live", -.18, "BN live"), ("detached", .18, "BN detach")]:
            selection = source[(source.model == model) & (source.normalization == mode)]
            bars(ax, selection, "padding", ["zeros", "reflect", "replicate"], ["Zero", "Reflect", "Replicate"],
                 colors=COLORS[mode], offset=offset, width=.36, label=legend)
        pct(ax)
        ax.set_title(label)
    axes[0].legend(frameon=False)
    save(fig, "04_padding_batchnorm", "Tương tác padding và đạo hàm BatchNorm",
         "Trong từng padding và mô hình, cặp live/detach giữ forward giống nhau. Thanh sai số là CI 95%.")

    fig, ax = plt.subplots(figsize=(8.7, 4.7))
    source = tables["exp05_groups_intervals"]
    for mode, offset, legend in [("live", -.18, "BN live"), ("detached", .18, "BN detach")]:
        bars(ax, source[source.normalization == mode], "structure", ["standard", "grouped", "depthwise"],
             ["Standard · 1 group", "Grouped · 4 groups", "Depthwise · 16 groups"],
             colors=COLORS[mode], offset=offset, width=.36, label=legend)
    pct(ax)
    ax.legend(frameon=False)
    save(fig, "05_convolution_structure", "Kết nối convolution trong block đối chứng",
         "16→16 kênh, kernel 3×3, stride 1, padding 1, input 24×24 và cùng norm kernel.")

    fig, ax = plt.subplots(figsize=(9, 4.7))
    source = tables["exp06_initialization_intervals"]
    for mode, offset, legend in [("live", -.18, "BN live"), ("detached", .18, "BN detach")]:
        bars(ax, source[source.normalization == mode], "initialization", ["random", "imagenet", "finetuned"],
             ["Random", "ImageNet V2", "Fine-tuned · epoch 12"],
             colors=COLORS[mode], offset=offset, width=.36, label=legend)
    pct(ax)
    ax.legend(frameon=False)
    save(fig, "06_initialization_checkpoints", "Xung đột từ khởi tạo đến checkpoint",
         "MobileNetV2. Các đối chứng trong một trạng thái checkpoint dùng cùng ảnh, tham số và forward.")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    source = tables["exp07_resolution_intervals"]
    geometry = tables["layer_geometry"]
    for mode, offset, legend in [("live", -.18, "BN live"), ("detached", .18, "BN detach")]:
        bars(axes[0], source[source.normalization == mode], "resolution", config["resolutions"],
             [f"{size}×{size}" for size in config["resolutions"]],
             colors=COLORS[mode], offset=offset, width=.36, label=legend)
    axes[0].legend(frameon=False)
    pct(axes[0])
    for resolution, marker, color in [(96, "o", "#156477"), (128, "^", "#a94c30"), (224, "s", "#80559c")]:
        selected = geometry[(geometry.resolution == resolution) & (geometry.normalization == "live")]
        axes[1].scatter(selected.padding_element_ratio, selected.conflict_rate, s=38,
                        marker=marker, c=color, alpha=.66, label=f"{resolution} px")
    pct(axes[1])
    axes[1].set_xlabel("Tỷ lệ tap kernel ngoài feature map")
    axes[1].xaxis.set_major_formatter(PercentFormatter(1))
    axes[1].legend(frameon=False)
    save(fig, "07_resolution_geometry", "Độ phân giải và hình học vùng biên",
         "Trái: CI 95% theo seed. Phải: mỗi điểm là một tầng có hai vùng hợp lệ ở BN live.")

    if "training_history" not in tables:
        return
    history = tables["training_history"]
    regular = history[~history.followup]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    for ax, (metric, name) in zip(axes.flat, [("conflict_rate", "Xung đột trên batch train"),
                                             ("train_loss", "Train CE"), ("val_loss", "Validation CE"),
                                             ("val_macro_f1", "Validation Macro F1")]):
        for mode, group in regular.groupby("normalization"):
            values = group.groupby("epoch")[metric].agg(["mean", "min", "max"])
            ax.plot(values.index, values["mean"], marker=".", color=COLORS[mode], label=mode.title() + "Norm")
            ax.fill_between(values.index, values["min"], values["max"], color=COLORS[mode], alpha=.16)
        ax.set(xlabel="Epoch", title=name)
        if metric in {"val_macro_f1", "conflict_rate"}:
            pct(ax, "Tỷ lệ" if metric == "conflict_rate" else "Macro F1")
    axes[0, 0].legend(frameon=False)
    save(fig, "08_independent_training_dynamics", "Huấn luyện ghép cặp MobileNetV2 BatchNorm và GroupNorm",
         "Đường là trung bình seed, dải là min–max. Tỷ lệ xung đột đo trên một batch train mỗi epoch.",
         f"PlantVillage color · {config['device'].upper()} · 96 px · 12 epoch · seed {seeds}")

    long = history[history.followup]
    if not long.empty:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
        axes[0].plot(long.epoch, long.conflict_rate, color=COLORS["batch"], marker=".", label="Xung đột")
        axes[0].plot(long.epoch, long.influence_rate, color=COLORS["detached"], marker=".", label="Xung đột và góc ≥10°")
        pct(axes[0])
        axes[0].legend(frameon=False)
        axes[0].set_xlabel("Epoch")
        axes[1].plot(long.epoch, long.val_loss, c=COLORS["batch"], marker=".")
        axes[1].set(xlabel="Epoch", ylabel="Validation CE")
        for ax in axes:
            ax.axvspan(config["followup_epochs"] - 2, config["followup_epochs"], color="#798b68", alpha=.19)
        save(fig, "09_long_training_near_convergence", "Lịch dài và cửa sổ kiểm tra gần hội tụ",
             "Vùng tô là ba epoch cuối, dùng hai thay đổi tương đối của validation CE.",
             f"MobileNetV2 BatchNorm · seed {config['followup_seed']} · {config['followup_epochs']} epoch · {config['device'].upper()}")
