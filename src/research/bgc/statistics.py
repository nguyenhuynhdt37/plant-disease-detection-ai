"""Aggregate experimental observations with seeds as the replication unit."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, t


def load_runs(output: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    observations, histories, runs = [], [], []
    for path in sorted((output / "raw").glob("*/run.json")):
        metadata = json.loads(path.read_text())
        metadata.setdefault("device", "cpu")
        runs.append({"run": path.parent.name, **metadata})
        measurements = pd.read_csv(path.parent / "layers.csv")
        for key, value in metadata.items():
            measurements[key] = value
        observations.append(measurements.assign(run=path.parent.name))
        history = path.parent / "history.csv"
        if history.is_file():
            histories.append(pd.read_csv(history).assign(run=path.parent.name, **metadata))
    if not observations:
        raise FileNotFoundError(f"No completed R01 runs at {output / 'raw'}.")
    return (
        pd.concat(observations, ignore_index=True),
        pd.concat(histories, ignore_index=True) if histories else pd.DataFrame(),
        pd.DataFrame(runs),
    )


def interval_by_seed(frame: pd.DataFrame, keys: list[str], metrics: list[str]) -> pd.DataFrame:
    """Input has one row per group and seed, including explicitly missing values."""
    output = []
    for key, group in frame.groupby(keys, sort=True):
        key = key if isinstance(key, tuple) else (key,)
        for metric in metrics:
            values = group[metric].dropna().to_numpy()
            count = len(values)
            mean = values.mean() if count else np.nan
            deviation = values.std(ddof=1) if count > 1 else np.nan
            width = t.ppf(0.975, count - 1) * deviation / np.sqrt(count) if count > 1 else np.nan
            low, high = mean - width, mean + width
            if metric.endswith("rate"):
                low, high = np.clip([low, high], 0, 1)
            p10, median, p90 = np.quantile(values, [0.1, 0.5, 0.9]) if count else (np.nan,) * 3
            output.append({
                **dict(zip(keys, key)), "metric": metric, "seeds": count, "mean": mean, "sd": deviation,
                "p10": p10, "median": median, "p90": p90, "ci95_low": low, "ci95_high": high,
            })
    return pd.DataFrame(output)


def seed_summary(frame: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    return frame.groupby([*by, "seed"], as_index=False, sort=True).agg(
        observed=("cosine", "size"),
        eligible=("cosine", "count"),
        conflicts=("conflict", "sum"),
        existence_events=("existence", "sum"),
        conflict_rate=("conflict", "mean"),
        influential_conflict_rate=("influential_conflict", "mean"),
        cosine_mean=("cosine", "mean"),
        angle_mean_deg=("eligible_angle", "mean"),
        cancellation_mean=("eligible_cancellation", "mean"),
        boundary_ratio_mean=("eligible_boundary_ratio", "mean"),
        conflict_angle_median_deg=("conflict_angle", "median"),
        conflict_cancellation_median=("conflict_cancellation", "median"),
        conflict_boundary_ratio_median=("conflict_boundary_ratio", "median"),
        interior_norm_median=("interior_norm", "median"),
        boundary_norm_median=("boundary_norm", "median"),
        local_conflict_rate=("channel_conflict_rate", "mean"),
    )


def channel_summary(output: Path, observations: pd.DataFrame, runs: pd.DataFrame) -> pd.DataFrame:
    summaries = []
    row_keys = ["observation_id", "epoch", "layer", "layer_index", "kernel_type"]
    for run in runs.itertuples(index=False):
        run_obs = observations[observations["run"] == run.run][row_keys]
        with np.load(output / "raw" / run.run / "channels.npz") as data:
            offsets, values = data["offsets"], data["values"]
            columns = data["columns"].tolist()
        sizes = np.diff(offsets)
        channels = np.arange(len(values)) - np.repeat(offsets[:-1], sizes)
        keep = ["interior_norm", "boundary_norm", "cosine", "conflict",
                "boundary_gradient_ratio", "angle_deg", "cancellation", "reconstruction_rel"]
        selected = [columns.index(metric) for metric in keep]
        frame = pd.DataFrame(values[:, selected], columns=keep)
        frame["observation_id"] = np.repeat(run_obs["observation_id"].to_numpy(), sizes)
        frame["channel"] = channels
        frame = frame.merge(run_obs, on="observation_id", validate="many_to_one")
        grouped = frame.groupby(["layer", "layer_index", "kernel_type", "channel"], as_index=False)
        summary = grouped.agg(
            observations=("cosine", "size"),
            eligible=("cosine", "count"),
            conflict_rate=("conflict", "mean"),
            cosine_mean=("cosine", "mean"),
            angle_mean_deg=("angle_deg", "mean"),
            cancellation_mean=("cancellation", "mean"),
            boundary_ratio_mean=("boundary_gradient_ratio", "mean"),
            interior_norm_mean=("interior_norm", "mean"),
            boundary_norm_mean=("boundary_norm", "mean"),
            reconstruction_rel_max=("reconstruction_rel", "max"),
        )
        summaries.append(summary.assign(run=run.run, model=run.model, seed=run.seed, padding=run.padding,
                                         experiment=run.experiment))
    return pd.concat(summaries, ignore_index=True)


def benchmark_summary(output: Path) -> pd.DataFrame:
    paths = sorted((output / "raw").glob("benchmark_*.json"))
    if not paths:
        return pd.DataFrame()
    measurements = pd.DataFrame(row for path in paths for row in json.loads(path.read_text()))
    metrics = ["median_step_ms", "peak_rss_mib", "max_post_step_mps_driver_mib"]
    keys = ["model", "device", "pair", "seed"]
    left = measurements[~measurements.observed][[*keys, *metrics]]
    right = measurements[measurements.observed][[*keys, *metrics]]
    paired = left.merge(right, on=keys, suffixes=("_off", "_on"), validate="one_to_one")
    paired["time_delta_ms"] = paired["median_step_ms_on"] - paired["median_step_ms_off"]
    paired["time_overhead_percent"] = 100 * paired["time_delta_ms"] / paired["median_step_ms_off"]
    paired["peak_rss_delta_mib"] = paired["peak_rss_mib_on"] - paired["peak_rss_mib_off"]
    paired["post_step_mps_driver_delta_mib"] = (
        paired["max_post_step_mps_driver_mib_on"] - paired["max_post_step_mps_driver_mib_off"]
    )
    return paired


def followup_stages(output: Path, config: dict) -> pd.DataFrame:
    """Summarize the separately configured single-seed, extended schedule."""
    observations, history, runs = load_runs(output)
    observed = observations[(observations["status"] == "observed") & observations["cosine"].notna()].copy()
    observed["influential"] = observed["cosine"].lt(config["existence_cosine"]) & observed["angle_deg"].ge(
        config["angle_threshold_degrees"]
    )
    stage = observed.groupby(["run", "model", "seed", "stage"], as_index=False).agg(
        eligible=("cosine", "size"), conflict_rate=("conflict", "mean"),
        influential_conflict_rate=("influential", "mean"), median_angle_deg=("angle_deg", "median"),
    )
    last_epochs = []
    for run, trajectory in history.groupby("run"):
        losses = trajectory.sort_values("epoch")["val_loss"].tail(3).to_numpy()
        changes = np.abs(np.diff(losses)) / np.maximum(losses[:-1], config["epsilon"])
        last_epochs.append({"run": run, "last_val_loss": losses[-1],
                            "penultimate_relative_change": changes[-2], "last_relative_change": changes[-1]})
    return stage.merge(runs[["run", "converged_by_rule"]], on="run").merge(pd.DataFrame(last_epochs), on="run")


def analyze(output: Path, config: dict) -> dict[str, pd.DataFrame]:
    observations, histories, runs = load_runs(output)
    observed = observations[observations["status"] == "observed"].copy()
    if observed.empty:
        raise ValueError("No trainable convolution measurements are available.")
    eligible = observed["cosine"].notna()
    negative = observed["conflict"].eq(1)
    observed["existence"] = observed["cosine"].lt(config["existence_cosine"])
    observed["influential_conflict"] = (
        observed["existence"] & observed["angle_deg"].ge(config["angle_threshold_degrees"])
    ).astype(float).where(eligible)
    observed["eligible_angle"] = observed["angle_deg"].where(eligible)
    observed["eligible_cancellation"] = observed["cancellation"].where(eligible)
    observed["eligible_boundary_ratio"] = observed["boundary_gradient_ratio"].where(eligible)
    observed["conflict_angle"] = observed["angle_deg"].where(negative)
    observed["conflict_cancellation"] = observed["cancellation"].where(negative)
    observed["conflict_boundary_ratio"] = observed["boundary_gradient_ratio"].where(negative)
    main = observed[(observed["padding"] == "zeros") & (observed["experiment"] == "training")].copy()
    seed = seed_summary(main, ["model"])
    stage = seed_summary(main, ["model", "stage"])
    layer = seed_summary(main, ["model", "layer", "layer_index", "kernel_type"])
    category = seed_summary(main, ["model", "kernel_type"])
    layer_counts = observations.groupby("model")["layer_index"].max() + 1
    thirds = (3 * main["layer_index"] // main["model"].map(layer_counts)).astype(int)
    main["depth_band"] = thirds.map({0: "early_layers", 1: "middle_layers", 2: "late_layers"})
    depth = seed_summary(main, ["model", "depth_band"])
    epoch = seed_summary(main, ["model", "epoch"])
    padding = seed_summary(observed[observed["experiment"] == "training"], ["model", "padding"])
    checkpoints = seed_summary(observed[observed["experiment"] == "historical_checkpoint"],
                               ["model", "experiment", "layer", "layer_index"])
    geo_cols = ["input_h", "input_w", "output_h", "output_w", "boundary_position_ratio", "padding_element_ratio"]
    geometry = main.groupby(["model", "layer", "layer_index"], as_index=False)[geo_cols].first()
    geometry["output_positions"] = geometry["output_h"] * geometry["output_w"]
    geometry = geometry.merge(layer.groupby(["model", "layer", "layer_index"], as_index=False).agg(
        conflict_rate=("conflict_rate", "mean"),
        influence_rate=("influential_conflict_rate", "mean"),
        eligible=("eligible", "sum"),
        kernel_type=("kernel_type", "first"),
    ), on=["model", "layer", "layer_index"])
    correlations = []
    for model, group in geometry.dropna(subset=["conflict_rate"]).groupby("model"):
        for column in ["boundary_position_ratio", "padding_element_ratio", "output_positions"]:
            x, y = group[column], group["conflict_rate"]
            rho = spearmanr(x, y).statistic if len(x) >= 3 and x.nunique() > 1 and y.nunique() > 1 else np.nan
            correlations.append({"model": model, "variable": column, "layers": len(x), "spearman_rho": rho})

    occurrence = main[main["existence"]].groupby(["model", "seed"]).agg(
        conflict_layers=("layer", "nunique"), conflict_stages=("stage", "nunique"),
    )
    gates = seed.merge(occurrence, on=["model", "seed"], how="left")
    gates[["conflict_layers", "conflict_stages"]] = gates[["conflict_layers", "conflict_stages"]].fillna(0).astype(int)
    gates["gate4_seed_replication"] = (gates["conflict_layers"] >= 2) & (gates["conflict_stages"] >= 2)
    gates["seed_above_practical_prevalence"] = gates["influential_conflict_rate"] > config["prevalence_threshold"]
    metrics = [
        "conflict_rate", "influential_conflict_rate", "cosine_mean", "angle_mean_deg", "cancellation_mean",
        "boundary_ratio_mean", "conflict_angle_median_deg", "conflict_cancellation_median",
        "conflict_boundary_ratio_median", "local_conflict_rate",
    ]
    tables = {
        "runs": runs, "training_history": histories, "seed_summary": seed,
        "architecture_intervals": interval_by_seed(seed, ["model"], metrics),
        "layer_seed_summary": layer, "layer_intervals": interval_by_seed(layer, ["model", "layer", "layer_index"], metrics),
        "stage_seed_summary": stage, "stage_intervals": interval_by_seed(stage, ["model", "stage"], metrics),
        "kernel_type_seed_summary": category, "kernel_type_intervals": interval_by_seed(category, ["model", "kernel_type"], metrics),
        "depth_seed_summary": depth, "depth_intervals": interval_by_seed(depth, ["model", "depth_band"], metrics),
        "epoch_seed_summary": epoch, "padding_seed_summary": padding, "historical_checkpoint": checkpoints,
        "layer_geometry": geometry, "geometry_correlations": pd.DataFrame(correlations),
        "seed_gates": gates, "benchmark_pairs": benchmark_summary(output),
    }
    channel_results = channel_summary(output, observations, runs)
    channel_results.to_csv(output / "tables/channel_seed_summary.csv.gz", index=False,
                           compression={"method": "gzip", "mtime": 0})
    channel_main = channel_results[(channel_results.experiment == "training") & (channel_results.padding == "zeros")]
    channel_layer = channel_main.groupby(["model", "layer", "layer_index", "channel"], as_index=False).agg(
        seeds=("conflict_rate", "count"), total_eligible=("eligible", "sum"),
        conflict_rate=("conflict_rate", "mean"), angle_mean_deg=("angle_mean_deg", "mean"),
    )
    tables["channel_layer_summary"] = channel_layer
    tables["reconstruction"] = observed.groupby(["model", "padding", "experiment"], as_index=False).agg(
        observations=("reconstruction_abs", "size"), max_abs=("reconstruction_abs", "max"),
        max_rel=("reconstruction_rel", "max"), median_rel=("reconstruction_rel", "median"),
    )
    followup = output / "stage_followup"
    if any((followup / "raw").glob("*/run.json")):
        tables["long_schedule_stages"] = followup_stages(followup, config)
    for name, table in tables.items():
        table.to_csv(output / "tables" / f"{name}.csv", index=False)
    return {**tables, "main": main, "all_observed": observed}
