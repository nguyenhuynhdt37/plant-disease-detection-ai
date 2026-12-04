"""Analyze R02 with seed-level replication and matched contrasts."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, t

from ..experiment_runner import write_json
from ..statistics import interval_by_seed


METRICS = [
    "conflict_rate", "negative_dot_rate", "influence_rate", "cosine_mean", "angle_mean", "cancellation_mean",
    "boundary_norm_mean", "interior_norm_mean", "total_norm_mean", "radial_compensation_median",
    "tangent_boundary_fraction_median", "tangent_interior_fraction_median", "tangent_dot_fraction_median",
]
PAIR_KEYS = ["seed", "batch", "layer", "component"]


def read_snapshots(output, prefix="snapshot"):
    files = sorted(path for path in (output / "raw").glob(f"{prefix}_*.csv.gz") if not path.name.endswith("_checks.csv.gz"))
    return pd.concat([pd.read_csv(path) for path in files], ignore_index=True) if files else pd.DataFrame()


def event_columns(frame, config):
    result = frame.copy()
    eligible = result["cosine"].notna()
    conflict = result["cosine"].lt(config["conflict_cosine"])
    result["defined"] = eligible
    result["negative_dot"] = result["conflict"]
    result["conflict"] = conflict.astype(float).where(eligible)
    result["influence"] = (conflict & result["angle_deg"].ge(config["influence_angle_degrees"])).astype(float).where(eligible)
    result["zero_side"] = result["interior_norm"].eq(0) | result["boundary_norm"].eq(0)
    result["eligible_angle"] = result["angle_deg"].where(eligible)
    result["eligible_cancellation"] = result["cancellation"].where(eligible)
    return result


def seed_summary(frame, keys):
    extras = ["radial_compensation", "tangent_interior_fraction", "tangent_boundary_fraction", "tangent_dot_fraction_abs"]
    for key in extras:
        if key not in frame:
            frame = frame.assign(**{key: np.nan})
    return frame.groupby([*keys, "seed"], as_index=False, dropna=False).agg(
        observations=("cosine", "size"), eligible=("defined", "sum"), zero_side=("zero_side", "sum"),
        conflict_rate=("conflict", "mean"), negative_dot_rate=("negative_dot", "mean"),
        influence_rate=("influence", "mean"), cosine_mean=("cosine", "mean"), angle_mean=("eligible_angle", "mean"),
        cancellation_mean=("eligible_cancellation", "mean"), boundary_norm_mean=("boundary_norm", "mean"),
        interior_norm_mean=("interior_norm", "mean"), total_norm_mean=("total_norm", "mean"),
        radial_compensation_median=("radial_compensation", "median"),
        tangent_interior_fraction_median=("tangent_interior_fraction", "median"),
        tangent_boundary_fraction_median=("tangent_boundary_fraction", "median"),
        tangent_dot_fraction_median=("tangent_dot_fraction_abs", "median"),
        max_reconstruction_abs=("reconstruction_abs", "max"), max_reconstruction_rel=("reconstruction_rel", "max"),
    )


def paired_values(left, right, metric):
    matches = left[PAIR_KEYS + [metric]].merge(right[PAIR_KEYS + [metric]], on=PAIR_KEYS,
                                             suffixes=("_first", "_second"), validate="one_to_one")
    first, second = f"{metric}_first", f"{metric}_second"
    matches = matches.dropna(subset=[first, second])
    matches["delta"] = matches[first] - matches[second]
    return matches.groupby("seed", as_index=False).agg(
        eligible_pairs=("delta", "size"), first=(first, "mean"), second=(second, "mean"), delta=("delta", "mean"),
    )


def estimate(values):
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    n = len(finite)
    mean = float(finite.mean()) if n else None
    sd = float(finite.std(ddof=1)) if n > 1 else None
    margin = float(t.ppf(.975, n - 1) * sd / np.sqrt(n)) if n > 1 else None
    return {"n": n, "mean": mean, "sd": sd, "ci95_low": mean - margin if margin is not None else None,
            "ci95_high": mean + margin if margin is not None else None,
            "d_z": mean / sd if sd else None,
            "positive_seeds": int((finite > 0).sum()), "negative_seeds": int((finite < 0).sum())}


def primary(frame):
    return frame[
        frame.experiment.eq("exp01") & frame.model.eq("mobilenetv2") & frame.affine.eq("inherited")
        & frame.component.eq("full")
    ]


def snapshot_gate(config, output):
    source = event_columns(read_snapshots(output), config)
    base = primary(source)
    paired = paired_values(base[base.normalization.eq("live")], base[base.normalization.eq("detached")], "conflict")
    statistics = estimate(paired.delta)
    complete = set(paired.seed) == set(config["seeds"])
    passed = complete and statistics["mean"] >= config["mechanism_delta"] and (
        statistics["ci95_low"] is not None and statistics["ci95_low"] > config["mechanism_ci_floor"]
    ) and statistics["positive_seeds"] == len(config["seeds"])
    return {"passes": bool(passed), **statistics}


def training_tables(output, config, tables):
    histories, exposures, manifest = [], [], []
    for path in sorted((output / "raw").glob("*/run.json")):
        info = json.loads(path.read_text())
        common = dict(run=info["run"], normalization=info["normalization"], seed=info["seed"], followup=info["followup"])
        histories.append(pd.read_csv(path.parent / "history.csv").assign(**common))
        exposures.append(pd.read_csv(path.parent / "layers.csv.gz").assign(**common))
        manifest.append(info)
    if not histories:
        return {"passes_raw": False, "passes_differenced": False, "passes_consistent": False}
    history = pd.concat(histories, ignore_index=True)
    layers = event_columns(pd.concat(exposures, ignore_index=True), config)
    stats = seed_summary(layers, ["run", "normalization", "followup", "epoch", "component"])
    history = history.merge(stats[stats.component.eq("full")][
        ["run", "epoch", "conflict_rate", "influence_rate", "eligible"]
    ], on=["run", "epoch"], validate="one_to_one")
    stages = seed_summary(layers, ["run", "normalization", "followup", "stage", "component"])
    near_keys = [meta for meta in manifest if meta["near_convergence"]]
    near_results = []
    for info in manifest:
        last = layers[layers.run.eq(info["run"]) & layers.epoch.ge(info["epochs"] - 2)]
        near_results.append(seed_summary(last, ["run", "normalization", "followup", "component"])
                            .assign(near_convergence=info["near_convergence"]))
    stability = history.sort_values(["run", "epoch"]).copy()
    prior_loss = stability.groupby("run")["val_loss"].shift()
    stability["relative_change"] = (stability["val_loss"] - prior_loss).abs() / prior_loss.clip(lower=config["epsilon"])
    stability["preceding_change"] = stability.groupby("run")["relative_change"].shift()
    stability["meets_local_2percent_rule"] = (
        stability["relative_change"].le(config["convergence_relative_change"])
        & stability["preceding_change"].le(config["convergence_relative_change"])
    )
    correlations = []
    schedule = history[~history.followup]
    outcomes = ("train_loss", "val_loss", "val_accuracy", "val_macro_f1")
    for (normalization, seed), run in schedule.groupby(["normalization", "seed"]):
        run = run.sort_values("epoch")
        for metric in outcomes:
            for observation in ("conflict_rate", "influence_rate"):
                for mode in ("raw", "differenced"):
                    variables = run[[observation, metric]]
                    if mode == "differenced":
                        variables = variables.diff().dropna()
                    x, y = variables[observation], variables[metric]
                    rho = float(spearmanr(x, y).statistic) if x.nunique() > 1 and y.nunique() > 1 else np.nan
                    correlations.append({"normalization": normalization, "seed": seed, "outcome": metric,
                                         "observation": observation, "mode": mode, "rho": rho})
    correlation_table = pd.DataFrame(correlations)
    correlation_intervals = []
    for keys, group in correlation_table.groupby(["normalization", "outcome", "observation", "mode"]):
        interval = estimate(group.rho)
        direction = max(interval["positive_seeds"], interval["negative_seeds"])
        lower, upper = interval["ci95_low"], interval["ci95_high"]
        credible = (
            interval["n"] == len(config["seeds"]) and direction >= 4 and abs(interval["mean"]) >= 0.5
            and (lower > 0 or upper < 0)
        )
        correlation_intervals.append(dict(zip(["normalization", "outcome", "observation", "mode"], keys))
                                     | interval | {"gate5_pattern": bool(credible)})
    domains = pd.DataFrame(correlation_intervals)
    primary_rates = domains[domains.observation.eq("conflict_rate")]
    quality_at_end = schedule[schedule.epoch.eq(config["epochs"])]
    differences = []
    for metric in outcomes:
        pivoted = quality_at_end.pivot(index="seed", columns="normalization", values=metric).dropna()
        if {"batch", "group"} <= set(pivoted.columns):
            for seed, row in pivoted.iterrows():
                differences.append({"metric": metric, "seed": seed, "batch": row.batch,
                                    "group": row.group, "delta_bn_minus_gn": row.batch - row.group})
    differences = pd.DataFrame(differences)
    intervals_end = pd.DataFrame([{"metric": metric, **estimate(group.delta_bn_minus_gn)}
                                  for metric, group in differences.groupby("metric")]) if len(differences) else pd.DataFrame()
    tables.update({
        "training_history": history, "training_stage_seed": stages, "training_near_window": pd.concat(near_results),
        "training_runs": pd.DataFrame(manifest), "trajectory_seed_correlations": correlation_table,
        "trajectory_correlation_intervals": domains, "training_quality_pairs": differences,
        "training_quality_intervals": intervals_end,
        "training_stability_windows": stability[[
            "run", "epoch", "stage", "val_loss", "conflict_rate", "influence_rate",
            "relative_change", "preceding_change", "meets_local_2percent_rule",
        ]],
    })
    raw = primary_rates[primary_rates["mode"].eq("raw") & primary_rates.gate5_pattern]
    differenced = primary_rates[primary_rates["mode"].eq("differenced") & primary_rates.gate5_pattern]
    common = raw.merge(differenced, on=["normalization", "outcome", "observation"], suffixes=("_raw", "_diff"))
    consistent = np.sign(common.mean_raw).eq(np.sign(common.mean_diff)).any()
    return {"passes_raw": bool(len(raw)), "passes_differenced": bool(len(differenced)),
            "passes_consistent": bool(consistent), "near_convergence_runs": len(near_keys)}


def analyze(config, output):
    raw = event_columns(read_snapshots(output), config)
    replay = read_snapshots(output, "finetune")
    if not replay.empty:
        replay = event_columns(replay, config)
    main = raw[raw.experiment.eq("exp01") & raw.affine.eq("inherited")]
    alt_batch = main[main.normalization.isin(["live", "detached"])]
    default = alt_batch[alt_batch.component.eq("full")]
    both = pd.concat([raw, replay], ignore_index=True)
    exp03 = pd.concat([default[default.normalization.eq("live")], raw[raw.experiment.eq("exp03") & raw.component.eq("full")]])
    exp04 = pd.concat([default, raw[raw.experiment.eq("exp04") & raw.component.eq("full")]])
    exp05 = raw[raw.experiment.eq("exp05") & raw.component.eq("full")]
    exp06 = pd.concat([default[default.model.eq("mobilenetv2")],
                      both[both.experiment.eq("exp06") & both.component.eq("full")]])
    exp07 = pd.concat([default[default.model.eq("mobilenetv2")],
                      raw[raw.experiment.eq("exp07") & raw.component.eq("full")]])
    designs = {
        "exp01_batchnorm": (raw[raw.experiment.eq("exp01") & raw.component.eq("full")], ["model", "affine", "normalization"]),
        "exp02_projection": (alt_batch, ["model", "normalization", "component"]),
        "exp02_bn_routes": (main[main.component.isin(["radial", "tangent"])], ["model", "component", "normalization"]),
        "exp03_normalization": (exp03, ["model", "normalization"]),
        "exp04_padding": (exp04, ["model", "padding", "normalization"]),
        "exp05_groups": (exp05, ["structure", "normalization"]),
        "exp06_initialization": (exp06, ["initialization", "normalization"]),
        "exp07_resolution": (exp07, ["resolution", "normalization"]),
    }
    tables = {}
    for name, (frame, keys) in designs.items():
        summaries = seed_summary(frame, keys)
        tables[name + "_seed"] = summaries
        tables[name + "_intervals"] = interval_by_seed(summaries, keys, METRICS)

    pairs = []
    estimates = []

    def contrast(name, left, right, metric="conflict"):
        values = paired_values(left, right, metric)
        pairs.append(values.assign(contrast=name, metric=metric))
        summary = estimate(values.delta)
        estimates.append({"contrast": name, "metric": metric, **summary})
        return values

    for model in ("mobilenetv2", "simplecnn"):
        fixed = raw[raw.experiment.eq("exp01") & raw.model.eq(model) & raw.component.eq("full")]
        live = fixed[fixed.normalization.eq("live") & fixed.affine.eq("inherited")]
        for mode in ("detached", "mean_only", "variance_only", "running"):
            other = fixed[fixed.normalization.eq(mode) & fixed.affine.eq("inherited")]
            for metric in ("conflict", "influence", "cosine", "angle_deg"):
                contrast(f"{model}_live_minus_{mode}", live, other, metric)
        for mode in ("group", "instance", "none"):
            other = exp03[exp03.model.eq(model) & exp03.normalization.eq(mode)]
            contrast(f"{model}_batch_minus_{mode}", live, other)
        identity = fixed[fixed.affine.eq("identity")]
        contrast(f"{model}_identity_live_minus_detached", identity[identity.normalization.eq("live")],
                 identity[identity.normalization.eq("detached")])
        tangent = main[main.model.eq(model) & main.component.eq("tangent")]
        for mode in ("detached", "mean_only", "variance_only"):
            for metric in ("conflict", "influence"):
                contrast(f"{model}_tangent_live_minus_{mode}", tangent[tangent.normalization.eq("live")],
                         tangent[tangent.normalization.eq(mode)], metric)
        padding_effects = {}
        for padding, family in exp04[exp04.model.eq(model)].groupby("padding"):
            padding_effects[padding] = contrast(f"{model}_{padding}_live_minus_detached",
                                                family[family.normalization.eq("live")],
                                                family[family.normalization.eq("detached")])
        for padding in ("reflect", "replicate"):
            effects = padding_effects[padding].merge(padding_effects["zeros"], on="seed", suffixes=("_padding", "_zero"))
            effects["delta"] = effects["delta_padding"] - effects["delta_zero"]
            identifier = f"{model}_{padding}_vs_zero_BN_interaction"
            pairs.append(effects[["seed", "delta"]].assign(contrast=identifier, metric="conflict"))
            estimates.append({"contrast": identifier, "metric": "conflict", **estimate(effects.delta)})
    for dimension, data in [("structure", exp05), ("initialization", exp06), ("resolution", exp07)]:
        for label, part in data.groupby(dimension):
            contrast(f"{dimension}_{label}_live_minus_detached", part[part.normalization.eq("live")],
                     part[part.normalization.eq("detached")])
    for mode, part in exp05.groupby("normalization"):
        standard = part[part.structure.eq("standard")]
        for structure in ("grouped", "depthwise"):
            contrast(f"block_{structure}_minus_standard_{mode}", part[part.structure.eq(structure)], standard)
    tables["paired_seed_effects"] = pd.concat(pairs, ignore_index=True)
    effects = pd.DataFrame(estimates)
    tables["paired_effect_intervals"] = effects
    geometry_keys = ["resolution", "normalization", "layer", "depth", "kernel_type", "output_h", "output_w",
                     "boundary_position_ratio", "padding_element_ratio"]
    geometry = exp07.groupby(geometry_keys, as_index=False).agg(
        conflict_rate=("conflict", "mean"), influence_rate=("influence", "mean"), eligible=("defined", "sum"))
    geometry["output_positions"] = geometry.output_h * geometry.output_w
    tables["layer_geometry"] = geometry
    correlations = []
    for (reso, mode), rows in geometry.dropna(subset=["conflict_rate"]).groupby(["resolution", "normalization"]):
        for metric in ("boundary_position_ratio", "padding_element_ratio", "output_positions", "depth"):
            rho = spearmanr(rows[metric], rows.conflict_rate).statistic if rows.conflict_rate.nunique() > 1 else np.nan
            correlations.append({"resolution": reso, "normalization": mode, "geometry": metric,
                                 "layers": len(rows), "spearman": rho})
    tables["geometry_correlations"] = pd.DataFrame(correlations)
    baseline = alt_batch[alt_batch.model.eq("mobilenetv2") & alt_batch.normalization.eq("live")
                         & alt_batch.component.eq("tangent")]
    residual = estimate(baseline.groupby("seed")["influence"].mean())
    residual_status = ("present" if residual["ci95_low"] > config["residual_prevalence"] else
                       "below_threshold" if residual["ci95_high"] < config["residual_prevalence"] else "inconclusive")
    residual["ci95_low"] = max(0.0, residual["ci95_low"])
    residual["ci95_high"] = min(1.0, residual["ci95_high"])
    repeat_ids = ["initialization_imagenet_live_minus_detached", "initialization_finetuned_live_minus_detached",
                  *[f"resolution_{size}_live_minus_detached" for size in config["resolutions"]]]
    repeat = effects[effects.contrast.isin(repeat_ids)]
    repeat_pass = set(repeat.contrast) == set(repeat_ids) and (
        (repeat["mean"] >= config["mechanism_delta"]) & (repeat.positive_seeds >= 4)
        & (repeat.n == len(config["seeds"]))
    ).all()
    relevance = training_tables(output, config, tables)
    gates = {"gate2": snapshot_gate(config, output), "gate3": {"status": residual_status, **residual},
             "gate4": {"passes": bool(repeat_pass), "contrasts": repeat.contrast.tolist()}, "gate5": relevance}
    write_json(output / "tables/gates.json", gates)
    for name, table in tables.items():
        table.to_csv(output / "tables" / f"{name}.csv", index=False)
    from .visualization import render
    render(config, output, tables)
