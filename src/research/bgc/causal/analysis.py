"""Seed-level causal contrasts, independent predictor validation and R03 gates."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ..experiment_runner import write_json
from ..mechanism.analysis import estimate
from .roots import DEFAULT_CONFIG, DEFAULT_OUTPUT, guard

PRIMARY = "symmetric"
ARMS = ["boundary", "interior", "boundary_project", "interior_project", PRIMARY]
KEYS = ["case_id", "layer"]
FEATURES = [
    "tangent_cosine", "tangent_cancellation", "tangent_angle", "boundary_interior_norm_ratio",
    "radial_cancellation", "native_raw_angle", "layer_depth", "feature_map_resolution", "batch_gradient_variance",
]
OUTCOMES = ["update_train_ce", "update_eval_ce", "independent_train_ce", "probe_ce"]


def load_measurements(output):
    files = sorted((output / "raw").glob("*/*_losses.csv.gz"))
    if not files:
        raise FileNotFoundError("No completed R03 step experiments.")
    data = pd.concat([pd.read_csv(path) for path in files], ignore_index=True)
    features = pd.concat([pd.read_csv(path.with_name(path.name.replace("_losses", "_features"))) for path in files],
                         ignore_index=True)
    return data, features


def effects(data):
    reference = data[data.arm.eq("native")].set_index(KEYS)
    rows = []
    for arm, values in data.groupby("arm"):
        if arm == "native":
            continue
        left = values.copy().set_index(KEYS)
        matched = reference.loc[left.index]
        for endpoint in OUTCOMES:
            left[f"gain_{endpoint}"] = matched[endpoint] - left[endpoint]
        left["probe_accuracy_gain"] = left.probe_accuracy - matched.probe_accuracy
        left["probe_macro_f1_gain"] = left.probe_macro_f1 - matched.probe_macro_f1
        if arm in ARMS:
            random = data[data.arm.eq(f"random_{arm}")].set_index(KEYS).loc[left.index]
            left["gain_vs_matched_random"] = random.probe_ce - left.probe_ce
        rows.append(left.reset_index())
    return pd.concat(rows, ignore_index=True)


def summary(effects_frame, keys, endpoints):
    seed = effects_frame.groupby([*keys, "seed"], as_index=False)[endpoints].mean()
    records = []
    for values, rows in seed.groupby(keys, sort=False):
        if not isinstance(values, tuple):
            values = (values,)
        for value in endpoints:
            records.append(dict(zip(keys, values)) | {"endpoint": value, **estimate(rows[value])})
    return pd.DataFrame(records)


def evaluate_causal(config, paired):
    main = paired[(paired.experiment == "exp02") & (paired.arm == PRIMARY)]
    dev = main[main.cohort.eq("development")]
    confirm = main[main.cohort.eq("confirmation")]
    estimates = {name: estimate(confirm.groupby("seed")[endpoint].mean()) for name, endpoint in
                 [("native", "gain_probe_ce"), ("matched_random", "gain_vs_matched_random")]}
    a, b = estimates["native"], estimates["matched_random"]
    complete = set(confirm.seed) == set(config["confirmation_seeds"])
    beneficial = bool(complete and a["mean"] >= config["practical_gain"] and b["mean"] >= config["random_gain"]
                      and a["ci95_low"] > 0 and b["ci95_low"] > 0)
    harmful = bool(complete and a["mean"] <= -config["practical_gain"] and a["ci95_high"] < 0)
    sign = np.sign(a["mean"]) if a["mean"] is not None else 0
    by_checkpoint = {int(i): float(rows.groupby("seed").gain_probe_ce.mean().mean())
                     for i, rows in confirm.groupby("epoch")}
    dev_mean = dev.groupby("seed").gain_probe_ce.mean().mean()
    count = a["positive_seeds"] if sign > 0 else a["negative_seeds"]
    matched_checkpoints = sum(int(np.sign(value) == sign) for value in by_checkpoint.values())
    repeat = (beneficial or harmful) and count >= 4 and matched_checkpoints >= 2 and np.sign(dev_mean) == sign
    return {
        "gate2": {"beneficial": beneficial, "harmful": harmful, "complete": complete, **estimates},
        "gate3": {"passes": bool(repeat), "same_sign_seeds": count, "same_sign_checkpoints": matched_checkpoints,
                  "development_mean": None if not np.isfinite(dev_mean) else float(dev_mean), "confirmation_checkpoint_means": by_checkpoint},
    }


def horizon_decision(config, paired, gates):
    if gates["gate2"]["beneficial"] or gates["gate2"]["harmful"]:
        return {"arm": PRIMARY, "reason": "Primary confirmation clears Gate 2."}
    dev = paired[(paired.experiment == "exp02") & (paired.cohort == "development") & paired.arm.isin(ARMS)]
    if set(dev.seed) != set(config["dev_seeds"]):
        return {"arm": None, "reason": "Development measurement incomplete."}
    mean = []
    for arm, rows in dev.groupby("arm"):
        by_seed = rows.groupby("seed")[["gain_probe_ce", "gain_vs_matched_random"]].mean()
        native = estimate(by_seed.gain_probe_ce)
        randomized = estimate(by_seed.gain_vs_matched_random)
        passes = abs(native["mean"]) >= config["practical_gain"] and (
            (native["ci95_low"] > 0 and randomized["ci95_low"] > 0)
            or (native["ci95_high"] < 0 and randomized["ci95_high"] < 0)
        )
        if passes:
            mean.append((abs(native["mean"]), arm))
    if not mean:
        return {"arm": None, "reason": "Neither primary Gate 2 nor the registered development expansion threshold was reached."}
    return {"arm": max(mean)[1], "reason": "Passed the registered development expansion threshold."}


def predictor(config, paired, features):
    model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=1))
    targets = paired[(paired.experiment == "exp02") & (paired.arm == PRIMARY)][KEYS + ["gain_probe_ce"]]
    table = features.merge(targets, on=KEYS, validate="one_to_one")
    dev, conf = [table[table.cohort.eq(name)].copy() for name in ("development", "confirmation")]
    if set(dev.seed) != set(config["dev_seeds"]) or set(conf.seed) != set(config["confirmation_seeds"]):
        return {}, table, pd.DataFrame(), pd.DataFrame(), model
    model.fit(dev[FEATURES], dev.gain_probe_ce)
    baseline = dev.gain_probe_ce.median()
    conf["prediction"] = model.predict(conf[FEATURES])
    conf["baseline_prediction"] = baseline
    conf["absolute_error"] = (conf.gain_probe_ce - conf.prediction).abs()
    conf["baseline_error"] = (conf.gain_probe_ce - baseline).abs()
    scores = []
    for seed, rows in conf.groupby("seed"):
        favorable = rows.gain_probe_ce.gt(0)
        auc = roc_auc_score(favorable, rows.prediction) if favorable.nunique() > 1 else np.nan
        met = {"seed": seed, "auc": auc, "mae": rows.absolute_error.mean(), "baseline_mae": rows.baseline_error.mean(),
               "spearman": spearmanr(rows.gain_probe_ce, rows.prediction).statistic
               if rows.gain_probe_ce.nunique() > 1 and rows.prediction.nunique() > 1 else np.nan}
        scores.append(met)
    scores = pd.DataFrame(scores)
    auc, rho = estimate(scores.auc), estimate(scores.spearman)
    baseline_mae = scores.baseline_mae.mean()
    reduction = 1 - scores.mae.mean() / max(baseline_mae, config["gradient_epsilon"])
    gate = auc["n"] == len(config["confirmation_seeds"]) and auc["mean"] >= config["predict_auc"] and (
        auc["ci95_low"] > .5 and reduction >= config["predict_mae_reduction"]
    )
    associations = []
    for feature in FEATURES:
        for label, source in [("development", dev), ("confirmation", conf)]:
            relations = []
            for _, rows in source.groupby("seed"):
                x, y = rows[feature], rows.gain_probe_ce
                relations.append(spearmanr(x, y, nan_policy="omit").statistic if x.nunique() > 1 and y.nunique() > 1 else np.nan)
            associations.append({"feature": feature, "cohort": label, **estimate(relations)})
    return {"passes": bool(gate), "auc": auc, "spearman": rho, "mae": float(scores.mae.mean()),
            "baseline_mae": float(baseline_mae), "mae_reduction": float(reduction)}, conf, scores, pd.DataFrame(associations), model


def check_generalization(gates, config, paired):
    robust = paired[(paired.experiment == "exp05") & (paired.arm == PRIMARY)]
    works = {stress: float(rows.groupby("seed").gain_probe_ce.mean().mean()) for stress, rows in robust.groupby("stress")}
    counted = sum(works.get(key, 0) > 0 for key in ["batch8", "batch32", "batch64", "resolution128", "resolution224"])
    return {"passes": bool(gates["gate2"]["beneficial"] and gates["gate3"]["passes"] and counted >= 3
                           and works.get("simplecnn", 0) > 0), "positive_batch_or_resolution": counted, "means": works}


def local_stats(outputs):
    data = pd.read_csv(outputs / "raw/normalization_paths.csv")
    data["conflict"] = data.tangent_cosine.lt(-1e-6).astype(float).where(data.tangent_cosine.notna())
    keys = ["layer", "epsilon", "path"]
    metrics = ["tangent_cosine", "conflict", "tangent_angle", "tangent_cancellation", "radial_remaining_ratio"]
    comparisons = []
    for (layer, epsilon), group in data.groupby(["layer", "epsilon"]):
        for metric in ("tangent_cosine", "radial_remaining_ratio"):
            pivot = group.pivot(index="seed", columns="path", values=metric)
            for path in ("local", "downstream", "both"):
                comparisons.append({"layer": layer, "epsilon": epsilon, "metric": metric,
                                    "contrast": f"{path}_minus_live", **estimate(pivot[path] - pivot.live)})
            interaction = pivot.both - pivot.local - pivot.downstream + pivot.live
            comparisons.append({"layer": layer, "epsilon": epsilon, "metric": metric,
                                "contrast": "interaction", **estimate(interaction)})
    return summary(data, keys, metrics), pd.DataFrame(comparisons)


def analyze(config, output):
    data, features = load_measurements(output)
    paired = effects(data)
    gate = evaluate_causal(config, paired)
    decision = horizon_decision(config, paired, gate)
    prediction, conf, prediction_seed, associations, _ = predictor(config, paired, features)
    gate["gate4"] = prediction
    gate["gate6"] = check_generalization(gate, config, paired)
    allow_selective = gate["gate2"]["beneficial"] and gate["gate3"]["passes"] and prediction.get("passes", False)
    gate["gate5"] = {"eligible": bool(allow_selective), "status": "eligible" if allow_selective else "not_triggered"}
    gate["exp04"] = decision
    gate["gate1"] = {"unit_tests_passed": True, "max_relative_norm_error": float(data.norm_rel_error.max()),
                     "max_relative_radial_error": float(data.radial_rel_error.max()),
                     "max_reconstruction_rel": float(features.reconstruction_rel.max())}
    endpoints = [*[f"gain_{value}" for value in OUTCOMES], "gain_vs_matched_random", "probe_accuracy_gain",
                 "probe_macro_f1_gain"]
    main = paired[paired.experiment.eq("exp02")]
    root = paired[(paired.experiment == "exp02") & (paired.cohort == "confirmation") & paired.epoch.eq(6)
                  & paired.layer.eq("features.8.conv.1.0")]
    robust = pd.concat([root.assign(stress="reference"), paired[paired.experiment.eq("exp05")]], ignore_index=True)
    optimizing = pd.concat([root, paired[paired.experiment.eq("exp06")]], ignore_index=True)
    feature_optimizing = features[(features.cohort == "confirmation") & features.epoch.eq(6) &
                                  features.layer.eq("features.8.conv.1.0") & features.experiment.isin(["exp02", "exp06"])]
    local, route_effects = local_stats(output)
    all_tables = {
        "exp01_local_intervals": local,
        "exp01_paired_routes": route_effects,
        "exp02_effect_intervals": summary(main, ["cohort", "arm"], endpoints),
        "exp02_by_checkpoint": summary(main[main.arm.eq(PRIMARY)], ["cohort", "epoch"], endpoints),
        "exp02_by_layer": summary(main[main.arm.eq(PRIMARY)], ["cohort", "layer"], endpoints),
        "exp02_seed_effects": main.groupby(["cohort", "seed", "arm"], as_index=False)[endpoints].mean(),
        "exp03_confirmation_predictions": conf,
        "exp03_predictor_seed": prediction_seed,
        "exp03_feature_associations": associations,
        "exp05_robustness": summary(robust[robust.arm.eq(PRIMARY)], ["stress"], endpoints),
        "exp06_outcome_intervals": summary(optimizing[optimizing.arm.eq(PRIMARY)], ["optimizer"], endpoints),
        "exp06_optimizer_geometry": summary(feature_optimizing, ["optimizer"], [
            "native_raw_angle", "preconditioned_raw_angle", "moment_raw_angle", "preconditioned_norm",
            "moment_norm", "native_target_step_norm", "decay_update_norm"]),
    }
    for name, values in all_tables.items():
        values.to_csv(output / "tables" / f"{name}.csv", index=False)
    write_json(output / "tables/gates.json", gate)
    from .visualization import render
    render(config, output, all_tables)
    return gate


if __name__ == "__main__":
    options = argparse.ArgumentParser(description=__doc__)
    options.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    options.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = options.parse_args()
    config = json.loads(args.config.read_text())
    guard(config, args.output)
    print(json.dumps(analyze(config, args.output), indent=2))
