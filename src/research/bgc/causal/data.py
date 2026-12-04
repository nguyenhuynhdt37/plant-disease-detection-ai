"""Group-disjoint R03 cohorts from the audited PlantVillage manifest."""

import json

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from ..data_split import sha256, subset
from ..experiment_runner import ROOT, loader


def build_cohorts(config, output):
    split_path = ROOT / config["split"]
    source = pd.read_csv(split_path)
    prior = pd.read_csv(ROOT / config["prior_subset"])
    groups_used = set(prior["group_id"])
    forbidden_test = set(source.loc[source.split.eq("test"), "group_id"])
    eligible = source[~source.group_id.isin(groups_used | forbidden_test)].copy().reset_index(drop=True)
    cohorts = [
        ("development", "probe", config["probe_cap"]),
        ("confirmation", "probe", config["probe_cap"]),
        ("development", "update", config["dev_train_cap"]),
        ("confirmation", "update", config["confirmation_train_cap"]),
    ]
    # Four independent group folds, no test images opened.
    fold = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=config["split_seed"])
    samples = []
    for (cohort, partition, cap), (_, indices) in zip(cohorts, fold.split(
        eligible, eligible["class_id"], groups=eligible["group_id"]
    )):
        chosen = subset(eligible.iloc[indices], cap, config["split_seed"])
        if chosen.class_id.nunique() != source.class_id.nunique():
            raise ValueError(f"Grouped fold omits a class: {cohort}/{partition}")
        samples.append(chosen.assign(cohort=cohort, partition=partition))
    sample = pd.concat(samples, ignore_index=True)
    for key in ("group_id", "sha256"):
        if sample.groupby(key).apply(lambda df: len(df[["cohort", "partition"]].drop_duplicates()),
                                     include_groups=False).max() != 1:
            raise RuntimeError(f"Leakage across R03 partitions: {key}")
    color = ROOT / config["data_dir"] / "raw/color"
    for row in sample.itertuples(index=False):
        if sha256(color / row.relative_path) != row.sha256:
            raise RuntimeError(f"Unexpected input digest: {row.relative_path}")
    r01 = pd.read_csv(ROOT / "results/12_boundary_gradient_audit/configs/experiment_images.csv")
    assert not set(sample.group_id) & (set(r01.group_id) | groups_used | forbidden_test)
    counts = {f"{cohort}_{part}": int(len(rows)) for (cohort, part), rows in sample.groupby(["cohort", "partition"])}
    summary = {"metadata_source_sha256": sha256(split_path), "images": counts, "known_group_overlap": 0,
               "content_sha_overlap": 0, "prior_used_groups_excluded": len(groups_used),
               "archived_test_groups_excluded": len(forbidden_test), "test_images_opened": 0,
               "unmapped_leaf_images_selected": int((~sample.mapped_leaf).sum())}
    sample.to_csv(output / "configs/cohorts.csv", index=False)
    (output / "configs/split_audit.json").write_text(json.dumps(summary, indent=2) + "\n")


def batch_frames(cohort, seed, batch_size, probe_size):
    rng = np.random.default_rng(seed)
    update, probe = [cohort[cohort.partition.eq(name)] for name in ("update", "probe")]
    pool = update.iloc[rng.permutation(len(update))].drop_duplicates("group_id")
    held = probe.iloc[rng.permutation(len(probe))].drop_duplicates("group_id").head(probe_size)
    if len(pool) < 2 * batch_size or len(held) < probe_size:
        raise ValueError("Not enough disjoint leaf groups for the requested batches.")
    return pool.iloc[:batch_size], pool.iloc[batch_size:2 * batch_size], held


def tensors(frame, config, resolution, device):
    x, y = next(iter(loader(frame, config | {"batch_size": len(frame)}, resolution, 0, False)))
    return x.to(device), y.to(device)
