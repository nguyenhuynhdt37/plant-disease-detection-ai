"""Build an R01-only PlantVillage split with connected duplicate/leaf groups."""

import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from src.data import IMAGE_EXTENSIONS


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sample_name(path: Path) -> str:
    return path.stem.split("___", 1)[-1].strip().casefold()


def make_split(dataset: Path, duplicate_manifest: Path, seed: int, destination: Path) -> None:
    image_root = dataset / "raw" / "color"
    leaf_map = dataset / "leaf-map.json"
    if not image_root.is_dir() or not leaf_map.is_file() or not duplicate_manifest.is_file():
        raise FileNotFoundError("R01 requires raw/color, upstream leaf-map.json and the audited duplicate manifest.")

    upstream = json.loads(leaf_map.read_text())
    class_dirs = sorted(folder for folder in image_root.iterdir() if folder.is_dir())
    records = []
    parents: dict[str, str] = {}
    owners: dict[tuple[str, str], str] = {}
    legacy_groups: dict[str, set[str]] = defaultdict(set)

    def find(path):
        while parents[path] != path:
            parents[path] = parents[parents[path]]
            path = parents[path]
        return path

    def connect(a, b):
        parents[find(a)] = find(b)

    for label, directory in enumerate(class_dirs):
        for path in sorted(directory.iterdir()):
            if path.suffix.lower() not in IMAGE_EXTENSIONS or not path.is_file():
                continue
            relative = path.relative_to(image_root).as_posix()
            parents[relative] = relative
            name = sample_name(path)
            groups = [group for group in upstream.get(name, []) if group.startswith(directory.name + ":::")]
            canonical = re.sub(r"(?:[ _-]+copy(?:[ _-]*\d+)?)+$", "", name)
            digest = sha256(path)
            identities = [("leaf", g) for g in groups] + [
                ("name", f"{directory.name}/{canonical}"), ("bytes", digest),
            ]
            for key in identities:
                connect(relative, owners.setdefault(key, relative))
            records.append((relative, directory.name, label, bool(groups), digest))
            for group in groups:
                legacy_groups[group].add(relative)

    duplicate_pairs = []
    for row in pd.read_csv(duplicate_manifest).itertuples(index=False):
        if row.source_dataset != "color":
            continue
        a, b = [str(path).removeprefix("color/") for path in (row.image_path_1, row.image_path_2)]
        if a in parents and b in parents:
            connect(a, b)
            duplicate_pairs.append((a, b))

    frame = pd.DataFrame(records, columns=["relative_path", "class_name", "class_id", "mapped_leaf", "sha256"])
    if frame.empty or (frame.groupby("class_id").size() < 10).any():
        raise ValueError("R01 needs the full color dataset and at least 10 images per class.")
    frame["group_id"] = frame["relative_path"].map(find)
    frame["split"] = "train"
    folds = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=seed)
    for fold, (_, indices) in enumerate(folds.split(frame, frame["class_id"], groups=frame["group_id"])):
        if fold < 2:
            frame.loc[indices, "split"] = ("test", "val")[fold]

    if frame.groupby("group_id")["split"].nunique().max() != 1:
        raise RuntimeError("Leaf or duplicate group crosses split boundaries.")
    counts = frame.groupby(["class_id", "split"]).size().unstack(fill_value=0)
    if (counts.reindex(columns=["train", "val", "test"], fill_value=0) == 0).any().any():
        raise RuntimeError("Grouped split omits at least one class in a partition.")

    destination.mkdir(parents=True, exist_ok=True)
    frame.to_csv(destination / "split.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
    summary = {
        "split_seed": seed,
        "counts": dict(Counter(frame["split"])),
        "classes": len(class_dirs),
        "leaf_map_sha256": sha256(leaf_map),
        "mapped_images": int(frame["mapped_leaf"].sum()),
        "unmapped_images": int((~frame["mapped_leaf"]).sum()),
        "upstream_leaf_groups": len(legacy_groups),
        "connected_groups": frame["group_id"].nunique(),
        "exact_content_duplicate_images_beyond_first": int(frame["sha256"].duplicated().sum()),
        "audited_dhash_pairs_merged": len(duplicate_pairs),
        "cross_split_connected_groups": 0,
    }
    (destination / "split_audit.json").write_text(json.dumps(summary, indent=2) + "\n")
    counts.to_csv(destination / "split_class_counts.csv")


def subset(frame: pd.DataFrame, limit: int | None, seed: int) -> pd.DataFrame:
    if limit is None:
        return frame
    parts = [rows.sample(n=min(limit, len(rows)), random_state=seed)
             for _, rows in frame.groupby("class_id")]
    return pd.concat(parts, ignore_index=True)


def subsets(split: pd.DataFrame, config: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    return (
        subset(split[split["split"] == "train"], config["train_per_class"], config["split_seed"]),
        subset(split[split["split"] == "val"], config["val_per_class"], config["split_seed"]),
    )
