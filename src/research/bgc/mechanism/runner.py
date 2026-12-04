"""Run R02 snapshot controls, independent training pairs and checkpoint replay."""

from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import mobilenet_v2

from src.models import get_simple_cnn
from src.train import evaluate_validation_loss

from ..data_split import sha256, subsets
from ..experiment_runner import ROOT, initialize, loader, phase, training_step, write_json
from ..gradient_observer import GradientObserver
from .controls import SnapshotNorm, configure_normalization, configure_padding
from .measurement import Archive


DEFAULT_CONFIG = ROOT / "configs/research/r02/main.json"
DEFAULT_OUTPUT = ROOT / "results/13_boundary_gradient_mechanism"
DOCS = ROOT / "docs/research/bgc"


def read(path: Path):
    return json.loads(path.read_text())


def load_split(config):
    split = pd.read_csv(ROOT / config["r01_split"])
    valid = (
        split["relative_path"].is_unique
        and split.groupby("group_id")["split"].nunique().max() == 1
        and split.groupby("sha256")["split"].nunique().max() == 1
        and split["split"].value_counts().to_dict() == {"train": 43440, "val": 5432, "test": 5433}
    )
    if not valid:
        raise ValueError("Expected the audited disjoint PlantVillage R01 group split.")
    return split


def prepare(config, output):
    for subdirectory in ("configs", "raw", "logs", "figures", "reports", "tables", "raw/checkpoints"):
        (output / subdirectory).mkdir(parents=True, exist_ok=True)
    frozen = output / "configs/plan.json"
    protocol_sha = sha256(DOCS / "R02_RESEARCH_PROTOCOL.md")
    if frozen.exists() and (read(frozen) != config or read(output / "configs/provenance.json")["protocol_sha256"] != protocol_sha):
        raise RuntimeError("Output already has another locked config or protocol.")
    split = load_split(config)
    train, val = subsets(split, config)
    subset_manifest = pd.concat([train, val], ignore_index=True)
    color = ROOT / config["data_dir"] / "raw/color"
    for row in subset_manifest.itertuples(index=False):
        if sha256(color / row.relative_path) != row.sha256:
            raise RuntimeError(f"Image digest changed: {row.relative_path}")
    subset_manifest.to_csv(output / "configs/subset.csv", index=False)
    probe = []
    for seed in config["seeds"]:
        indices = torch.randperm(len(val), generator=torch.Generator().manual_seed(seed)).tolist()
        for idx, index in enumerate(indices[:config["probe_batches"] * config["probe_batch_size"]]):
            row = val.iloc[index]
            probe.append({"seed": seed, "batch": idx // config["probe_batch_size"] + 1,
                          "order": idx % config["probe_batch_size"], "relative_path": row["relative_path"],
                          "class_id": int(row["class_id"]), "group_id": row["group_id"]})
    pd.DataFrame(probe).to_csv(output / "configs/probe_images.csv", index=False)
    if sha256(ROOT / config["imagenet_weights"]) != config["imagenet_sha256"]:
        raise RuntimeError("ImageNet weight digest differs from the expected torchvision weights.")
    write_json(output / "configs/provenance.json", {
        "python": sys.version, "platform": platform.platform(), "torch": torch.__version__,
        "torchvision": __import__("torchvision").__version__, "numpy": np.__version__, "pandas": pd.__version__,
        "hardware": "Apple M1 Pro, 32 GB" if config["device"] == "mps" else platform.machine(),
        "device": config["device"], "dtype": "float32", "deterministic_algorithms": True,
        "cpu_threads": config["cpu_threads"], "protocol_sha256": protocol_sha,
        "split_sha256": sha256(ROOT / config["r01_split"]), "train_images": len(train),
        "validation_images": len(val), "test_images_read": 0,
        "observer_sha256": {name: sha256(Path(__file__).parent.parent / name)
                            for name in ("spatial_mask.py", "gradient_decomposition.py", "gradient_metrics.py", "gradient_observer.py")},
        "method_sha256": {path.name: sha256(path) for path in sorted(Path(__file__).parent.glob("*.py"))
                          if path.name in {"controls.py", "projection.py", "measurement.py", "runner.py"}},
    })
    write_json(frozen, config)
    with (output / "logs/gate1_pytest.log").open("w") as log:
        subprocess.run([sys.executable, "-m", "pytest", "-q", "tests/research/bgc", "--junitxml",
                        str(output / "logs/gate1_pytest.xml")], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
    write_json(output / "logs/gate1_unit_passed.json", {"status": "passed", "protocol_sha256": protocol_sha})


def reference_model(model, initialization, classes, config, seed, checkpoint=None):
    initialize(config, seed)
    if model == "simplecnn":
        return get_simple_cnn(classes)
    model = mobilenet_v2(weights=None)
    if initialization != "random":
        model.load_state_dict(torch.load(ROOT / config["imagenet_weights"], map_location="cpu", weights_only=True))
    model.classifier[1] = nn.Linear(model.last_channel, classes)
    if checkpoint is not None:
        model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    return model


def probe_batches(config, output, seed, resolution, device):
    manifest = pd.read_csv(output / "configs/probe_images.csv")
    rows = manifest[manifest.seed.eq(seed)].sort_values(["batch", "order"])
    probe_config = config | {"batch_size": config["probe_batch_size"]}
    return [(x.to(device), y.to(device)) for x, y in loader(rows, probe_config, resolution, seed, shuffle=False)]


def tensor_digest(tensor):
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def run_probe(base, batches, context, archive, checks, device, *, projection=False, kernels=False, track_forward=True):
    model = deepcopy(base)
    configure_padding(model, context["padding"])
    configure_normalization(model, context["normalization"], context["affine"])
    model = model.eval().to(device)

    trace = []
    handles = []
    if track_forward:
        for name, layer in model.named_modules():
            if isinstance(layer, SnapshotNorm):
                def hook(_module, _args, result, name=name):
                    trace.append((name, tensor_digest(result)))
                handles.append(layer.register_forward_hook(hook))
    try:
        with GradientObserver(model) as observer:
            for idx, (x, y) in enumerate(batches, 1):
                trace.clear()
                model.zero_grad(set_to_none=True)
                logits = model(x)
                loss = F.cross_entropy(logits, y)
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Nonfinite loss for {context}")
                local = context | {"batch": idx, "run_id": f"{context['condition_id']}_b{idx}", "loss": loss.item()}
                checks.append(local | {
                    "activation_sha256": hashlib.sha256(repr(trace).encode()).hexdigest() if track_forward else "",
                    "tracked_activations": len(trace),
                    "logits_sha256": tensor_digest(logits), "loss_sha256": tensor_digest(loss),
                })
                loss.backward()
                archive.record(observer, local, components=projection, keep_kernels=kernels)
    finally:
        for handle in handles:
            handle.remove()


def verify_pairs(checks):
    frame = pd.DataFrame(checks)
    paired = frame[frame.normalization.isin(["live", "detached", "mean_only", "variance_only"])]
    keys = ["experiment", "model", "seed", "initialization", "resolution", "padding", "affine", "structure", "batch"]
    columns = ["activation_sha256", "logits_sha256", "loss_sha256"]
    for key, group in paired.groupby(keys, dropna=False):
        expected_modes = {"live", "detached", "mean_only", "variance_only"} if (
            key[0] == "exp01" and key[6] == "inherited"
        ) else {"live", "detached"}
        if set(group.normalization) != expected_modes:
            raise RuntimeError(f"Incomplete same-forward conditions: {key}")
        if not group.tracked_activations.gt(0).all() or group[columns].nunique().max() != 1:
            raise RuntimeError(f"Same-forward check failed: {key}")
    return frame


def context(experiment, model, seed, initialization, resolution, padding, mode, affine, structure="model"):
    return {"experiment": experiment, "model": model, "seed": seed, "initialization": initialization,
            "resolution": resolution, "padding": padding, "normalization": mode, "affine": affine, "structure": structure,
            "condition_id": f"{experiment}_{model}_{seed}_{initialization}_{resolution}_{padding}_{mode}_{affine}_{structure}"}


def controlled_block(groups, seed, classes):
    generator = torch.Generator().manual_seed(seed)
    shared = torch.randn(16, 16, 3, 3, generator=generator)
    width = 16 // groups
    filters = torch.stack([shared[o, (o // width) * width:(o // width + 1) * width] for o in range(16)])
    filters = F.normalize(filters.flatten(1), dim=1).view_as(filters)
    model = nn.Sequential(
        nn.Conv2d(16, 16, 3, stride=1, padding=1, groups=groups, bias=False),
        nn.BatchNorm2d(16), nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(16, classes),
    )
    with torch.no_grad():
        model[0].weight.copy_(filters)
        model[-1].weight.copy_(torch.randn(classes, 16, generator=generator) / 4)
        model[-1].bias.zero_()
    return model


def snapshots(config, output, device, *, replay=False):
    prefix = "finetune" if replay else "snapshot"
    classes = pd.read_csv(output / "configs/subset.csv")["class_id"].nunique()
    resolution = config["image_size"]
    for seed in config["seeds"]:
        destination = output / f"raw/{prefix}_{seed}.csv.gz"
        if (output / f"raw/{prefix}_{seed}_checks.csv.gz").is_file():
            continue
        archive, checks = Archive(config), []
        batches = probe_batches(config, output, seed, resolution, device)

        def probe(base, experiment, name, initialization, mode, *, padding="zeros", affine="inherited",
                  size=resolution, batch_data=batches, structure="model", projection=False, kernels=False):
            design = context(experiment, name, seed, initialization, size, padding, mode, affine, structure)
            run_probe(base, batch_data, design, archive, checks, device, projection=projection, kernels=kernels,
                      track_forward=mode in {"live", "detached", "mean_only", "variance_only"})

        mobile = reference_model("mobilenetv2", "imagenet", classes, config, seed)
        if replay:
            checkpoint = output / f"raw/checkpoints/batch_seed{seed}.pth"
            if not checkpoint.is_file():
                raise FileNotFoundError(f"EXP06 needs the completed EXP03 BN checkpoint {checkpoint}")
            mobile.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
            for mode in ("live", "detached"):
                probe(mobile, "exp06", "mobilenetv2", "finetuned", mode, projection=True)
        else:
            models = {"mobilenetv2": (mobile, "imagenet"),
                      "simplecnn": (reference_model("simplecnn", "random", classes, config, seed), "random")}
            for name, (base, initialization) in models.items():
                for mode in ("live", "detached", "mean_only", "variance_only", "running"):
                    primary = mode in {"live", "detached"}
                    probe(base, "exp01", name, initialization, mode, projection=True, kernels=primary)
                for mode in ("live", "detached"):
                    probe(base, "exp01", name, initialization, mode, affine="identity", projection=True)
                for mode in ("group", "instance", "none"):
                    probe(base, "exp03", name, initialization, mode, projection=True)
                for padding in ("reflect", "replicate"):
                    for mode in ("live", "detached"):
                        probe(base, "exp04", name, initialization, mode, padding=padding, projection=True)
            initialize(config, seed)
            stem = nn.Conv2d(3, 16, 3, padding=1).eval().to(device)
            with torch.no_grad():
                block_batches = [(stem(F.adaptive_avg_pool2d(x, (24, 24))), y) for x, y in batches]
            for groups, structure in ((1, "standard"), (4, "grouped"), (16, "depthwise")):
                model = controlled_block(groups, seed, classes)
                for mode in ("live", "detached"):
                    probe(model, "exp05", "controlled_block", "random", mode, size=24, batch_data=block_batches,
                          structure=structure, projection=True)
            random_model = reference_model("mobilenetv2", "random", classes, config, seed)
            for mode in ("live", "detached"):
                probe(random_model, "exp06", "mobilenetv2", "random", mode, projection=True)
            for size in config["resolutions"]:
                if size == resolution:
                    continue
                resized = probe_batches(config, output, seed, size, device)
                for mode in ("live", "detached"):
                    probe(mobile, "exp07", "mobilenetv2", "imagenet", mode, size=size,
                          batch_data=resized, projection=True)
        checks_frame = verify_pairs(checks)
        archive.save(destination, output / f"raw/{prefix}_{seed}_kernels.npz")
        checks_frame.to_csv(output / f"raw/{prefix}_{seed}_checks.csv.gz", index=False,
                            compression={"method": "gzip", "mtime": 0})
        print(f"{prefix} seed {seed}: {len(checks)} forwards, {len(archive.rows)} layer/component rows", flush=True)
        if device.type == "mps":
            torch.mps.empty_cache()


def train_arm(config, output, device, seed, normalization, epochs, followup):
    run = f"{'long' if followup else 'train'}_{normalization}_seed{seed}"
    destination = output / f"raw/{run}"
    if (destination / "run.json").is_file():
        return
    destination.mkdir(exist_ok=True)
    subsets_frame = pd.read_csv(output / "configs/subset.csv")
    train = subsets_frame[subsets_frame.split.eq("train")]
    val = subsets_frame[subsets_frame.split.eq("val")]
    model = reference_model("mobilenetv2", "imagenet", train.class_id.nunique(), config, seed)
    if normalization == "group":
        configure_normalization(model, "group")
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"])
    criterion = nn.CrossEntropyLoss()
    train_batches = loader(train, config, config["image_size"], seed, shuffle=True)
    val_batches = loader(val, config, config["image_size"], seed, shuffle=False)
    archive, history = Archive(config), []
    with GradientObserver(model) as observer:
        for epoch in range(1, epochs + 1):
            start = perf_counter()
            model.train()
            loss_sum = 0.0
            stage = phase(epoch, epochs)
            for batch, (x, y) in enumerate(train_batches, 1):
                x, y = x.to(device), y.to(device)
                observer.enabled = batch == config["observe_batch"]
                loss = training_step(model, x, y, optimizer, criterion)
                if observer.enabled:
                    archive.record(observer, {"experiment": "exp08", "model": "mobilenetv2", "run_id": f"{run}_e{epoch}",
                                              "normalization": normalization, "seed": seed, "epoch": epoch,
                                              "stage": stage, "batch": batch}, components=True)
                optimizer.step()
                loss_sum += loss.item() * len(y)
            observer.enabled = False
            val_loss, accuracy, f1 = evaluate_validation_loss(model, val_batches, criterion, device)
            history.append({"epoch": epoch, "stage": stage, "train_loss": loss_sum / len(train),
                            "val_loss": val_loss, "val_accuracy": accuracy, "val_macro_f1": f1,
                            "seconds": perf_counter() - start})
            print(f"{run} {epoch:02}/{epochs}: train={history[-1]['train_loss']:.4f} val={val_loss:.4f} "
                  f"acc={accuracy:.4f} f1={f1:.4f} ({history[-1]['seconds']:.1f}s)", flush=True)
    pd.DataFrame(history).to_csv(destination / "history.csv", index=False)
    archive.save(destination / "layers.csv.gz")
    checkpoint_sha = None
    if normalization == "batch" and not followup:
        checkpoint = output / f"raw/checkpoints/{normalization}_seed{seed}.pth"
        torch.save({name: value.detach().cpu() for name, value in model.state_dict().items()}, checkpoint)
        checkpoint_sha = sha256(checkpoint)
    losses = np.array([row["val_loss"] for row in history[-3:]])
    relative = np.abs(np.diff(losses)) / np.maximum(losses[:-1], config["epsilon"])
    write_json(destination / "run.json", {"run": run, "seed": seed, "device": str(device), "epochs": epochs,
                                           "normalization": normalization, "followup": followup,
                                           "near_convergence": bool((relative <= config["convergence_relative_change"]).all()),
                                           "last_relative_changes": relative.tolist(), "checkpoint_sha256": checkpoint_sha})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "snapshots", "train", "finetuned", "analyze"])
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--arm", choices=["batch", "group", "followup"])
    args = parser.parse_args()
    config, output = read(args.config), args.output.resolve()
    if args.action == "prepare":
        prepare(config, output)
        return
    if config != read(output / "configs/plan.json"):
        raise RuntimeError("Config differs from the prepared manifest.")
    provenance = read(output / "configs/provenance.json")
    if sha256(DOCS / "R02_RESEARCH_PROTOCOL.md") != provenance["protocol_sha256"]:
        raise RuntimeError("Protocol differs from the locked manifest.")
    if read(output / "logs/gate1_unit_passed.json")["protocol_sha256"] != provenance["protocol_sha256"]:
        raise RuntimeError("Gate 1 unit check is missing for the selected protocol.")
    if args.action == "analyze":
        from .analysis import analyze
        analyze(config, output)
        return
    device = torch.device(config["device"])
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("The frozen R02 config requires a Metal-enabled MPS process.")
    if args.action in {"snapshots", "finetuned"}:
        snapshots(config, output, device, replay=args.action == "finetuned")
    elif args.action == "train":
        from .analysis import snapshot_gate
        gate = snapshot_gate(config, output)
        if not gate["passes"]:
            raise RuntimeError(f"Gate 2 did not trigger preregistered paired training: {gate}")
        arms = [args.arm] if args.arm else ["batch", "group", "followup"]
        for arm in arms:
            if arm == "followup":
                train_arm(config, output, device, config["followup_seed"], "batch", config["followup_epochs"], True)
            else:
                for seed in config["seeds"]:
                    train_arm(config, output, device, seed, arm, config["epochs"], False)


if __name__ == "__main__":
    main()
