"""Run and archive R01 measurements without modifying historical artifacts."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from copy import deepcopy
from importlib import metadata
import json
from pathlib import Path
import platform
import resource
import statistics
import subprocess
import sys
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision.models import mobilenet_v2

from src.data import PlantDataset
from src.models import get_simple_cnn
from src.train import evaluate_validation_loss
from src.utils import get_basic_transform, set_seed

from .data_split import make_split, sha256, subset, subsets
from .gradient_metrics import METRICS, gradient_metrics
from .gradient_observer import GradientObserver

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG = ROOT / "configs/research/r01/main.json"
DEFAULT_OUTPUT = ROOT / "results/12_boundary_gradient_audit"


def read_config(path: Path) -> dict:
    return json.loads(path.read_text())


def write_json(path: Path, data) -> None:
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def initialize(config: dict, seed: int) -> None:
    torch.set_num_threads(config["cpu_threads"])
    torch.use_deterministic_algorithms(True)
    set_seed(seed)


def build_model(name: str, num_classes: int, config: dict, padding: str) -> nn.Module:
    if name == "simplecnn":
        model = get_simple_cnn(num_classes)
    elif name == "mobilenetv2":
        weights_path = ROOT / config["imagenet_weights"]
        digest = sha256(weights_path)
        if digest != config["imagenet_sha256"]:
            raise ValueError(f"Unexpected ImageNet weight digest {digest}")
        model = mobilenet_v2(weights=None)
        model.load_state_dict(torch.load(weights_path, map_location="cpu", weights_only=True))
        model.classifier[1] = nn.Linear(model.last_channel, num_classes)
    else:
        raise ValueError(f"Unknown R01 model {name!r}")
    for conv in model.modules():
        if isinstance(conv, nn.Conv2d) and conv.padding != (0, 0) and padding != "zeros":
            # Non-zero modes also need Conv2d's constructor-resolved padding widths.
            conv.padding_mode = padding
    return model


def loader(frame: pd.DataFrame, config: dict, image_size: int, seed: int, shuffle: bool) -> DataLoader:
    data = PlantDataset(frame, ROOT / config["data_dir"] / "raw", "color", get_basic_transform(image_size))
    return DataLoader(
        data, batch_size=config["batch_size"], shuffle=shuffle,
        generator=torch.Generator().manual_seed(seed), num_workers=0,
    )


def kernel_type(layer: nn.Conv2d) -> str:
    if layer.kernel_size == (1, 1):
        return "pointwise"
    if layer.groups == layer.in_channels and layer.groups > 1:
        return "depthwise"
    return "standard" if layer.groups == 1 else "grouped"


def phase(epoch: int, epochs: int) -> str:
    return ("early", "middle", "late")[min(2, 3 * (epoch - 1) // epochs)]


class Measurements:
    """Keep rectangular channel arrays with one metadata ID per layer/batch."""

    def __init__(self, config: dict):
        self.config = config
        self.layers = []
        self.channel_values = []
        self.offsets = [0]

    def record(self, observer, epoch: int, batch: int, stage: str, batch_size: int) -> None:
        collected = observer.pop()
        for index, (name, conv) in enumerate(observer.layers.items()):
            info = {
                "observation_id": len(self.layers), "epoch": epoch, "batch": batch, "stage": stage,
                "batch_size": batch_size, "layer": name, "layer_index": index,
                "kernel_type": kernel_type(conv), "kernel_h": conv.kernel_size[0], "kernel_w": conv.kernel_size[1],
                "stride_h": conv.stride[0], "stride_w": conv.stride[1], "dilation_h": conv.dilation[0],
                "dilation_w": conv.dilation[1], "groups": conv.groups, "padding_mode": conv.padding_mode,
                "in_channels": conv.in_channels, "out_channels": conv.out_channels,
                "weight_status": "trainable" if conv.weight.requires_grad else "frozen",
                "status": "observed" if name in collected else ("no_grad" if conv.weight.requires_grad else "frozen"),
            }
            if conv.weight.requires_grad and name not in collected:
                raise RuntimeError(f"No gradient observation for trainable layer {name}")
            if name in collected:
                self._add_metrics(info, collected[name], conv.weight.grad)
            else:
                self.offsets.append(self.offsets[-1])
            self.layers.append(info)

    def _add_metrics(self, info: dict, parts, actual) -> None:
        values = gradient_metrics(
            parts.interior, parts.boundary, actual, parts.interior_positions, parts.boundary_positions,
            self.config["epsilon"],
        )
        abs_err = values["reconstruction_abs"][0].item()
        actual_norm = values["autograd_norm"][0].item()
        if not np.isfinite(abs_err) or abs_err > self.config["reconstruction_atol"] + self.config["reconstruction_rtol"] * actual_norm:
            raise RuntimeError(f"Gate 1: reconstruction failed for {info}: error={abs_err:.6g}, reference={actual_norm:.6g}")
        spatial = parts.spatial
        output_h, output_w = spatial.interior.shape
        info.update(
            input_h=parts.input_hw[0], input_w=parts.input_hw[1], output_h=output_h, output_w=output_w,
            padding_left=spatial.padding[0], padding_right=spatial.padding[1],
            padding_top=spatial.padding[2], padding_bottom=spatial.padding[3],
            interior_position_count=spatial.interior_count, boundary_position_count=spatial.boundary_count,
            interior_batch_positions=parts.interior_positions, boundary_batch_positions=parts.boundary_positions,
            boundary_position_ratio=spatial.boundary_count / (output_h * output_w),
            padding_element_ratio=spatial.padding_elements / spatial.sampled_elements,
            eligible_channels=int(values["cosine"][1:].isfinite().sum()),
            channel_conflict_rate=values["conflict"][1:].nanmean().item(),
        )
        info.update({key: tensor[0].item() for key, tensor in values.items()})
        channels = torch.stack([values[key][1:] for key in METRICS], dim=1).numpy().astype(np.float32)
        self.channel_values.append(channels)
        self.offsets.append(self.offsets[-1] + len(channels))

    def save(self, destination: Path) -> None:
        pd.DataFrame(self.layers).to_csv(destination / "layers.csv", index=False)
        values = np.concatenate(self.channel_values) if self.channel_values else np.empty((0, len(METRICS)))
        np.savez_compressed(destination / "channels.npz", values=values, columns=np.array(METRICS),
                            offsets=np.array(self.offsets))

    def reset(self) -> None:
        self.layers.clear()
        self.channel_values.clear()
        self.offsets[:] = [0]


def training_step(model, inputs, labels, optimizer, criterion):
    optimizer.zero_grad(set_to_none=True)
    loss = criterion(model(inputs), labels)
    loss.backward()
    return loss


def train(config, name, seed, padding, train, val, num_classes, device, destination):
    initialize(config, seed)
    model = build_model(name, num_classes, config, padding).to(device)
    batches = loader(train, config, config["image_size"], seed, shuffle=True)
    validation = loader(val, config, config["image_size"], seed, shuffle=False)
    if not set(config["observe_batches"]) <= set(range(1, len(batches) + 1)):
        raise ValueError("Observation batches must exist in each training epoch.")
    criterion = nn.CrossEntropyLoss()
    archive = Measurements(config)
    history = []
    optimizer = None
    previous_frozen = None
    with GradientObserver(model) as observer:
        for epoch in range(1, config["epochs"] + 1):
            start = perf_counter()
            model.train()
            frozen = name == "mobilenetv2" and epoch <= config["mobile_frozen_epochs"]
            if frozen != previous_frozen:
                lr = config["learning_rate"]
                if name == "mobilenetv2":
                    model.features.requires_grad_(not frozen)
                    if not frozen:
                        lr = config["mobile_finetune_lr"]
                optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr)
                previous_frozen = frozen
            if frozen:
                model.features.eval()
            loss_sum = 0.0
            stage = phase(epoch, config["epochs"])
            for batch, (x, y) in enumerate(batches, 1):
                x, y = x.to(device), y.to(device)
                observer.enabled = batch in config["observe_batches"]
                loss = training_step(model, x, y, optimizer, criterion)
                if observer.enabled:
                    archive.record(observer, epoch, batch, stage, len(y))
                optimizer.step()
                loss_sum += loss.item() * len(y)
            observer.enabled = False
            val_loss, accuracy, f1 = evaluate_validation_loss(model, validation, criterion, device)
            history.append({
                "epoch": epoch, "stage": stage, "frozen": frozen, "lr": optimizer.param_groups[0]["lr"],
                "train_loss": loss_sum / len(train), "val_loss": val_loss, "val_accuracy": accuracy,
                "val_macro_f1": f1, "epoch_seconds": perf_counter() - start,
            })
            print(f"{destination.name} epoch {epoch}: train={history[-1]['train_loss']:.4f} "
                  f"val={val_loss:.4f} f1={f1:.4f} ({history[-1]['epoch_seconds']:.1f}s)", flush=True)
    archive.save(destination)
    pd.DataFrame(history).to_csv(destination / "history.csv", index=False)
    end = [item["val_loss"] for item in history[-3:]]
    converged = len(end) == 3 and all(abs(a - b) / max(a, config["epsilon"]) <= config["convergence_relative_change"]
                                      for a, b in zip(end, end[1:]))
    write_json(destination / "run.json", {
        "model": name, "seed": seed, "padding": padding, "experiment": "training",
        "converged_by_rule": converged, "train_images": len(train), "val_images": len(val),
        "image_size": config["image_size"], "device": str(device),
    })


def probe_checkpoint(config, train_split, num_classes, destination):
    weights = ROOT / config["historical_checkpoint"]
    if not weights.is_file():
        write_json(destination / "skipped.json", {"reason": "Historical checkpoint absent", "path": str(weights)})
        return
    seed = 42
    initialize(config, seed)
    legacy = set(pd.read_csv(ROOT / config["historical_train_manifest"])["relative_path"])
    train = train_split[train_split["relative_path"].isin(legacy)]
    train = subset(train, config["train_per_class"], config["split_seed"])
    model = get_simple_cnn(num_classes)
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    model.eval()
    archive = Measurements(config)
    criterion = nn.CrossEntropyLoss()
    with GradientObserver(model) as observer:
        for step, (x, y) in enumerate(loader(train, config, 128, seed, shuffle=False), 1):
            model.zero_grad(set_to_none=True)
            criterion(model(x), y).backward()
            archive.record(observer, 0, step, "historical_checkpoint", len(y))
    archive.save(destination)
    train[["relative_path", "class_id", "group_id"]].to_csv(destination / "probe_images.csv", index=False)
    write_json(destination / "run.json", {
        "model": "simplecnn", "seed": seed, "padding": "zeros", "experiment": "historical_checkpoint",
        "image_size": 128, "device": "cpu", "checkpoint_sha256": sha256(weights),
    })


def validate_device(config, train_frame, num_classes, models, device, output):
    seed = config["benchmark_seed"]
    initialize(config, seed)
    batches = iter(loader(train_frame, config, config["image_size"], seed, shuffle=True))
    x, y = [value.to(device) for value in next(batches)]
    criterion = nn.CrossEntropyLoss()
    validation = {}
    for name in models:
        model = build_model(name, num_classes, config, "zeros").to(device).train()
        observed = deepcopy(model)
        optimizers = [torch.optim.Adam(net.parameters()) for net in (model, observed)]
        archive = Measurements(config)
        with GradientObserver(observed) as observer:
            for step in range(2):
                outputs, losses = [], []
                for net, optimizer in zip((model, observed), optimizers):
                    set_seed(seed + step)
                    optimizer.zero_grad(set_to_none=True)
                    outputs.append(net(x))
                    losses.append(criterion(outputs[-1], y))
                    losses[-1].backward()
                if not (torch.equal(*outputs) and torch.equal(*losses)):
                    raise RuntimeError(f"Gate 1: output/loss differed on {device} for {name}.")
                archive.record(observer, 1, step + 1, "device_validation", len(y))
                for plain, measured in zip(model.parameters(), observed.parameters()):
                    if not torch.equal(plain.grad, measured.grad):
                        raise RuntimeError(f"Gate 1: original gradient differed on {device} for {name}.")
                for opt in optimizers:
                    opt.step()
                for plain, measured in zip(model.state_dict().values(), observed.state_dict().values()):
                    if not torch.equal(plain, measured):
                        raise RuntimeError(f"Gate 1: model state differed on {device} for {name}.")
                plain_state, measured_state = [opt.state_dict()["state"] for opt in optimizers]
                for parameter in plain_state:
                    for key in plain_state[parameter]:
                        if not torch.equal(plain_state[parameter][key], measured_state[parameter][key]):
                            raise RuntimeError(f"Gate 1: optimizer state differed on {device} for {name}.")
        validation[name] = {
            "bitwise_equal_observer_on_off": True, "steps": 2, "seed": seed,
            "max_reconstruction_abs": max(row["reconstruction_abs"] for row in archive.layers),
            "max_reconstruction_rel": max(row["reconstruction_rel"] for row in archive.layers),
            "code_sha256": sha256(Path(__file__)),
        }
    write_json(output / f"logs/device_{device.type}_validation.json", validation)


def benchmark_worker(config, train, num_classes, name, observed, pair, device):
    seed = config["benchmark_seed"] + pair
    initialize(config, seed)
    model = build_model(name, num_classes, config, "zeros").to(device)
    model.train()
    batches = [(x.to(device), y.to(device)) for x, y in loader(train, config, config["image_size"], seed, shuffle=True)]
    optimizer = torch.optim.Adam(model.parameters(), lr=config["mobile_finetune_lr"] if name == "mobilenetv2"
                                 else config["learning_rate"])
    criterion = nn.CrossEntropyLoss()
    archive = Measurements(config)
    warmup, repeat = config["benchmark_warmup"], config["benchmark_steps"]
    times = []
    device_memory = []
    if device.type == "mps":
        torch.mps.synchronize()
    with GradientObserver(model) if observed else nullcontext() as observer:
        for step in range(warmup + repeat):
            x, y = batches[step % len(batches)]
            start = perf_counter()
            training_step(model, x, y, optimizer, criterion)
            if observer is not None:
                archive.record(observer, 1, step + 1, "benchmark", len(y))
                archive.reset()
            optimizer.step()
            if device.type == "mps":
                torch.mps.synchronize()
                device_memory.append(torch.mps.driver_allocated_memory() / (1024 ** 2))
            if step >= warmup:
                times.append(1000 * (perf_counter() - start))
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    bytes_per_unit = 1 if sys.platform == "darwin" else 1024
    return {"model": name, "observed": observed, "pair": pair, "seed": seed, "device": str(device),
            "median_step_ms": statistics.median(times), "peak_rss_mib": peak * bytes_per_unit / (1024 ** 2),
            "max_post_step_mps_driver_mib": max(device_memory, default=None),
            "step_ms": times}


def benchmark(config_file, config, output, models, device):
    for name in models:
        rows = []
        for pair in range(config["benchmark_repeats"]):
            for observed in (("off", "on") if pair % 2 == 0 else ("on", "off")):
                result = subprocess.check_output([
                    sys.executable, "-m", __package__ + ".experiment_runner", "_benchmark", "--config",
                    str(config_file), "--output", str(output), "--model", name, "--observed", observed,
                    "--pair", str(pair), "--device", str(device),
                ], cwd=ROOT, text=True)
                rows.append(json.loads(result))
        write_json(output / f"raw/benchmark_{name}.json", rows)


def prepare(config: dict, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    for name in ("raw", "tables", "figures", "reports", "configs", "logs"):
        (output / name).mkdir(exist_ok=True)
    snapshot = output / "configs/run_config.json"
    if snapshot.is_file() and read_config(snapshot) != config:
        raise RuntimeError("This output directory has another frozen configuration; supply a new --output.")
    if not (output / "configs/split_audit.json").exists():
        make_split(ROOT / config["data_dir"], ROOT / config["duplicate_manifest"], config["split_seed"],
                   output / "configs")
    write_json(snapshot, config)
    split = pd.read_csv(output / "configs/split.csv.gz")
    manifest = pd.concat(subsets(split, config))
    manifest[["split", "relative_path", "class_id", "group_id"]].to_csv(
        output / "configs/experiment_images.csv", index=False,
    )
    hardware = platform.processor() or platform.machine()
    hardware_details = {}
    if sys.platform == "darwin":
        query = subprocess.run(["/usr/sbin/system_profiler", "SPHardwareDataType", "-json"],
                               capture_output=True, text=True, check=False)
        if query.returncode == 0:
            profile = json.loads(query.stdout)["SPHardwareDataType"][0]
            hardware = profile.get("chip_type", hardware)
            hardware_details = {key: profile[key] for key in ("number_processors", "physical_memory") if key in profile}
    write_json(output / "configs/environment.json", {
        "python": sys.version, "platform": platform.platform(), "hardware": hardware, "device": "cpu",
        "cpu_threads": config["cpu_threads"], "dtype": "float32", "deterministic_algorithms": True,
        "hardware_details": hardware_details,
        "versions": {name: metadata.version(name) for name in
                     ("torch", "torchvision", "numpy", "pandas", "Pillow", "scikit-learn", "scipy", "matplotlib", "pytest")},
        "protocol_sha256": sha256(ROOT / "docs/research/bgc/R01_RESEARCH_PROTOCOL.md"),
        "experiment_design_sha256": sha256(ROOT / "docs/research/bgc/R01_EXPERIMENT_DESIGN.md"),
        "observer_code_sha256": {source.name: sha256(source) for source in sorted(Path(__file__).parent.glob("*.py"))
                                 if source.name in {"spatial_mask.py", "gradient_decomposition.py", "gradient_observer.py",
                                                    "gradient_metrics.py", "experiment_runner.py", "data_split.py"}},
    })
    with (output / "logs/exp01_pytest.log").open("w") as log:
        subprocess.run([sys.executable, "-m", "pytest", "-q", "tests/research/bgc", "--junitxml",
                        str(output / "logs/exp01_junit.xml")], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)


def run_if_needed(destination, function, *args):
    if (destination / "run.json").exists():
        return
    destination.mkdir(exist_ok=True)
    function(*args, destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "run", "checkpoint", "benchmark", "analyze",
                                           "validate_device", "_benchmark"])
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--model", choices=["simplecnn", "mobilenetv2"])
    parser.add_argument("--device", choices=["cpu", "mps"], default="cpu")
    parser.add_argument("--observed", choices=["on", "off"])
    parser.add_argument("--pair", type=int, default=0)
    args = parser.parse_args()
    config_file, output = args.config.resolve(), args.output.resolve()
    config = read_config(config_file)
    if args.action == "prepare":
        prepare(config, output)
        return
    if args.action == "analyze":
        from .statistics import analyze
        from .visualization import render

        render(output, config, analyze(output, config))
        return
    if read_config(output / "configs/run_config.json") != config:
        raise RuntimeError("Run prepare with the selected config/output first.")
    import xml.etree.ElementTree as ET

    test_report = ET.parse(output / "logs/exp01_junit.xml").getroot()
    suites = [test_report] if test_report.tag == "testsuite" else test_report.findall("testsuite")
    if not suites or any(int(suite.get(attr, 0)) for suite in suites for attr in ("errors", "failures", "skipped")):
        raise RuntimeError("Scientific experiments require a passing Gate 1 test report.")

    split = pd.read_csv(output / "configs/split.csv.gz")
    train_frame, val_frame = subsets(split, config)
    num_classes = split["class_id"].nunique()
    models = (args.model,) if args.model else config["models"]
    device = torch.device(args.device)
    if device.type == "mps":
        if not torch.backends.mps.is_available():
            raise RuntimeError("MPS needs a Metal-enabled process on this Mac.")
        if args.action != "validate_device":
            validation = read_config(output / "logs/device_mps_validation.json")
            if any(not validation.get(model, {}).get("bitwise_equal_observer_on_off") for model in models):
                raise RuntimeError("Run validate_device for the selected model before using MPS.")
    if args.action == "_benchmark":
        print(json.dumps(benchmark_worker(config, train_frame, num_classes, args.model,
                                          args.observed == "on", args.pair, device)))
    elif args.action == "validate_device":
        validate_device(config, train_frame, num_classes, models, device, output)
    elif args.action == "benchmark":
        benchmark(config_file, config, output, models, device)
    elif args.action == "checkpoint":
        run_if_needed(output / "raw/simplecnn_historical_checkpoint", probe_checkpoint, config,
                      split[split["split"] == "train"], num_classes)
    elif args.action == "run":
        for name in models:
            for seed in config["seeds"]:
                run_if_needed(output / f"raw/{name}_zeros_seed{seed}", train, config, name, seed, "zeros",
                              train_frame, val_frame, num_classes, device)
            if name == "simplecnn" and config["padding_comparison_seed"] is not None:
                seed = config["padding_comparison_seed"]
                for padding in ("reflect", "replicate"):
                    run_if_needed(output / f"raw/{name}_{padding}_seed{seed}", train, config, name, seed, padding,
                                  train_frame, val_frame, num_classes, device)


if __name__ == "__main__":
    main()
