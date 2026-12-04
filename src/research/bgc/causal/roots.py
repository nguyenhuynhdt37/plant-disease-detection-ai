"""Prepare R03 configuration and train small checkpoint cohorts."""

import argparse
import importlib.metadata as metadata
import json
from pathlib import Path
import platform
import subprocess
import sys

import pandas as pd
import torch
from torch import nn

from ..data_split import sha256
from ..experiment_runner import ROOT, initialize, loader, training_step, write_json
from ..mechanism.runner import reference_model
from .data import build_cohorts

DEFAULT_OUTPUT = ROOT / "results/14_boundary_gradient_causal_impact"
DEFAULT_CONFIG = ROOT / "configs/research/r03/main.json"
PROTOCOL = DEFAULT_OUTPUT / "reports/R03_RESEARCH_PROTOCOL.md"
LAYER_NAMES = {
    "mobilenetv2": ("features.0.0", "features.8.conv.1.0", "features.17.conv.1.0"),
    "simplecnn": ("features.0", "features.4", "features.12"),
}


def setup(config, output):
    for path in ("raw", "raw/checkpoints", "configs", "tables", "figures", "logs", "reports"):
        (output / path).mkdir(parents=True, exist_ok=True)
    plan = output / "configs/plan.json"
    if not plan.exists():
        build_cohorts(config, output)
        if sha256(ROOT / config["imagenet_weights"]) != config["imagenet_sha256"]:
            raise ValueError("The ImageNet V2 weights do not match the frozen digest.")
        write_json(output / "configs/environment.json", {
            "protocol_sha256": sha256(PROTOCOL), "python": sys.version, "device": config["device"],
            "hardware": "Apple M1 Pro, 32 GB" if config["device"] == "mps" else platform.machine(),
            "platform": platform.platform(), "dtype": "float32", "deterministic_algorithms": True,
            "versions": {name: metadata.version(name) for name in
                         ["torch", "torchvision", "numpy", "pandas", "scipy", "scikit-learn", "pytest", "matplotlib"]},
            "cohort_manifest_sha256": sha256(output / "configs/cohorts.csv"),
            "observer_sha256": {name: sha256(Path(__file__).parent.parent / name) for name in
                                ["gradient_observer.py", "gradient_decomposition.py", "spatial_mask.py", "gradient_metrics.py"]},
        })
        write_json(plan, config)
    guard(config, output, check_tests=False)
    with (output / "logs/gate1_pytest.log").open("w") as log:
        subprocess.run([sys.executable, "-m", "pytest", "-q", "tests/research/bgc", "--junitxml",
                        str(output / "logs/gate1.xml")], stdout=log, stderr=subprocess.STDOUT, cwd=ROOT, check=True)
    write_json(output / "logs/unit_gate.json", {"status": "pass", "protocol_sha256": sha256(PROTOCOL)})


def guard(config, output, *, check_tests=True):
    if config != json.loads((output / "configs/plan.json").read_text()):
        raise RuntimeError("Config differs from the frozen manifest.")
    if sha256(PROTOCOL) != json.loads((output / "configs/environment.json").read_text())["protocol_sha256"]:
        raise RuntimeError("Protocol differs from the frozen manifest.")
    if check_tests and json.loads((output / "logs/unit_gate.json").read_text())["protocol_sha256"] != sha256(PROTOCOL):
        raise RuntimeError("Run prepare and pass unit tests before experiments.")


def checkpoint_path(output, model, cohort, seed, epoch):
    return output / f"raw/checkpoints/{model}_{cohort}_seed{seed}_epoch{epoch}.pth"


def model_and_adam(name, classes, config, seed, device, *, initialization=None):
    init = initialization or ("imagenet" if name == "mobilenetv2" else "random")
    model = reference_model(name, init, classes, config, seed).to(device)
    lr = config["adam_lr"] if name == "mobilenetv2" else 0.001
    return model, torch.optim.Adam(model.parameters(), lr=lr, foreach=False)


def checkpoint_training(config, output, device, name, cohort, seed):
    epochs = config["checkpoint_epochs"] if name == "mobilenetv2" else [config["simplecnn_epochs"]]
    last = checkpoint_path(output, name, cohort, seed, epochs[-1])
    if last.with_suffix(".json").is_file():
        return
    manifest = pd.read_csv(output / "configs/cohorts.csv")
    frame = manifest[(manifest.cohort == cohort) & (manifest.partition == "update")]
    model, optimizer = model_and_adam(name, frame.class_id.nunique(), config, seed, device)
    batches = loader(frame, config | {"batch_size": config["train_batch_size"]}, config["image_size"], seed, True)
    criterion = nn.CrossEntropyLoss()
    history = []
    for epoch in range(epochs[-1] + 1):
        if epoch:
            total = 0.0
            model.train()
            for x, y in batches:
                loss = training_step(model, x.to(device), y.to(device), optimizer, criterion)
                optimizer.step()
                total += loss.item() * len(y)
            history.append(total / len(frame))
            print(f"{cohort} {name} seed{seed} epoch{epoch}: train CE {history[-1]:.5f}", flush=True)
        if epoch not in epochs:
            continue
        save = checkpoint_path(output, name, cohort, seed, epoch)
        temporary = save.with_suffix(".pending")
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict()}, temporary)
        temporary.replace(save)
        write_json(save.with_suffix(".json"), {
            "model": name, "cohort": cohort, "seed": seed, "epoch": epoch, "sha256": sha256(save),
            "optimizer": "Adam", "lr": optimizer.param_groups[0]["lr"], "train_ce": history,
            "train_images": len(frame), "device": str(device),
        })
    if device.type == "mps":
        torch.mps.empty_cache()


def load_root(config, output, name, cohort, seed, epoch, device, *, initialization=None):
    manifest = pd.read_csv(output / "configs/cohorts.csv")
    model, optimizer = model_and_adam(name, manifest.class_id.nunique(), config, seed, device,
                                      initialization=initialization)
    if initialization != "random":
        path = checkpoint_path(output, name, cohort, seed, epoch)
        if sha256(path) != json.loads(path.with_suffix(".json").read_text())["sha256"]:
            raise RuntimeError(f"Wrong checkpoint digest: {path}")
        state = torch.load(path, map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
    return model, optimizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "train"])
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--cohort", choices=["development", "confirmation", "simplecnn"])
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    if args.action == "prepare":
        setup(config, args.output)
        return
    guard(config, args.output)
    device = torch.device(config["device"])
    for cohort, seeds in [("development", config["dev_seeds"]), ("confirmation", config["confirmation_seeds"])]:
        if args.cohort is None or args.cohort == cohort:
            for seed in seeds:
                checkpoint_training(config, args.output, device, "mobilenetv2", cohort, seed)
    if args.cohort is None or args.cohort == "simplecnn":
        for seed in config["confirmation_seeds"]:
            checkpoint_training(config, args.output, device, "simplecnn", "confirmation", seed)


if __name__ == "__main__":
    main()
