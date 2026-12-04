"""Exploratory same-batch CPU/Metal and BatchNorm diagnostic, without optimizer steps."""

import argparse
from pathlib import Path

import pandas as pd
import torch
from torch import nn

from .data_split import subsets
from .experiment_runner import DEFAULT_OUTPUT, build_model, initialize, loader
from .gradient_metrics import gradient_metrics
from .gradient_observer import GradientObserver


def diagnose(output: Path) -> None:
    from .experiment_runner import read_config

    config = read_config(output / "configs/run_config.json")
    split = pd.read_csv(output / "configs/split.csv.gz")
    training, _ = subsets(split, config)
    seed = config["benchmark_seed"]
    initialize(config, seed)
    reference = build_model("mobilenetv2", split["class_id"].nunique(), config, "zeros").state_dict()
    images, labels = next(iter(loader(training, config, config["image_size"], seed, shuffle=True)))
    criterion = nn.CrossEntropyLoss()
    rows = []
    for device in ("cpu", "mps"):
        for bn_training in (True, False):
            model = build_model("mobilenetv2", split["class_id"].nunique(), config, "zeros")
            model.load_state_dict(reference)
            model = model.to(device)
            model.train(bn_training)
            model.classifier[0].eval()
            with GradientObserver(model) as observer:
                loss = criterion(model(images.to(device)), labels.to(device))
                loss.backward()
                for layer, part in observer.pop().items():
                    conv = model.get_submodule(layer)
                    metrics = gradient_metrics(
                        part.interior, part.boundary, conv.weight.grad,
                        part.interior_positions, part.boundary_positions, config["epsilon"],
                    )
                    if pd.isna(metrics["cosine"][0].item()):
                        continue
                    weight = conv.weight.detach().cpu().double().flatten()
                    i = part.interior.cpu().double().flatten()
                    b = part.boundary.cpu().double().flatten()
                    rows.append({
                        "device": device, "bn_training": bn_training, "layer": layer, "loss": loss.item(),
                        "cosine": metrics["cosine"][0].item(), "angle_deg": metrics["angle_deg"][0].item(),
                        "reconstruction_rel": metrics["reconstruction_rel"][0].item(),
                        "interior_dot_weight": torch.dot(i, weight).item(),
                        "boundary_dot_weight": torch.dot(b, weight).item(),
                        "total_dot_weight": torch.dot(i + b, weight).item(),
                    })
    pd.DataFrame(rows).to_csv(output / "tables/exploratory_backend_bn_probe.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    diagnose(parser.parse_args().output)
