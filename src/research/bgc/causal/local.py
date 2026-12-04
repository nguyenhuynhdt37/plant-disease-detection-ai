"""Factorial local/downstream normalization Jacobian probes on R02 snapshots."""

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path

import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from ..data_split import sha256
from ..experiment_runner import ROOT
from ..gradient_metrics import gradient_metrics
from ..gradient_observer import GradientObserver
from ..mechanism.controls import SnapshotNorm
from ..mechanism.projection import project
from ..mechanism.runner import reference_model, tensor_digest
from .data import batch_frames, tensors
from .roots import DEFAULT_CONFIG, DEFAULT_OUTPUT, LAYER_NAMES, guard


LOCAL_BN = dict(zip(LAYER_NAMES["mobilenetv2"], ("features.0.1", "features.8.conv.1.1", "features.17.conv.1.1")))


def experiment(config, output):
    guard(config, output)
    device = torch.device(config["device"])
    cohort = pd.read_csv(output / "configs/cohorts.csv").query("cohort == 'development'")
    rows = []
    checkpoint_dir = ROOT / config["r02_checkpoints"]
    for seed in config["dev_seeds"]:
        frame, _, _ = batch_frames(cohort, 310300 + seed, config["batch_size"], config["probe_size"])
        x, y = tensors(frame, config, config["image_size"], device)
        base = reference_model("mobilenetv2", "imagenet", cohort.class_id.nunique(), config, seed)
        checkpoint = checkpoint_dir / f"batch_seed{seed}.pth"
        previous = checkpoint_dir.parent / f"train_batch_seed{seed}/run.json"
        if sha256(checkpoint) != json.loads(previous.read_text())["checkpoint_sha256"]:
            raise ValueError(f"R02 checkpoint digest changed: {checkpoint}")
        base.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
        for design, bn_name in LOCAL_BN.items():
            for eps in (None, config["activation_epsilon"]):
                common_hash = None
                for mode in ("live", "local", "downstream", "both"):
                    model = deepcopy(base)
                    targets = [(name, bn) for name, bn in model.named_modules() if isinstance(bn, nn.BatchNorm2d)]
                    bn_index = [name for name, _ in targets].index(bn_name)
                    trace = []
                    for index, (name, bn) in enumerate(targets):
                        detach = (index == bn_index and mode in {"local", "both"}) or (
                            index > bn_index and mode in {"downstream", "both"}
                        )
                        normalized = SnapshotNorm(bn, "detached" if detach else "live")
                        if index == bn_index and eps is not None:
                            normalized.eps = eps

                        def trace_output(_module, _inputs, value, name=name):
                            trace.append((name, tensor_digest(value)))

                        normalized.register_forward_hook(trace_output)
                        model.set_submodule(name, normalized)
                    model.eval().to(device)
                    conv = model.get_submodule(design)
                    with GradientObserver(conv) as observer:
                        logits = model(x)
                        loss = F.cross_entropy(logits, y)
                        digest = hashlib.sha256(repr((trace, tensor_digest(logits), tensor_digest(loss))).encode()).hexdigest()
                        if common_hash is None:
                            common_hash = digest
                        if digest != common_hash:
                            raise RuntimeError(f"Local/downstream forward mismatch: {design}, {seed}, {eps}")
                        loss.backward()
                        part = observer.pop()[""]
                    full = gradient_metrics(part.interior, part.boundary, conv.weight.grad,
                                            part.interior_positions, part.boundary_positions)
                    if full["reconstruction_abs"][0] > config["reconstruction_atol"] + config["reconstruction_rtol"] * full["autograd_norm"][0]:
                        raise RuntimeError("EXP01 observer reconstruction failed.")
                    ri, ti = project(part.interior, conv.weight)
                    rb, tb = project(part.boundary, conv.weight)
                    gm = gradient_metrics(ti, tb, ti + tb, part.interior_positions, part.boundary_positions)
                    rows.append({
                        "seed": seed, "layer": design, "normalization": bn_name, "path": mode,
                        "epsilon": model.get_submodule(bn_name).eps, "loss": loss.item(), "forward_sha256": digest,
                        "tangent_cosine": gm["cosine"][0].item(), "tangent_angle": gm["angle_deg"][0].item(),
                        "tangent_cancellation": gm["cancellation"][0].item(), "full_cosine": full["cosine"][0].item(),
                        "radial_remaining_ratio": ((ri+rb).norm() / (ri.norm()+rb.norm()).clamp_min(1e-12)).item(),
                        "reconstruction_abs": full["reconstruction_abs"][0].item(),
                        "reconstruction_rel": full["reconstruction_rel"][0].item(),
                        "native_reference_norm": full["autograd_norm"][0].item(),
                    })
        print(f"Local/downstream seed {seed}: 24 same-forward probes", flush=True)
        if device.type == "mps":
            torch.mps.empty_cache()
    pd.DataFrame(rows).to_csv(output / "raw/normalization_paths.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    experiment(json.loads(args.config.read_text()), args.output)
