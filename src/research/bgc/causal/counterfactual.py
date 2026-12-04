"""One-step experiments based on native optimizer state and a matched step."""

from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from ..gradient_metrics import gradient_metrics
from ..gradient_observer import GradientObserver
from ..mechanism.projection import project
from .data import batch_frames, tensors
from .roots import DEFAULT_CONFIG, DEFAULT_OUTPUT, LAYER_NAMES, guard, load_root
from .step import angle, check_applied, dry_run, gradient_arms, match_update, random_angle, random_gradient


def training_mode(model):
    model.train()
    for layer in model.modules():
        if isinstance(layer, nn.Dropout):
            layer.eval()


def save_buffers(model):
    return [(buffer, buffer.detach().clone()) for buffer in model.buffers()]


@torch.no_grad()
def restore_buffers(saved):
    for buffer, before in saved:
        buffer.copy_(before)


def observe(model, optimizer, layers, update):
    optimizer.zero_grad(set_to_none=True)
    training_mode(model)
    stored = save_buffers(model)
    observer = GradientObserver(model)
    observer.layers = {name: observer.layers[name] for name in layers}
    with observer:
        value = F.cross_entropy(model(update[0]), update[1])
        value.backward()
        parts = observer.pop()
    restore_buffers(stored)
    if set(parts) != set(layers):
        raise RuntimeError("Target convolution is not observed.")
    return value.item(), parts


def independent_gradients(model, layers, independent):
    training_mode(model)
    stored = save_buffers(model)
    predictions = model(independent[0])
    loss = F.cross_entropy(predictions, independent[1])
    gradients = torch.autograd.grad(loss, [model.get_submodule(name).weight for name in layers])
    restore_buffers(stored)
    return dict(zip(layers, gradients))


@torch.no_grad()
def score(model, frames):
    model.eval()
    logits = model(torch.cat([inputs for inputs, _ in frames]))
    lengths = [len(y) for _, y in frames]
    data = {}
    for label, output, (_, target) in zip(("update_eval", "independent_train", "probe"), logits.split(lengths), frames):
        data[f"{label}_ce"] = F.cross_entropy(output, target).item()
        if label == "probe":
            predictions = output.argmax(1).cpu().numpy()
            actual = target.cpu().numpy()
            count = output.shape[1]
            confusion = np.bincount(count * actual + predictions, minlength=count**2).reshape(count, count)
            support = confusion.sum(0) + confusion.sum(1)
            f1 = np.divide(2 * confusion.diagonal(), support, out=np.zeros(count), where=support > 0)
            data["probe_accuracy"] = (predictions == actual).mean()
            data["probe_macro_f1"] = f1.mean()
    training_mode(model)
    saved = save_buffers(model)
    x, y = frames[0]
    data["update_train_ce"] = F.cross_entropy(model(x), y).item()
    restore_buffers(saved)
    return data


def make_optimizer(family, optimizer, model, config, calibration=None):
    if family == "adam":
        return optimizer
    if family == "adamw":
        alternate = torch.optim.AdamW(model.parameters(), lr=config["adam_lr"], foreach=False)
        alternate.load_state_dict(deepcopy(optimizer.state_dict()))
        for group in alternate.param_groups:
            group["weight_decay"] = config["adamw_decay"]
            group["decoupled_weight_decay"] = True
        return alternate
    momentum = config["momentum"] if family == "momentum" else 0.
    alternate = torch.optim.SGD(model.parameters(), lr=config["sgd_lr"], momentum=momentum, foreach=False)
    if momentum:
        training_mode(model)
        buffers = save_buffers(model)
        for x, y in calibration:
            alternate.zero_grad(set_to_none=True)
            F.cross_entropy(model(x), y).backward()
            for parameter in model.parameters():
                state = alternate.state[parameter]
                current = state.get("momentum_buffer")
                state["momentum_buffer"] = parameter.grad.detach().clone() if current is None else (
                    current * momentum + parameter.grad.detach()
                )
        alternate.zero_grad(set_to_none=True)
        restore_buffers(buffers)
    return alternate


def case_id(context):
    fields = ["experiment", "cohort", "model", "seed", "epoch", "initialization", "resolution", "batch_size", "optimizer"]
    return "_".join(str(context[key]) for key in fields)


def seed_for(*parts):
    return int.from_bytes(hashlib.sha256(repr(parts).encode()).digest()[:4], "big")


def direction_features(config, name, layer, part, actual, independent, native_delta, next_state, optimizer):
    gm = gradient_metrics(part.interior, part.boundary, actual, part.interior_positions, part.boundary_positions)
    error, norm = gm["reconstruction_abs"][0].item(), gm["autograd_norm"][0].item()
    if not np.isfinite(error) or error > config["reconstruction_atol"] + config["reconstruction_rtol"] * norm:
        raise RuntimeError(f"Observer decomposition error above tolerance at {name}")
    ri, ti = project(part.interior, layer.weight)
    rb, tb = project(part.boundary, layer.weight)
    tm = gradient_metrics(ti, tb, ti + tb, part.interior_positions, part.boundary_positions)
    group = optimizer.param_groups[0]
    actual_cpu = actual.detach().cpu().double()
    preconditioned = actual_cpu
    moment = actual_cpu
    if "exp_avg_sq" in next_state:
        first, second = (value.detach().cpu().double() for value in (next_state["exp_avg"], next_state["exp_avg_sq"]))
        step = float(next_state["step"].item())
        beta1, beta2 = group["betas"]
        denom = (second / (1 - beta2 ** step)).sqrt() + group["eps"]
        preconditioned = actual_cpu / denom
        moment = first / (1 - beta1 ** step)
    elif "momentum_buffer" in next_state:
        moment = next_state["momentum_buffer"].detach().cpu().double()
    full_positions = part.spatial.interior_count + part.spatial.boundary_count
    decay = group["lr"] * group["weight_decay"] if group.get("decoupled_weight_decay") else 0.
    h, w = part.spatial.interior.shape
    conflict = tm["cosine"][1:].lt(config["cosine_cutoff"])
    valid = tm["cosine"][1:].isfinite()
    radial_size = (ri.norm() + rb.norm()).item()
    return {
        "layer": name, "tangent_cosine": tm["cosine"][0].item(),
        "tangent_cancellation": tm["cancellation"][0].item(), "tangent_angle": tm["angle_deg"][0].item(),
        "boundary_interior_norm_ratio": (tb.norm() / ti.norm().clamp_min(1e-12)).item(),
        "radial_cancellation": 1 - (ri + rb).norm().item() / radial_size if radial_size > 1e-12 else np.nan,
        "native_raw_angle": angle(-actual_cpu, native_delta),
        "preconditioned_raw_angle": angle(actual_cpu, preconditioned),
        "moment_raw_angle": angle(actual_cpu, moment),
        "raw_gradient_norm": actual_cpu.norm().item(), "preconditioned_norm": preconditioned.norm().item(),
        "moment_norm": moment.norm().item(), "decay_update_norm": decay * layer.weight.detach().cpu().double().norm().item(),
        "batch_gradient_variance": .5 * (actual_cpu - independent.detach().cpu().double()).square().sum().item(),
        "layer_output_h": h, "layer_output_w": w, "feature_map_resolution": h*w,
        "padding_element_ratio": part.spatial.padding_elements / part.spatial.sampled_elements,
        "boundary_position_ratio": part.spatial.boundary_count / full_positions,
        "conflicting_kernels": int((conflict & valid).sum()), "eligible_kernels": int(valid.sum()),
        "native_target_step_norm": native_delta.detach().cpu().double().norm().item(),
        "reconstruction_abs": error, "native_reference_norm": norm,
        "reconstruction_rel": gm["reconstruction_rel"][0].item(),
    }


@torch.no_grad()
def set_condition(parameter, before, step):
    parameter.copy_(before + step.to(parameter))
    return parameter.detach() - before


def measure_case(config, context, model, optimizer, frames, *, all_arms):
    layers = context["targets"]
    key = case_id(context)
    before_stats = score(model, frames)
    t_loss, parts = observe(model, optimizer, layers, frames[0])
    if abs(t_loss - before_stats["update_train_ce"]) > 1e-7:
        raise RuntimeError("Before-update train objective differs from measured loss.")
    independent = independent_gradients(model, layers, frames[1])
    planned, features, branches = {}, [], {}
    conv_names = [name for name, layer in model.named_modules() if isinstance(layer, nn.Conv2d)]
    for name in layers:
        conv = model.get_submodule(name)
        p = conv.weight
        if p.grad is None:
            raise RuntimeError(f"No native gradient at {name}.")
        grad = p.grad.detach()
        base, state = dry_run(optimizer, p, grad)
        planned[name] = (p.detach().clone(), base)
        features.append(context | {"case_id": key, "layer_depth": conv_names.index(name)} | direction_features(
            config, name, conv, parts[name], grad, independent[name], base, state, optimizer,
        ))
        variants = gradient_arms(parts[name].interior, parts[name].boundary, grad, p,
                                 alpha=config["arm_alpha"], cutoff=config["cosine_cutoff"],
                                 epsilon=config["gradient_epsilon"])
        if not all_arms:
            variants = {"symmetric": variants["symmetric"]}
        out = {}
        for arm, value in variants.items():
            alternative, _ = dry_run(optimizer, p, value)
            fitted = match_update(base, alternative, p)
            randomized = random_angle(base, fitted, p, seed=seed_for(key, name, arm))
            raw = (value - grad.cpu().double()).norm().item()
            out[arm] = (fitted, raw)
            out[f"random_{arm}"] = (randomized, np.nan)
        if all_arms:
            random = random_gradient(grad, variants["symmetric"], p, seed_for(key, name, "random_gradient"))
            alternative, _ = dry_run(optimizer, p, random)
            out["random_gradient"] = (match_update(base, alternative, p), (random-grad.cpu().double()).norm().item())
        branches[name] = out

    all_before = [p.detach().clone() for p in model.parameters()]
    optimizer.step()
    total_norm = sum((p.detach()-w).square().sum().item() for p, w in zip(model.parameters(), all_before)) ** .5
    native_stats = score(model, frames)
    rows = []
    for name, (before, base) in planned.items():
        p = model.get_submodule(name).weight
        original = p.detach().clone()
        applied_native = original - before
        if not torch.equal(applied_native, base):
            raise RuntimeError(f"Native full-model update differs from optimizer-state dry run: {key}/{name}")
        metadata = context | {"case_id": key, "layer": name, "native_full_step_norm": total_norm}
        rows.append(metadata | {"arm": "native", "step_angle": 0., "step_chord": 0.,
                                "norm_rel_error": 0., "radial_rel_error": 0., "raw_perturbation_norm": 0.}
                    | {f"before_{k}": v for k, v in before_stats.items()} | native_stats)
        for arm, (step, raw) in branches[name].items():
            actual = set_condition(p, before, step)
            norm, radial = check_applied(base, actual, before, config["actual_step_rtol"])
            scores = score(model, frames)
            rows.append(metadata | {"arm": arm, "step_angle": angle(base, actual),
                                    "step_chord": (actual-base).detach().cpu().double().norm().item(),
                                    "norm_rel_error": norm, "radial_rel_error": radial, "raw_perturbation_norm": raw}
                        | {f"before_{k}": v for k, v in before_stats.items()} | scores)
            with torch.no_grad():
                p.copy_(original)
    return rows, features


def run(output, config, selection, single_seed=None):
    guard(config, output)
    device = torch.device(config["device"])
    manifest = pd.read_csv(output / "configs/cohorts.csv")
    cases = []
    common = dict(model="mobilenetv2", initialization="imagenet", resolution=config["image_size"],
                  batch_size=config["batch_size"], optimizer="adam")
    if selection in {"development", "confirmation"}:
        seeds = config["dev_seeds" if selection == "development" else "confirmation_seeds"]
        cases = [common | dict(experiment="exp02", cohort=selection, seed=seed, epoch=epoch,
                               targets=LAYER_NAMES["mobilenetv2"], stress="reference")
                 for seed in seeds for epoch in config["checkpoint_epochs"]]
    elif selection == "robustness":
        for seed in config["confirmation_seeds"]:
            base = common | dict(experiment="exp05", cohort="confirmation", seed=seed, epoch=6,
                                 targets=[LAYER_NAMES["mobilenetv2"][1]])
            cases.extend(base | {"batch_size": n, "stress": f"batch{n}"} for n in (8, 32, 64))
            cases.extend(base | {"resolution": n, "stress": f"resolution{n}"} for n in (128, 224))
            cases.append(base | dict(epoch=0, initialization="random", stress="random_init"))
            cases.append(base | dict(model="simplecnn", epoch=config["simplecnn_epochs"], initialization="scratch",
                                     targets=["features.8"], stress="simplecnn"))
    elif selection == "optimizers":
        cases = [common | dict(experiment="exp06", cohort="confirmation", seed=seed, epoch=6,
                               targets=[LAYER_NAMES["mobilenetv2"][1]], optimizer=opt, stress=opt)
                 for seed in config["confirmation_seeds"] for opt in ("sgd", "momentum", "adamw")]
    destination = output / f"raw/{selection}"
    destination.mkdir(exist_ok=True)
    for context in cases:
        if single_seed is not None and context["seed"] != single_seed:
            continue
        key = case_id(context)
        measurements = destination / f"{key}_losses.csv.gz"
        if measurements.is_file():
            continue
        seed, size = context["seed"], context["batch_size"]
        sample = manifest[manifest.cohort.eq(context["cohort"])]
        frames = batch_frames(sample, seed_for("batch", seed), size, config["probe_size"])
        batches = tuple(tensors(frame, config, context["resolution"], device) for frame in frames)
        model, optimizer = load_root(config, output, context["model"], context["cohort"], seed, context["epoch"], device,
                                     initialization="random" if context["initialization"] == "random" else None)
        calibration = None
        ids = set(frames[0].group_id) | set(frames[1].group_id)
        if context["optimizer"] == "momentum":
            pool = sample[sample.partition.eq("update") & ~sample.group_id.isin(ids)].drop_duplicates("group_id")
            shuffled = pool.sample(n=2 * size, random_state=seed_for("calibration", seed))
            calibration = [tensors(subset, config, context["resolution"], device)
                           for subset in (shuffled.iloc[:size], shuffled.iloc[size:])]
        optimizer = make_optimizer(context["optimizer"], optimizer, model, config, calibration)
        context = context | {f"{label}_images": json.dumps(frame.relative_path.tolist())
                             for label, frame in zip(["update", "independent", "probe"], frames)}
        rows, features = measure_case(config, context, model, optimizer, batches, all_arms=selection in {"development", "confirmation"})
        pd.DataFrame(features).drop(columns="targets").to_csv(destination / f"{key}_features.csv.gz", index=False)
        pd.DataFrame(rows).drop(columns="targets").to_csv(measurements, index=False)
        print(f"{selection} {key}: {len(rows)} arms", flush=True)
        if device.type == "mps":
            torch.mps.empty_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("selection", choices=["development", "confirmation", "robustness", "optimizers"])
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    run(args.output, json.loads(args.config.read_text()), args.selection, args.seed)
