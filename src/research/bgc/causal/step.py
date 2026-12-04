"""Counterfactual optimizer steps with explicit radial and norm controls."""

from copy import deepcopy

import torch
from torch import nn

from ..mechanism.projection import project


def dry_run(optimizer, parameter, gradient):
    """Use the same PyTorch optimizer on one independent parameter/state."""
    group = next(group for group in optimizer.param_groups if any(p is parameter for p in group["params"]))
    candidate = nn.Parameter(parameter.detach().clone())
    fork = type(optimizer)([dict(group, params=[candidate])])
    if parameter in optimizer.state:
        fork.state[candidate] = deepcopy(optimizer.state[parameter])
    candidate.grad = gradient.detach().to(candidate).clone()
    fork.step()
    return candidate.detach() - parameter.detach(), fork.state.get(candidate, {})


def gradient_arms(interior, boundary, actual, weight, *, alpha, cutoff, epsilon):
    _, i = project(interior, weight)
    _, b = project(boundary, weight)
    shape = i.shape
    i, b = i.flatten(1), b.flatten(1)
    dot = (i * b).sum(1, keepdim=True)
    i_norm, b_norm = i.norm(dim=1, keepdim=True), b.norm(dim=1, keepdim=True)
    eligible = (i_norm > epsilon) & (b_norm > epsilon)
    conflict = eligible & (dot < cutoff * i_norm * b_norm)
    dot = torch.where(conflict, dot, 0.)
    b_on_i = dot / i_norm.square().clamp_min(epsilon ** 2) * i
    i_on_b = dot / b_norm.square().clamp_min(epsilon ** 2) * b
    ref = actual.detach().cpu().double()
    corrections = {
        "boundary": -alpha * b * conflict,
        "interior": -alpha * i * conflict,
        "boundary_project": -b_on_i,
        "interior_project": -i_on_b,
        "symmetric": -alpha * (b_on_i + i_on_b),
    }
    return {name: ref + correction.reshape(shape) for name, correction in corrections.items()}


def match_update(native, candidate, weight):
    radial, original = project(native, weight)
    _, tangent = project(candidate, weight)
    length = tangent.norm()
    if length <= 1e-14 or original.norm() <= 1e-14:
        return native.detach().cpu().double()
    return radial + tangent * (original.norm() / length)


def random_angle(native, fitted, weight, *, seed):
    """Isotropic rotation in the layer tangent space, matching actual step chord."""
    radial, base = project(native, weight)
    _, changed = project(fitted, weight)
    length = base.norm()
    if length <= 1e-14 or (changed - base).norm() <= 1e-14:
        return native.detach().cpu().double()
    u = base / length
    cos = ((u * changed).sum() / length).clamp(-1, 1)
    generator = torch.Generator().manual_seed(seed)
    _, v = project(torch.randn(base.shape, generator=generator, dtype=torch.double), weight)
    v = v - (v * u).sum() * u
    if v.norm() <= 1e-14:
        return fitted
    return radial + length * (cos * u + (1 - cos.square()).sqrt() * v / v.norm())


def random_gradient(native, modified, weight, seed):
    generator = torch.Generator().manual_seed(seed)
    _, noise = project(torch.randn(native.shape, generator=generator, dtype=torch.double), weight)
    native = native.detach().cpu().double()
    scale = (modified - native).norm()
    return native + noise * (scale / noise.norm()) if noise.norm() > 1e-14 else native


def angle(a, b):
    a, b = [g.detach().cpu().double().reshape(-1) for g in (a, b)]
    product = a.norm() * b.norm()
    return torch.rad2deg((a.dot(b) / product).clamp(-1, 1).acos()).item() if product > 1e-24 else float("nan")


def check_applied(native, applied, weight, tolerance):
    native_radial, _ = project(native, weight)
    actual_radial, _ = project(applied, weight)
    base = native.detach().cpu().double()
    actual = applied.detach().cpu().double()
    denom = max(base.norm().item(), 1e-12)
    norm_error = abs(base.norm().item() - actual.norm().item()) / denom
    radial_error = (native_radial - actual_radial).norm().item() / denom
    if max(norm_error, radial_error) > tolerance:
        raise RuntimeError(f"Rendered step did not preserve radial/norm: {norm_error:.3g}, {radial_error:.3g}")
    return norm_error, radial_error
