"""Same-forward BatchNorm controls and independent normalization arms."""

from math import gcd

import torch
from torch import nn


class SnapshotNorm(nn.Module):
    """Normalize fixed snapshots without updating moments or affine tensors."""

    def __init__(self, source: nn.BatchNorm2d, mode: str, affine: str = "inherited"):
        super().__init__()
        if mode not in {"live", "detached", "mean_only", "variance_only", "running", "none"}:
            raise ValueError(f"Unknown snapshot BN mode: {mode}")
        if affine not in {"inherited", "identity"}:
            raise ValueError(f"Unknown affine control: {affine}")
        self.mode = mode
        self.eps = source.eps
        self.register_buffer("running_mean", source.running_mean.detach().clone())
        self.register_buffer("running_var", source.running_var.detach().clone())
        self.register_buffer("weight", source.weight.detach().clone() if source.affine and affine == "inherited" else None)
        self.register_buffer("bias", source.bias.detach().clone() if source.affine and affine == "inherited" else None)

    def forward(self, x):
        if self.mode == "none":
            y = x
        elif self.mode == "running":
            mean = self.running_mean[None, :, None, None]
            variance = self.running_var[None, :, None, None]
            y = (x - mean) * (variance + self.eps).rsqrt()
        else:
            dims = (0, 2, 3)
            mean = x.mean(dims, keepdim=True)
            variance = (x - mean).square().mean(dims, keepdim=True)
            mean_route = mean if self.mode in {"live", "mean_only"} else mean.detach()
            variance_route = variance if self.mode in {"live", "variance_only"} else variance.detach()
            y = (x - mean_route) * (variance_route + self.eps).rsqrt()
        if self.weight is not None:
            y = y * self.weight[None, :, None, None] + self.bias[None, :, None, None]
        return y


def configure_normalization(model: nn.Module, mode: str, affine: str = "inherited") -> None:
    """Replace native BN in the selected arm while copying its affine values."""
    layers = [(name, layer) for name, layer in model.named_modules() if isinstance(layer, nn.BatchNorm2d)]
    for name, layer in layers:
        if mode == "group":
            replacement = nn.GroupNorm(gcd(8, layer.num_features), layer.num_features, eps=layer.eps, affine=True)
        elif mode == "instance":
            replacement = nn.InstanceNorm2d(layer.num_features, eps=layer.eps, affine=True, track_running_stats=False)
        else:
            replacement = SnapshotNorm(layer, mode, affine)
        if mode in {"group", "instance"}:
            with torch.no_grad():
                replacement.weight.copy_(layer.weight)
                replacement.bias.copy_(layer.bias)
        model.set_submodule(name, replacement)


def configure_padding(model: nn.Module, mode: str) -> None:
    if mode not in {"zeros", "reflect", "replicate"}:
        raise ValueError(f"Unknown padding control: {mode}")
    for layer in model.modules():
        if isinstance(layer, nn.Conv2d) and layer.padding != (0, 0):
            layer.padding_mode = mode
