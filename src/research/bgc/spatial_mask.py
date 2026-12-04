"""Classify output positions using the sampled convolution coordinates."""

from dataclasses import dataclass

import torch
from torch import nn


@dataclass(frozen=True)
class SpatialMask:
    interior: torch.Tensor
    padding: tuple[int, int, int, int]  # left, right, top, bottom
    interior_count: int
    boundary_count: int
    padding_elements: int
    sampled_elements: int


def spatial_mask(
    layer: nn.Conv2d, input_hw: tuple[int, int], output_hw: tuple[int, int], device: torch.device
) -> SpatialMask:
    if layer.padding_mode not in {"zeros", "reflect", "replicate", "circular"}:
        raise ValueError(f"Unsupported Conv2d padding mode: {layer.padding_mode!r}")

    if layer.padding == "same":
        h, w = [d * (k - 1) for d, k in zip(layer.dilation, layer.kernel_size)]
        left, right, top, bottom = w // 2, w - w // 2, h // 2, h - h // 2
    elif layer.padding == "valid":
        left = right = top = bottom = 0
    else:
        top, left = layer.padding
        bottom, right = top, left

    counts = []
    for n_in, n_out, size, stride, dilation, before in zip(
        input_hw, output_hw, layer.kernel_size, layer.stride, layer.dilation, (top, left)
    ):
        starts = torch.arange(n_out, device=device) * stride - before
        taps = starts[:, None] + torch.arange(size, device=device) * dilation
        counts.append(((0 <= taps) & (taps < n_in)).sum(dim=1))
    valid_taps = counts[0][:, None] * counts[1][None, :]
    taps_per_position = layer.kernel_size[0] * layer.kernel_size[1]
    interior = valid_taps.eq(taps_per_position)
    n_interior = int(interior.sum())
    sampled = interior.numel() * taps_per_position
    return SpatialMask(
        interior, (left, right, top, bottom), n_interior, interior.numel() - n_interior,
        sampled - int(valid_taps.sum()), sampled,
    )
