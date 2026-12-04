"""Compute two weight gradients without modifying the training graph."""

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.grad import conv2d_weight

from .spatial_mask import SpatialMask


@torch.no_grad()
def decompose(
    layer: nn.Conv2d, inputs: torch.Tensor, grad_output: torch.Tensor, spatial: SpatialMask
) -> tuple[torch.Tensor, torch.Tensor]:
    if layer.weight.dtype not in {torch.float32, torch.float64} or inputs.dtype != grad_output.dtype:
        raise ValueError("R01 expects matching float32/float64 Conv2d tensors, with autocast disabled.")
    if inputs.ndim == 3:
        inputs, grad_output = inputs.unsqueeze(0), grad_output.unsqueeze(0)

    left, right, top, bottom = spatial.padding
    if layer.padding_mode == "zeros" and left == right and top == bottom:
        padding = (top, left)
    else:
        mode = "constant" if layer.padding_mode == "zeros" else layer.padding_mode
        inputs = F.pad(inputs, spatial.padding, mode=mode)
        padding = (0, 0)

    def weight_gradient(output_gradient: torch.Tensor) -> torch.Tensor:
        return conv2d_weight(
            inputs, layer.weight.shape, output_gradient, layer.stride, padding,
            layer.dilation, layer.groups,
        )

    if spatial.boundary_count == 0:
        return weight_gradient(grad_output), torch.zeros_like(layer.weight)
    if spatial.interior_count == 0:
        return torch.zeros_like(layer.weight), weight_gradient(grad_output)
    return (
        weight_gradient(grad_output.masked_fill(~spatial.interior, 0)),
        weight_gradient(grad_output.masked_fill(spatial.interior, 0)),
    )
