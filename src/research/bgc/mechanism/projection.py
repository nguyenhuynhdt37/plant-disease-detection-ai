"""Offline decomposition of a gradient into weight-parallel and tangent parts."""

import torch


def project(gradient: torch.Tensor, weight: torch.Tensor, *, whole_layer: bool = False):
    gradient, weight = (value.detach().cpu().double() for value in (gradient, weight))
    rows = 1 if whole_layer else weight.shape[0]
    g, w = (value.reshape(rows, -1) for value in (gradient, weight))
    squared = w.square().sum(dim=1, keepdim=True)
    denom = torch.where(squared > 0, squared, 1)
    radial = ((g * w).sum(dim=1, keepdim=True) / denom * w).reshape_as(gradient)
    return radial, gradient - radial
