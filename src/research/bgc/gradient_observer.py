"""Observe trainable Conv2d layers during ordinary forward and backward passes."""

from dataclasses import dataclass

import torch
from torch import nn

from .gradient_decomposition import decompose
from .spatial_mask import SpatialMask, spatial_mask


@dataclass
class LayerGradients:
    interior: torch.Tensor
    boundary: torch.Tensor
    spatial: SpatialMask
    input_hw: tuple[int, int]
    interior_positions: int
    boundary_positions: int
    calls: int = 1


class GradientObserver:
    """Collect contributions across backward calls until pop() or context exit.

    Zero model gradients before the first observed backward in a measurement
    window. Keep the observer enabled for every forward in that window if
    comparing against accumulated parameter.grad.
    """

    def __init__(self, model: nn.Module):
        self.layers = {name: layer for name, layer in model.named_modules() if isinstance(layer, nn.Conv2d)}
        self.enabled = True
        self._observations: dict[str, LayerGradients] = {}
        self._handles = []
        self._active = False

    def __enter__(self):
        if self._active:
            raise RuntimeError("GradientObserver already active")
        self._active = True
        for name, layer in self.layers.items():
            self._handles.append(layer.register_forward_hook(self._forward_hook(name), with_kwargs=True))
        return self

    def __exit__(self, *_):
        self._active = False
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        self._observations.clear()

    def pop(self) -> dict[str, LayerGradients]:
        collected, self._observations = self._observations, {}
        return collected

    def _forward_hook(self, name):
        def forward(layer, args, kwargs, output):
            if not (self.enabled and layer.weight.requires_grad and output.requires_grad):
                return
            inputs = (args[0] if args else kwargs["input"]).detach()
            spatial = spatial_mask(layer, tuple(inputs.shape[-2:]), tuple(output.shape[-2:]), inputs.device)
            batch_size = inputs.shape[0] if inputs.ndim == 4 else 1

            def backward(grad_output):
                if not self._active:
                    return
                interior, boundary = decompose(layer, inputs, grad_output.detach(), spatial)
                previous = self._observations.get(name)
                if previous is None:
                    self._observations[name] = LayerGradients(
                        interior, boundary, spatial, tuple(inputs.shape[-2:]),
                        batch_size * spatial.interior_count, batch_size * spatial.boundary_count,
                    )
                else:
                    previous.interior.add_(interior)
                    previous.boundary.add_(boundary)
                    previous.interior_positions += batch_size * spatial.interior_count
                    previous.boundary_positions += batch_size * spatial.boundary_count
                    previous.calls += 1

            output.register_hook(backward)

        return forward
