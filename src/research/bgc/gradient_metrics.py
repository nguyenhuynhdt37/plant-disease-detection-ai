"""Metrics with layer-wide and output-channel rows computed in float64."""

import torch

METRICS = (
    "interior_norm", "boundary_norm", "total_norm", "autograd_norm", "dot", "cosine", "conflict",
    "boundary_gradient_ratio", "boundary_over_total", "interior_norm_per_position",
    "boundary_norm_per_position", "cancellation", "angle_deg", "reconstruction_abs", "reconstruction_rel",
)


def gradient_metrics(
    interior: torch.Tensor, boundary: torch.Tensor, actual: torch.Tensor,
    interior_positions: int, boundary_positions: int, epsilon: float = 1e-12,
) -> dict[str, torch.Tensor]:
    """Index 0 is the whole layer; indices 1 onward are output channels."""
    i, b, ref = (tensor.detach().cpu().double().flatten(start_dim=1) for tensor in (interior, boundary, actual))
    total = i + b

    def inner(a, other):
        products = (a * other).sum(dim=1)
        return torch.cat((products.sum().reshape(1), products))

    def norm(a):
        return inner(a, a).sqrt()

    def ratio(numerator, denominator, valid):
        return torch.where(valid, numerator / denominator, torch.nan)

    ni, nb, nt, nr = norm(i), norm(b), norm(total), norm(ref)
    dot = inner(i, b)
    eligible = (ni > epsilon) & (nb > epsilon)
    cosine = ratio(dot, ni * nb, eligible).clamp(-1, 1)
    angle = ratio(inner(total, i), nt * ni, (nt > epsilon) & (ni > epsilon)).clamp(-1, 1)
    error = norm(total - ref)
    return dict(zip(METRICS, (
        ni, nb, nt, nr, dot, cosine, torch.where(eligible, (dot < 0).double(), torch.nan),
        ratio(nb, ni + nb, (ni + nb) > epsilon), ratio(nb, nt, nt > epsilon),
        ni / interior_positions if interior_positions else torch.full_like(ni, torch.nan),
        nb / boundary_positions if boundary_positions else torch.full_like(nb, torch.nan),
        (1 - ratio(nt, ni + nb, (ni + nb) > epsilon)).clamp(0, 1),
        torch.rad2deg(torch.acos(angle)), error, ratio(error, nr, nr > epsilon),
    )))
