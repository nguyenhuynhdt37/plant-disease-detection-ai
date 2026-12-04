import pytest
import torch
from torch import nn
import torch.nn.functional as F

from src.research.bgc.mechanism.controls import SnapshotNorm
from src.research.bgc.mechanism.projection import project


@pytest.mark.parametrize("affine", ["inherited", "identity"])
def test_identical_forward_and_independent_bn_jacobian(affine):
    torch.manual_seed(308)
    source = nn.BatchNorm2d(3).double()
    with torch.no_grad():
        source.weight.copy_(torch.tensor([0.8, -1.2, 0.0]))
        source.bias.copy_(torch.tensor([0.4, 0.2, -0.7]))
    x = torch.randn(2, 3, 4, 5, dtype=torch.float64, requires_grad=True)
    upstream = torch.randn_like(x)
    broadcast = (1, -1, 1, 1)
    dims = (0, 2, 3)
    gamma = source.weight.reshape(broadcast) if affine == "inherited" else 1
    mean = x.mean(dims, keepdim=True)
    variance = (x - mean).square().mean(dims, keepdim=True)
    std = (variance + source.eps).sqrt()
    normalized = (x - mean) / std
    adjoint = upstream * gamma
    expected = {
        "live": (adjoint - adjoint.mean(dims, keepdim=True)
                 - normalized * (normalized * adjoint).mean(dims, keepdim=True)) / std,
        "detached": adjoint / std,
        "mean_only": (adjoint - adjoint.mean(dims, keepdim=True)) / std,
        "variance_only": (adjoint - normalized * (normalized * adjoint).mean(dims, keepdim=True)) / std,
    }
    first = None
    for mode, gradient in expected.items():
        control = SnapshotNorm(source, mode, affine)
        value = control(x)
        if first is None:
            first = value
        assert torch.equal(value, first)
        actual, = torch.autograd.grad(value, x, upstream)
        torch.testing.assert_close(actual, gradient, atol=1e-12, rtol=1e-12)
    scale = source.weight if affine == "inherited" else None
    bias = source.bias if affine == "inherited" else None
    native = F.batch_norm(x, None, None, scale, bias, training=True, eps=source.eps)
    torch.testing.assert_close(native, first, atol=1e-12, rtol=1e-12)


def test_running_control_matches_native_inference():
    torch.manual_seed(405)
    bn = nn.BatchNorm2d(3).double()
    bn.train()
    bn(torch.randn(2, 3, 4, 4, dtype=torch.double) * 3 + 7)
    bn.eval()
    x = torch.randn(2, 3, 3, 4, dtype=torch.double, requires_grad=True)
    reference = bn(x)
    actual = SnapshotNorm(bn, "running", "inherited")(x)
    torch.testing.assert_close(reference, actual, rtol=1e-12, atol=1e-12)
    reference_gradient, = torch.autograd.grad(reference.square().sum(), x)
    actual_gradient, = torch.autograd.grad(actual.square().sum(), x)
    torch.testing.assert_close(reference_gradient, actual_gradient, rtol=1e-12, atol=1e-12)


def test_radial_and_tangent_per_kernel_and_zero_kernel():
    weight = torch.tensor([[2., 0.], [0., 3.], [0., 0.]])
    grad = torch.tensor([[1., 3.], [4., -2.], [5., 6.]])
    radial, tangent = project(grad, weight)
    torch.testing.assert_close(radial, torch.tensor([[1., 0.], [0., -2.], [0., 0.]], dtype=torch.double))
    torch.testing.assert_close(tangent, torch.tensor([[0., 3.], [4., 0.], [5., 6.]], dtype=torch.double))
    torch.testing.assert_close(radial + tangent, grad.double())
    assert (tangent * weight).sum(dim=1).eq(0).all()
    global_radial, global_tangent = project(grad, weight, whole_layer=True)
    assert (global_radial * global_tangent).sum().abs() < 1e-12
    assert not torch.equal(radial, global_radial)


def test_scale_constraint_with_conv_bias_holds_for_live_batch_stats():
    torch.manual_seed(33)
    conv = nn.Conv2d(2, 3, 3, padding=1, bias=True).double()
    bn = nn.BatchNorm2d(3, eps=0).double()
    x = torch.randn(2, 2, 6, 5, dtype=torch.double)
    upstream = torch.randn(2, 3, 6, 5, dtype=torch.double)
    full = SnapshotNorm(bn, "live", "inherited")(conv(x))
    detached = SnapshotNorm(bn, "detached", "inherited")(conv(x))
    assert torch.equal(full, detached)
    g_live, = torch.autograd.grad(full, conv.weight, upstream)
    g_detach, = torch.autograd.grad(detached, conv.weight, upstream)
    assert (g_live * conv.weight).flatten(1).sum(1).abs().max() < 1e-10
    assert (g_detach * conv.weight).flatten(1).sum(1).abs().max() > 1e-3
