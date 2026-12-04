from copy import deepcopy

import pytest
import torch
from torch import nn
import torch.nn.functional as F

from src.research.bgc.gradient_metrics import gradient_metrics
from src.research.bgc.gradient_observer import GradientObserver
from src.research.bgc.spatial_mask import spatial_mask


def test_three_by_three_hand_calculation():
    layer = nn.Conv2d(1, 1, 3, padding=1, bias=False).double()
    x = torch.arange(1, 10, dtype=torch.double).reshape(1, 1, 3, 3)
    with GradientObserver(layer) as observer:
        layer(x).sum().backward()
        part = observer.pop()[""]
    expected_total = torch.tensor([[12, 21, 16], [27, 45, 33], [24, 39, 28]], dtype=torch.double)
    torch.testing.assert_close(part.interior[0, 0], x[0, 0])
    torch.testing.assert_close(part.boundary[0, 0], expected_total - x[0, 0])
    assert part.spatial.interior_count == 1
    assert part.spatial.boundary_count == 8
    assert part.spatial.padding_elements == 32


@pytest.mark.parametrize("channels,out,groups,kernel,stride,padding,dilation,mode,hw", [
    (2, 4, 1, (2, 4), 1, "same", (1, 3), "zeros", (8, 9)),
    (4, 6, 2, (3, 2), (2, 3), (3, 2), (2, 1), "zeros", (8, 9)),
    (3, 6, 3, 3, 2, 1, 1, "zeros", (5, 7)),
    (3, 3, 3, 3, 1, "same", 1, "reflect", (4, 5)),
    (4, 8, 2, 3, 1, 1, 1, "replicate", (5, 6)),
    (2, 2, 1, (2, 3), 1, "same", 1, "circular", (2, 3)),
    (3, 2, 1, 1, 1, 0, 1, "zeros", (1, 2)),
    (3, 2, 1, 3, 1, 1, 1, "zeros", (1, 1)),
    (2, 4, 1, 2, 1, "valid", 1, "zeros", (3, 4)),
    (3, 2, 1, 1, 2, 1, 1, "zeros", (3, 4)),
])
@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_masked_autograd(channels, out, groups, kernel, stride, padding, dilation, mode, hw, dtype):
    torch.manual_seed(781)
    layer = nn.Conv2d(channels, out, kernel, stride, padding, dilation, groups, padding_mode=mode).to(dtype)
    x = torch.randn(2, channels, *hw, dtype=dtype)
    output = layer(x)
    derivative = torch.randn_like(output)
    # Independently enumerate coordinates using PyTorch's resolved pad widths.
    left, _, top, _ = layer._reversed_padding_repeated_twice
    valid = torch.empty(output.shape[-2:], dtype=torch.bool)
    outside = 0
    for row in range(valid.shape[0]):
        for col in range(valid.shape[1]):
            misses = sum(
                not (0 <= row * layer.stride[0] - top + u * layer.dilation[0] < hw[0]
                     and 0 <= col * layer.stride[1] - left + v * layer.dilation[1] < hw[1])
                for u in range(layer.kernel_size[0]) for v in range(layer.kernel_size[1])
            )
            valid[row, col] = misses == 0
            outside += misses
    expected_i, = torch.autograd.grad(output, layer.weight, derivative * valid, retain_graph=True)
    expected_b, = torch.autograd.grad(output, layer.weight, derivative * ~valid)
    with GradientObserver(layer) as observer:
        layer(x).backward(derivative)
        part = observer.pop()[""]
    atol, rtol = (1e-10, 1e-10) if dtype == torch.float64 else (5e-7, 5e-4)
    torch.testing.assert_close(part.spatial.interior, valid)
    assert part.spatial.padding_elements == outside
    for actual, expected in [(part.interior, expected_i), (part.boundary, expected_b),
                             (part.interior + part.boundary, layer.weight.grad)]:
        error = (actual - expected).double().norm().item()
        assert error <= atol + rtol * expected.double().norm().item()


def test_unsupported_mode_is_explicit():
    layer = nn.Conv2d(1, 1, 3, padding=1)
    layer.padding_mode = 'unsupported'
    with pytest.raises(ValueError, match='unsupported'):
        spatial_mask(layer, (3, 3), (3, 3), torch.device('cpu'))


def test_accumulation_shared_convolution_and_unbatched_input():
    torch.manual_seed(123)
    layer = nn.Conv2d(2, 2, 3, padding=1).double()
    x = torch.randn(2, 5, 5, dtype=torch.double)
    with GradientObserver(layer) as observer:
        (layer(x).square().sum() + layer(-x).sum()).backward()
        layer(x * 3).sum().backward()
        part = observer.pop()[""]
        assert not observer.pop()
    assert part.calls == 3
    assert part.interior_positions == 27
    assert part.boundary_positions == 48
    torch.testing.assert_close(part.interior + part.boundary, layer.weight.grad, rtol=1e-10, atol=1e-10)


def test_frozen_gradient_is_absent_and_unfreeze_is_observed():
    layer = nn.Conv2d(1, 2, 3, padding=1)
    x = torch.ones(1, 1, 5, 5, requires_grad=True)
    layer.weight.requires_grad_(False)
    with GradientObserver(layer) as observer:
        layer(x).sum().backward()
        assert not observer.pop()
        assert layer.weight.grad is None
        layer.weight.requires_grad_(True)
        layer(x).sum().backward()
        assert observer.pop()[""].calls == 1


def test_zero_and_tiny_gradient_do_not_have_cosine():
    zeros = torch.zeros(4, 2, 3, 3)
    values = gradient_metrics(zeros, zeros, zeros, 1, 1)
    assert values['reconstruction_abs'].eq(0).all()
    assert values['cosine'].isnan().all()
    assert values['conflict'].isnan().all()
    assert values['angle_deg'].isnan().all()
    values = gradient_metrics(zeros + 1e-20, zeros + 1e-21, zeros, 1, 1)
    assert values['cosine'].isnan().all()


def test_zero_output_derivative_decomposes_into_exact_zero():
    layer = nn.Conv2d(4, 4, 3, padding=1, groups=4)
    inputs = torch.randn(2, 4, 7, 7)
    with GradientObserver(layer) as observer:
        output = layer(inputs)
        output.backward(torch.zeros_like(output))
        result = observer.pop()[""]
    assert torch.count_nonzero(result.interior).item() == 0
    assert torch.count_nonzero(result.boundary).item() == 0
    assert torch.count_nonzero(layer.weight.grad).item() == 0


def test_complete_cancellation_has_no_total_update_direction():
    interior = torch.tensor([[[[2., -3.]]]], dtype=torch.float64)
    boundary = -interior
    values = gradient_metrics(interior, boundary, torch.zeros_like(interior), 1, 1)
    assert values["cosine"][0].item() == pytest.approx(-1)
    assert values["cancellation"][0].item() == 1
    assert values["total_norm"][0].item() == 0
    assert values["angle_deg"][0].isnan()


def test_gradient_metric_known_vectors():
    interior = torch.tensor([[[[2., 0.]]], [[[2., 0.]]]])
    boundary = torch.tensor([[[[-1., 1.]]], [[[0., 0.]]]])
    result = gradient_metrics(interior, boundary, interior + boundary, 2, 1)
    assert result['cosine'][1].item() == pytest.approx(-2 ** -0.5)
    assert result['angle_deg'][1].item() == pytest.approx(45)
    assert result['conflict'][1].item() == 1
    assert result['interior_norm_per_position'][1].item() == 1
    assert result['cancellation'][1].item() == pytest.approx(1 - 2 ** 0.5 / (2 + 2 ** 0.5))
    assert result['reconstruction_abs'].eq(0).all()
    assert result['cosine'][2].isnan()


def test_training_observer_preserves_outputs_gradients_and_adam_updates():
    torch.manual_seed(42)
    plain = nn.Sequential(nn.Conv2d(2, 4, 3, padding=1), nn.BatchNorm2d(4), nn.ReLU(inplace=True),
                          nn.Conv2d(4, 4, 3, padding=1, groups=4), nn.Flatten(),
                          nn.Dropout(0.3), nn.Linear(4 * 8 * 8, 3))
    observed = deepcopy(plain)
    optimizers = [torch.optim.Adam(model.parameters()) for model in (plain, observed)]
    x = torch.randn(3, 2, 8, 8)
    labels = torch.tensor([0, 2, 1])
    with GradientObserver(observed) as observer:
        for step in range(4):
            outputs, losses = [], []
            for model, optimizer in zip((plain, observed), optimizers):
                torch.manual_seed(step)
                optimizer.zero_grad(set_to_none=True)
                outputs.append(model(x))
                losses.append(F.cross_entropy(outputs[-1], labels))
                losses[-1].backward()
            assert torch.equal(*outputs)
            assert torch.equal(*losses)
            for a, b in zip(plain.parameters(), observed.parameters()):
                assert torch.equal(a.grad, b.grad)
            for name, parts in observer.pop().items():
                actual = observed.get_submodule(name).weight.grad
                assert (parts.interior + parts.boundary - actual).norm() <= 5e-7 + 5e-4 * actual.norm()
            for optimizer in optimizers:
                optimizer.step()
            for a, b in zip(plain.state_dict().values(), observed.state_dict().values()):
                assert torch.equal(a, b)
            states_a, states_b = [x.state_dict()['state'] for x in optimizers]
            for a, b in zip(states_a.values(), states_b.values()):
                for key in a:
                    assert torch.equal(a[key], b[key])
    assert not any(m._forward_hooks for m in observed.modules())
