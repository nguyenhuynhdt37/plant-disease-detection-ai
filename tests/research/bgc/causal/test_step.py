import pytest
import torch
from src.research.bgc.causal.step import dry_run, gradient_arms, match_update, random_angle
from src.research.bgc.mechanism.projection import project


@pytest.mark.parametrize("optimizer_type,kwargs", [
    (torch.optim.SGD, {"lr": 0.05}),
    (torch.optim.SGD, {"lr": 0.05, "momentum": 0.9}),
    (torch.optim.Adam, {"lr": 0.01}),
    (torch.optim.AdamW, {"lr": 0.01, "weight_decay": 0.03}),
])
def test_native_optimizer_dry_run_matches_warm_step(optimizer_type, kwargs):
    model = torch.nn.Parameter(torch.arange(6, dtype=torch.double).reshape(2, 3))
    optimizer = optimizer_type([model], **kwargs)
    model.grad = torch.ones_like(model)
    optimizer.step()
    before = model.detach().clone()
    prior = {k: v.clone() for k, v in optimizer.state.get(model, {}).items()}
    gradient = torch.linspace(-1, 2, 6, dtype=torch.double).reshape_as(model)
    delta, trial_state = dry_run(optimizer, model, gradient)
    assert torch.equal(model, before)
    for key, value in prior.items():
        assert torch.equal(value, optimizer.state[model][key])
    model.grad = gradient
    optimizer.step()
    assert torch.equal(delta, model - before)
    for key, value in trial_state.items():
        assert torch.equal(value, optimizer.state[model][key])


def test_tangent_arms_keep_raw_radial_and_keep_symmetry():
    weight = torch.tensor([[2., 0., 0.], [1., 0., 0.]], dtype=torch.double)
    i = torch.tensor([[3., 2., 0.], [1., 1., 0.]], dtype=torch.double)
    b = torch.tensor([[1., -1., 1.], [1., 1., 0.]], dtype=torch.double)
    variants = gradient_arms(i, b, i+b, weight, alpha=.5, cutoff=-1e-6, epsilon=1e-12)
    reverse = gradient_arms(b, i, i+b, weight, alpha=.5, cutoff=-1e-6, epsilon=1e-12)
    for value in variants.values():
        torch.testing.assert_close(project(value, weight)[0], project(i+b, weight)[0])
        torch.testing.assert_close(value[1], (i+b)[1])
    torch.testing.assert_close(variants["symmetric"], reverse["symmetric"])
    torch.testing.assert_close(variants["boundary"], reverse["interior"])


def test_matched_and_random_steps_preserve_radial_norm_and_chord():
    weight = torch.tensor([[1., 0., 0., 0.], [0., 1., 0., 0.]], dtype=torch.double)
    native = torch.tensor([[3., 4., 0., 0.], [0., 2., 0., 0.]], dtype=torch.double)
    candidate = torch.tensor([[0., 2., 3., 0.], [0., 6., 0., 1.]], dtype=torch.double)
    fitted = match_update(native, candidate, weight)
    random = random_angle(native, fitted, weight, seed=5)
    for actual in [fitted, random]:
        torch.testing.assert_close(project(actual, weight)[0], project(native, weight)[0])
        torch.testing.assert_close(actual.norm(), native.norm())
    torch.testing.assert_close((fitted-native).norm(), (random-native).norm())


def test_empty_tangent_uses_native_update():
    weight = torch.ones(2, 1, dtype=torch.double)
    native, candidate = 2*weight, 4*weight
    torch.testing.assert_close(match_update(native, candidate, weight), native)
    torch.testing.assert_close(random_angle(native, native, weight, seed=1), native)
