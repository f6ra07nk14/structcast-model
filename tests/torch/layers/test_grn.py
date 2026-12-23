"""Tests for the Global Response Normalization layer."""

from typing import Any

import pytest
from timm.layers.grn import GlobalResponseNorm as TimmGRN

from structcast_model.torch.layers import grn
from structcast_model.torch.layers.grn import GlobalResponseNorm
import torch


def test_grn_is_built_with_zero_parameters(monkeypatch: pytest.MonkeyPatch) -> None:
    """Initialize the parameters in the constructor: nothing else does so outside the sharded strategies.

    The allocation is filled with NaN, because uninitialized memory often happens to be zero.
    """
    monkeypatch.setattr(grn, "empty", lambda *size, **kwargs: torch.full(size, torch.nan, **kwargs))
    layer = GlobalResponseNorm(4)
    assert torch.equal(layer.weight, torch.zeros(4))
    assert torch.equal(layer.bias, torch.zeros(4))


def test_grn_reset_parameters_restores_the_identity() -> None:
    """Zero both parameters, whatever they held: under a sharded strategy they come up as undefined memory."""
    layer = GlobalResponseNorm(4)
    for param in layer.parameters():
        param.data.fill_(3.0)
    layer.reset_parameters()
    assert not layer.weight.any()
    assert not layer.bias.any()
    x = torch.randn(2, 3, 3, 4)
    assert torch.equal(layer(x), x)


def test_grn_creates_its_parameters_with_the_requested_device_and_dtype() -> None:
    """Pass both factory arguments on, for the weight and for the bias."""
    layer = GlobalResponseNorm(4, device="meta", dtype=torch.float64)
    assert [(p.shape, p.device.type, p.dtype) for p in layer.parameters()] == [((4,), "meta", torch.float64)] * 2


@pytest.mark.parametrize(
    "kwargs", [{}, {"channels_last": False}, {"eps": 0.5}], ids=["channels-last", "channels-first", "eps"]
)
def test_grn_matches_timm(kwargs: dict[str, Any]) -> None:
    """Replace timm's layer without changing a trained model: same checkpoint, output and gradients.

    One channel is all zero, where the square root of a sum of squares has an infinite derivative and a naive norm
    back-propagates NaN.
    """
    torch.manual_seed(0)
    reference = TimmGRN(4, **kwargs)
    for param in reference.parameters():
        param.data.uniform_(0.5, 1.5)
    layer = GlobalResponseNorm(4, **kwargs)
    layer.load_state_dict(reference.state_dict())
    assert layer.eps == reference.eps
    x = torch.randn(2, 4, 4, 4)
    x.select(-1 if layer.channels_last else 1, 0).zero_()

    results = []
    for module in (layer, reference):
        inputs = x.clone().requires_grad_()
        output = module(inputs)
        output.square().sum().backward()
        results.append([output, inputs.grad, module.weight.grad, module.bias.grad])

    torch.testing.assert_close(results[0], results[1])
