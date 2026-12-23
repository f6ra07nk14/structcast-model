"""Tests for lazy normalization layers."""

from typing import Any

import pytest
from torch.nn.modules.lazy import LazyModuleMixin

from structcast_model.torch.layers import lazy_norm
from structcast_model.torch.layers.lazy_norm import LazyLayerNorm, LazyRMSNorm
import torch
from torch import nn

CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA autocast needs a GPU")
LAZY = [LazyRMSNorm, LazyLayerNorm]
STOCK = {LazyRMSNorm: nn.RMSNorm, LazyLayerNorm: nn.LayerNorm}
FUNCTIONAL = {LazyRMSNorm: "rms_norm", LazyLayerNorm: "layer_norm"}
AUTOCAST_CASES = [
    pytest.param("cpu", torch.bfloat16, id="cpu-bf16"),
    pytest.param("cuda", torch.bfloat16, id="cuda-bf16", marks=CUDA),
    pytest.param("cuda", torch.float16, id="cuda-fp16", marks=CUDA),
]


def _model(norm: nn.Module, device: str) -> nn.Sequential:
    torch.manual_seed(0)
    return nn.Sequential(nn.Linear(16, 32), norm, nn.Linear(32, 8)).to(device)


def _run(model: nn.Sequential, norm: nn.Module, device: str, dtype: torch.dtype) -> torch.dtype:
    """Run one autocast forward and backward; return the dtype the norm layer output."""
    captured: dict[str, torch.Tensor] = {}
    handle = norm.register_forward_hook(lambda _m, _i, out: captured.update(out=out))
    with torch.autocast(device, dtype=dtype):
        loss = model(torch.randn(4, 6, 16, device=device)).float().pow(2).mean()
    loss.backward()
    handle.remove()
    return captured["out"].dtype


def test_lazy_rms_norm_initializes_parameters_with_affine() -> None:
    """Materialize weight and normalized shape from input tensor."""
    layer = LazyRMSNorm(channels=2, elementwise_affine=True)
    layer.initialize_parameters(torch.randn(2, 3, 4, 5))
    assert layer.normalized_shape == (4, 5)
    assert layer.weight.shape == (4, 5)


def test_lazy_rms_norm_without_affine_keeps_no_weight() -> None:
    """Skip parameter materialization when affine is disabled, but still take the shape from the input."""
    layer = LazyRMSNorm(channels=1, elementwise_affine=False)
    layer.initialize_parameters(torch.randn(2, 3, 4))
    assert layer.normalized_shape == (4,)
    assert layer.weight is None


def test_lazy_layer_norm_initializes_weight_and_bias() -> None:
    """Materialize layer norm parameters with affine and bias."""
    layer = LazyLayerNorm(channels=1, elementwise_affine=True, bias=True)
    layer.initialize_parameters(torch.randn(2, 3, 4))
    assert layer.normalized_shape == (4,)
    assert layer.weight.shape == (4,)
    assert layer.bias is not None
    assert layer.bias.shape == (4,)


def test_lazy_layer_norm_without_bias() -> None:
    """Keep bias disabled while still materializing weight."""
    layer = LazyLayerNorm(channels=2, elementwise_affine=True, bias=False)
    layer.initialize_parameters(torch.randn(2, 3, 4, 5))
    assert layer.normalized_shape == (4, 5)
    assert layer.weight.shape == (4, 5)
    assert layer.bias is None


@pytest.mark.parametrize("cls", LAZY)
@pytest.mark.parametrize("autocast", [False, True], ids=["plain", "cpu-autocast"])
def test_lazy_norm_without_affine_runs_and_normalizes_the_trailing_channels(
    cls: type[nn.Module], autocast: bool
) -> None:
    """Take normalized_shape from the input when no parameter exists to take it from.

    Without a weight nothing is left uninitialized, so a guard on ``has_uninitialized_params`` skipped the whole
    hook, left ``normalized_shape`` at ``(0,)`` and made the first forward raise.
    """
    layer = cls(channels=2, elementwise_affine=False)
    x = torch.randn(2, 3, 4, 5, dtype=torch.bfloat16 if autocast else torch.float32)
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=autocast):
        out = layer(x)
    assert layer.normalized_shape == (4, 5)
    assert not isinstance(layer, LazyModuleMixin)
    assert out.dtype == x.dtype
    assert layer.weight is None
    stock = STOCK[cls](layer.normalized_shape, elementwise_affine=False)
    assert torch.equal(out, stock(x))


@pytest.mark.parametrize("cls", LAZY)
def test_lazy_norm_becomes_an_ordinary_stock_subclass_after_the_first_call(cls: type[nn.Module]) -> None:
    """Materialize the parameters from the input and drop the lazy machinery."""
    layer = cls(channels=2, eps=1e-6)
    out = layer(torch.randn(2, 3, 4, 5))
    assert isinstance(layer, STOCK[cls])
    assert not isinstance(layer, LazyModuleMixin)
    assert layer.normalized_shape == (4, 5)
    assert layer.weight.shape == (4, 5)
    assert layer.eps == 1e-6
    assert out.shape == (2, 3, 4, 5)


@pytest.mark.parametrize(
    ("cls", "kwargs", "expected"),
    [
        pytest.param(LazyRMSNorm, {}, (torch.bfloat16, 1e-3), id="rms"),
        pytest.param(LazyRMSNorm, {"elementwise_affine": False}, (None, 1e-3), id="rms-no-affine"),
        pytest.param(LazyLayerNorm, {}, (torch.bfloat16, torch.bfloat16, 1e-3), id="layer"),
        pytest.param(LazyLayerNorm, {"bias": False}, (torch.bfloat16, None, 1e-3), id="layer-no-bias"),
        pytest.param(LazyLayerNorm, {"elementwise_affine": False}, (None, None, 1e-3), id="layer-no-affine"),
    ],
)
@pytest.mark.parametrize("lazy", [False, True], ids=["materialized", "first-call"])
def test_norm_runs_kernel_in_input_dtype_outside_autocast(
    monkeypatch: pytest.MonkeyPatch, cls: Any, kwargs: dict[str, Any], expected: tuple[Any, ...], lazy: bool
) -> None:
    """Disable autocast, cast weight and bias to the input dtype and pass eps, on the first lazy call too.

    Spying on the functional call keeps this device-independent: CPU autocast does not force ``rms_norm`` to fp32,
    so only the arguments the kernel receives show whether the dtype handling is in effect.
    """
    seen: list[tuple[Any, ...]] = []
    name = FUNCTIONAL[cls]
    real = getattr(lazy_norm, name)

    def spy(input: torch.Tensor, shape: Any, *rest: Any) -> torch.Tensor:
        args = (a.dtype if isinstance(a, torch.Tensor) else a for a in rest)
        seen.append((torch.is_autocast_enabled("cpu"), input.dtype, *args))
        return real(input, shape, *rest)

    monkeypatch.setattr(lazy_norm, name, spy)
    layer = cls(eps=1e-3, **kwargs) if lazy else cls.cls_to_become(4, eps=1e-3, **kwargs)
    for _ in range(2):
        with torch.autocast("cpu", dtype=torch.bfloat16):
            out = layer(torch.randn(2, 4, dtype=torch.bfloat16))
        assert out.dtype == torch.bfloat16
    assert seen == [(False, torch.bfloat16, *expected)] * 2
    if layer.weight is not None:
        assert layer.weight.dtype == torch.float32
    if getattr(layer, "bias", None) is not None:
        assert layer.bias.dtype == torch.float32


@pytest.mark.parametrize(
    ("cls", "kwargs"),
    [
        pytest.param(LazyRMSNorm, {}, id="rms"),
        pytest.param(LazyRMSNorm, {"elementwise_affine": False}, id="rms-no-affine"),
        pytest.param(LazyLayerNorm, {}, id="layer"),
        pytest.param(LazyLayerNorm, {"bias": False}, id="layer-no-bias"),
        pytest.param(LazyLayerNorm, {"elementwise_affine": False}, id="layer-no-affine"),
    ],
)
def test_lazy_norm_takes_its_shapes_on_the_meta_device(cls: Any, kwargs: dict[str, Any]) -> None:
    """Run the shape pass of the sharded strategies, which build the model on meta, where autocast does not exist.

    The second call runs the materialized class, whose forward has to work there as well.
    """
    layer = cls(channels=2, device="meta", **kwargs)
    x = torch.empty(2, 3, 4, 5, device="meta", dtype=torch.bfloat16)
    for _ in range(2):
        out = layer(x)
        assert (out.shape, out.dtype, out.device.type) == (x.shape, torch.bfloat16, "meta")
    assert not isinstance(layer, LazyModuleMixin)
    assert layer.normalized_shape == (4, 5)
    assert all(param.is_meta and param.shape == (4, 5) for param in layer.parameters())


@pytest.mark.parametrize("cls", LAZY)
@pytest.mark.parametrize("affine", [True, False], ids=["affine", "no-affine"])
@pytest.mark.parametrize(("device", "dtype"), AUTOCAST_CASES)
def test_lazy_norm_keeps_input_dtype_on_first_and_second_forward(
    cls: Any, affine: bool, device: str, dtype: torch.dtype
) -> None:
    """Return the autocast input dtype on lazy materialization and after the class swap, with fp32 parameters."""
    norm = cls(elementwise_affine=affine)
    model = _model(norm, device)
    for _ in range(2):
        assert _run(model, norm, device, dtype) == dtype
        for param in (norm.weight, getattr(norm, "bias", None)):
            if param is not None:
                assert param.dtype == torch.float32
                assert param.grad is not None
                assert param.grad.dtype == torch.float32
                assert param.grad.isfinite().all()
    assert not isinstance(norm, LazyModuleMixin)


@pytest.mark.parametrize("cls", LAZY)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
def test_materialized_norm_matches_stock_without_autocast(cls: Any, dtype: torch.dtype) -> None:
    """Change nothing when weight, bias and input share a dtype and no autocast is active."""
    torch.manual_seed(0)
    stock, fixed = STOCK[cls](8, dtype=dtype), cls.cls_to_become(8, dtype=dtype)
    for param in stock.parameters():
        param.data.uniform_(0.5, 1.5)
    fixed.load_state_dict(stock.state_dict())
    x = torch.randn(3, 8, dtype=dtype)
    assert torch.equal(fixed(x), stock(x))


@pytest.mark.parametrize("cls", LAZY)
def test_lazy_norm_state_dict_keys_and_round_trip_match_stock(cls: Any) -> None:
    """Keep checkpoint keys unchanged so checkpoints load strictly between the stock and lazy layers."""
    lazy_norm_, fresh_norm = cls(), cls()
    stock_norm = STOCK[cls](32)
    lazy_model, fresh = _model(lazy_norm_, "cpu"), _model(fresh_norm, "cpu")
    stock = _model(stock_norm, "cpu")
    lazy_model(torch.randn(2, 16))
    keys = list(stock.state_dict())
    assert list(lazy_model.state_dict()) == keys
    for param in stock_norm.parameters():
        param.data.uniform_(0.5, 1.5)
    lazy_model.load_state_dict(stock.state_dict())
    stock.load_state_dict(lazy_model.state_dict())
    fresh.load_state_dict(stock.state_dict())
    for fixed_param, stock_param in zip(fresh_norm.parameters(), stock_norm.parameters(), strict=True):
        assert torch.equal(fixed_param, stock_param)
