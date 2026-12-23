"""Tests for fold and unfold extensions."""

from typing import Any

import pytest
from torch.nn import Fold

from structcast_model.torch.layers.fold import (
    FoldExt,
    UnfoldExt,
    compute_spatial_shape,
    compute_transposed_spatial_shape,
)
import torch


def test_compute_spatial_shape_with_int_parameters() -> None:
    """Compute output spatial shape with scalar convolution parameters."""
    assert compute_spatial_shape((8, 8), kernel_size=3, dilation=1, padding=1, stride=2) == (4, 4)


def test_compute_transposed_spatial_shape_with_tuple_parameters() -> None:
    """Compute transposed output spatial shape with tuple parameters."""
    assert compute_transposed_spatial_shape(
        (4, 4),
        kernel_size=(3, 3),
        dilation=(1, 1),
        padding=(1, 1),
        stride=(2, 2),
        output_padding=(1, 1),
    ) == (8, 8)


def test_unfold_ext_initialize_parameters_only_once() -> None:
    """Initialize UnfoldExt input and output shape lazily one time."""
    layer = UnfoldExt(kernel_size=2, stride=2)
    layer.initialize_parameters(torch.randn(1, 3, 8, 8))
    first_state = (layer.input_size, layer.output_size)
    layer.initialize_parameters(torch.randn(1, 3, 10, 10))
    assert layer.input_size == (8, 8)
    assert layer.output_size == (4, 4)
    assert (layer.input_size, layer.output_size) == first_state


def test_fold_ext_initialize_parameters_only_once() -> None:
    """Initialize FoldExt input and output shape lazily one time."""
    layer = FoldExt(kernel_size=2, stride=2, output_padding=0)
    layer.initialize_parameters(torch.randn(1, 3, 4, 4))
    first_state = (layer.input_size, layer.output_size)
    layer.initialize_parameters(torch.randn(1, 3, 6, 6))
    assert layer.input_size == (4, 4)
    assert layer.output_size == (8, 8)
    assert (layer.input_size, layer.output_size) == first_state


@pytest.mark.parametrize(
    ("kwargs", "output_size"),
    [
        pytest.param({"kernel_size": 2, "stride": 2}, (6, 8), id="tiles"),
        pytest.param({"kernel_size": 3, "stride": 2, "padding": 1, "output_padding": 1}, (6, 8), id="output-padding"),
        pytest.param({"kernel_size": (3, 2), "dilation": (1, 2), "padding": (1, 0)}, (3, 6), id="tuples"),
    ],
)
def test_fold_ext_matches_fold_with_the_explicit_output_size(
    kwargs: dict[str, Any], output_size: tuple[int, int]
) -> None:
    """Fold a grid of blocks without being told the output size, on the lazy first call and after the class swap."""
    layer = FoldExt(**kwargs)
    kwargs = {k: v for k, v in kwargs.items() if k != "output_padding"}
    fold = Fold(output_size, **kwargs)
    for _ in range(2):
        grid = torch.randn(2, 36, 3, 4)
        assert torch.equal(layer(grid), fold(grid.flatten(2)))
    assert type(layer) is FoldExt.cls_to_become
    assert layer.output_size == output_size


def test_fold_ext_restores_what_unfold_ext_took_apart() -> None:
    """Take the blocks of `UnfoldExt` back once they are laid out as the grid its `output_size` gives."""
    unfold, fold = UnfoldExt(kernel_size=2, stride=2), FoldExt(kernel_size=2, stride=2)
    x = torch.randn(2, 3, 4, 6)
    for _ in range(2):
        assert torch.equal(fold(unfold(x).unflatten(-1, unfold.output_size)), x)


def test_fold_ext_refuses_a_grid_of_another_size() -> None:
    """The first grid fixes the output size, so another one must raise even when it holds as many blocks.

    `torch.nn.Fold` checks only their number: it would fold a (4, 3) grid into the shape of the (3, 4) one.
    """
    layer = FoldExt(kernel_size=2, stride=2)
    layer(torch.randn(1, 12, 3, 4))
    with pytest.raises(ValueError, match=r"\(3, 4\).*\(4, 3\)"):
        layer(torch.randn(1, 12, 4, 3))


def test_fold_ext_takes_its_output_size_on_the_meta_device() -> None:
    """Run the shape pass of the sharded strategies, which build the model on meta."""
    layer = FoldExt(kernel_size=2, stride=2)
    for _ in range(2):
        out = layer(torch.empty(2, 12, 3, 4, device="meta"))
        assert (out.shape, out.device.type) == ((2, 3, 6, 8), "meta")
