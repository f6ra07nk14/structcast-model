"""Fold and Unfold Layers."""

from torch.nn import Fold, Unfold
from torch.nn.modules.lazy import LazyModuleMixin

from structcast_model.torch.types import Tensor


def compute_spatial_shape(
    spatial_shape: tuple[int, ...],
    kernel_size: int | tuple[int, ...],
    dilation: int | tuple[int, ...],
    padding: int | tuple[int, ...],
    stride: int | tuple[int, ...],
) -> tuple[int, ...]:
    """Compute the spatial shape."""
    shape_size = len(spatial_shape)
    return tuple(
        (v + 2 * p - (d * (k - 1) + 1)) // s + 1
        for v, k, d, p, s in zip(
            spatial_shape,
            (kernel_size,) * shape_size if isinstance(kernel_size, int) else kernel_size,
            (dilation,) * shape_size if isinstance(dilation, int) else dilation,
            (padding,) * shape_size if isinstance(padding, int) else padding,
            (stride,) * shape_size if isinstance(stride, int) else stride,
            strict=False,
        )
    )


def compute_transposed_spatial_shape(
    spatial_shape: tuple[int, ...],
    kernel_size: int | tuple[int, ...],
    dilation: int | tuple[int, ...],
    padding: int | tuple[int, ...],
    stride: int | tuple[int, ...],
    output_padding: int | tuple[int, ...],
) -> tuple[int, ...]:
    """Compute the transposed spatial shape."""
    shape_size = len(spatial_shape)
    return tuple(
        (v - 1) * s - 2 * p + d * (k - 1) + o + 1
        for v, k, d, p, s, o in zip(
            spatial_shape,
            (kernel_size,) * shape_size if isinstance(kernel_size, int) else kernel_size,
            (dilation,) * shape_size if isinstance(dilation, int) else dilation,
            (padding,) * shape_size if isinstance(padding, int) else padding,
            (stride,) * shape_size if isinstance(stride, int) else stride,
            (output_padding,) * shape_size if isinstance(output_padding, int) else output_padding,
            strict=False,
        )
    )


class UnfoldExt(LazyModuleMixin, Unfold):
    """Extended Unfold Layer (Channel)."""

    cls_to_become = Unfold  # type: ignore[assignment]
    input_size: tuple[int, ...]
    output_size: tuple[int, ...]

    def __init__(
        self,
        kernel_size: int | tuple[int, ...] = 1,
        dilation: int | tuple[int, ...] = 1,
        padding: int | tuple[int, ...] = 0,
        stride: int | tuple[int, ...] = 1,
    ) -> None:
        """Initialize UnfoldExt layer."""
        super().__init__(kernel_size, dilation, padding, stride)
        self.input_size = (0,)
        self.output_size = (0,)

    def initialize_parameters(self, input: Tensor) -> None:
        """Initialize parameters based on input tensor shape."""
        if self.input_size[0] == 0:
            self.input_size = input.shape[2:]
            self.output_size = compute_spatial_shape(
                self.input_size,
                kernel_size=self.kernel_size,
                dilation=self.dilation,
                padding=self.padding,
                stride=self.stride,
            )


class _GridFold(Fold):
    """:class:`torch.nn.Fold` that takes its blocks as a grid.

    Private: it is what :class:`FoldExt` becomes, so that the materialized layer keeps this ``forward``.
    """

    input_size: tuple[int, ...]

    def forward(self, input: Tensor) -> Tensor:
        """Fold a (N, C * prod(kernel_size), H', W') grid of blocks.

        Raises:
            ValueError: If the grid is not the one the output size was inferred from. :class:`torch.nn.Fold` checks
                only the number of blocks and would fold another grid of as many into the wrong shape.
        """
        if input.shape[2:] != self.input_size:
            raise ValueError(f"Expected a {tuple(self.input_size)} grid of blocks, got {tuple(input.shape[2:])}.")
        return super().forward(input.flatten(2))


class FoldExt(LazyModuleMixin, _GridFold):
    """:class:`torch.nn.Fold` that infers its output size from the grid of blocks it is given.

    The input is (N, C * prod(kernel_size), H', W'), with H' x W' blocks. The first grid fixes the output size, and any
    other grid is refused. The output of :class:`UnfoldExt` keeps its blocks in one axis, so it needs
    ``.unflatten(-1, unfold.output_size)`` first. That layer keeps the size of its first input in the same way, so its
    ``output_size`` describes only inputs of that size.
    """

    cls_to_become = _GridFold
    output_padding: int | tuple[int, ...]

    def __init__(
        self,
        kernel_size: int | tuple[int, ...] = 1,
        dilation: int | tuple[int, ...] = 1,
        padding: int | tuple[int, ...] = 0,
        stride: int | tuple[int, ...] = 1,
        output_padding: int | tuple[int, ...] = 0,
    ) -> None:
        """Initialize FoldExt layer."""
        super().__init__((0,), kernel_size, dilation, padding, stride)
        self.input_size = (0,)
        self.output_padding = output_padding

    def initialize_parameters(self, input: Tensor) -> None:
        """Initialize parameters based on input tensor shape."""
        if self.input_size[0] == 0:
            self.input_size = input.shape[2:]
            self.output_size = compute_transposed_spatial_shape(
                self.input_size,
                kernel_size=self.kernel_size,
                dilation=self.dilation,
                padding=self.padding,
                stride=self.stride,
                output_padding=self.output_padding,
            )


__all__ = ["FoldExt", "UnfoldExt", "compute_spatial_shape", "compute_transposed_spatial_shape"]
