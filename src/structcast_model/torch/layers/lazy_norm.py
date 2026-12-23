"""Lazy normalization layer."""

from contextlib import nullcontext
from typing import Any

from torch.nn import LayerNorm, RMSNorm, UninitializedParameter
from torch.nn.functional import layer_norm, rms_norm
from torch.nn.modules.lazy import LazyModuleMixin

from structcast_model.torch.types import DeviceLike, DType, Tensor
from torch import autocast, no_grad


class _RMSNorm(RMSNorm):
    """:class:`torch.nn.RMSNorm` that keeps the input dtype under autocast.

    Private: it is what :class:`LazyRMSNorm` becomes, and it exists as a subclass only so the lazy class and its
    materialized class share this ``forward`` (``cls_to_become`` must be a class that carries it).
    """

    def forward(self, x: Tensor) -> Tensor:
        """Normalize ``x`` in its own dtype with autocast disabled and the weight cast to that dtype."""
        # Meta has no autocast, and torch.compile cannot trace `torch.amp.is_autocast_available` before torch 2.12.
        with nullcontext() if x.device.type == "meta" else autocast(device_type=x.device.type, enabled=False):
            weight = None if self.weight is None else self.weight.to(x.dtype)
            return rms_norm(x, self.normalized_shape, weight, self.eps)


class _LayerNorm(LayerNorm):
    """:class:`torch.nn.LayerNorm` that keeps the input dtype under autocast.

    Private for the same reason as :class:`_RMSNorm`.
    """

    def forward(self, input: Tensor) -> Tensor:
        """Normalize ``input`` in its own dtype with autocast disabled and the weight and bias cast to that dtype."""
        with nullcontext() if input.device.type == "meta" else autocast(device_type=input.device.type, enabled=False):
            weight = None if self.weight is None else self.weight.to(input.dtype)
            bias = None if self.bias is None else self.bias.to(input.dtype)
            return layer_norm(input, self.normalized_shape, weight, bias, self.eps)


class LazyRMSNorm(LazyModuleMixin, _RMSNorm):
    """Lazy version of :class:`torch.nn.RMSNorm`.

    Under CUDA autocast (bf16/fp16) the stock layer sits on the fp32 list: it upcasts its input and returns fp32. This
    layer runs the fused kernel in the input dtype instead and returns that dtype, on the first call as well as later
    ones. The parameters stay fp32, and so do their gradients, but the weight is rounded to the input dtype before the
    kernel, so the weight gradient is only accurate to that dtype. Without autocast, and for an input dtype equal to the
    weight dtype, the result is the same as the stock layer's. After the first call it is an ordinary
    :class:`torch.nn.RMSNorm` subclass with the same parameters and ``state_dict`` keys.

    Attributes:
        channels: Number of channels.
        eps: A value added to the denominator for numerical stability. Default: 1e-5
        elementwise_affine: Whether to learn a separate scale and bias for each channel
    """

    cls_to_become = _RMSNorm
    weight: UninitializedParameter  # type: ignore[assignment]
    channels: int = 1

    def __init__(
        self,
        channels: int = 1,
        eps: float | None = None,
        elementwise_affine: bool = True,
        device: DeviceLike | None = None,
        dtype: DType | None = None,
    ) -> None:
        """Initialize LazyRMSNorm layer."""
        factory_kwargs: dict[str, Any] = {"device": device, "dtype": dtype}
        super().__init__(0, eps, False)
        self.channels = channels
        self.elementwise_affine = elementwise_affine
        if elementwise_affine:
            self.weight = UninitializedParameter(**factory_kwargs)

    def reset_parameters(self) -> None:
        """Reset parameters."""
        if not self.has_uninitialized_params() and self.normalized_shape[-1] != 0:
            super().reset_parameters()

    def initialize_parameters(self, input: Tensor) -> None:
        """Initialize parameters based on input tensor shape."""
        # Without affine there is no parameter left uninitialized, but the shape still has to come from the input.
        if self.has_uninitialized_params() or not self.elementwise_affine:
            with no_grad():
                self.normalized_shape = input.shape[-self.channels :]
                if self.elementwise_affine:
                    self.weight.materialize(self.normalized_shape)
                self.reset_parameters()


class LazyLayerNorm(LazyModuleMixin, _LayerNorm):
    """Lazy version of :class:`torch.nn.LayerNorm`.

    Keeps the input dtype under CUDA autocast like :class:`LazyRMSNorm`, with the weight and the bias cast to it; the
    same precision note applies to both gradients.
    """

    cls_to_become = _LayerNorm
    weight: UninitializedParameter  # type: ignore[assignment]
    bias: UninitializedParameter  # type: ignore[assignment]
    channels: int = 1

    def __init__(
        self,
        channels: int = 1,
        eps: float = 1e-5,
        elementwise_affine: bool = True,
        bias: bool = True,
        device: DeviceLike | None = None,
        dtype: DType | None = None,
    ) -> None:
        """Initialize LazyLayerNorm layer."""
        factory_kwargs: dict[str, Any] = {"device": device, "dtype": dtype}
        super().__init__(0, eps, False, False)
        self.channels = channels
        self.elementwise_affine = elementwise_affine
        if elementwise_affine:
            self.weight = UninitializedParameter(**factory_kwargs)
            if bias:
                self.bias = UninitializedParameter(**factory_kwargs)

    def reset_parameters(self) -> None:
        """Reset parameters."""
        if not self.has_uninitialized_params() and self.normalized_shape[-1] != 0:
            super().reset_parameters()

    def initialize_parameters(self, input: Tensor) -> None:
        """Initialize parameters based on input tensor shape."""
        # Without affine there is no parameter left uninitialized, but the shape still has to come from the input.
        if self.has_uninitialized_params() or not self.elementwise_affine:
            with no_grad():
                self.normalized_shape = input.shape[-self.channels :]
                if self.elementwise_affine:
                    self.weight.materialize(self.normalized_shape)
                    if self.bias is not None:
                        self.bias.materialize(self.normalized_shape)
                self.reset_parameters()


__all__ = ["LazyLayerNorm", "LazyRMSNorm"]
