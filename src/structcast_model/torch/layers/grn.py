"""Global Response Normalization (GRN) layer."""

from torch.nn import Module, Parameter
from torch.nn.init import zeros_

from structcast_model.torch.types import DeviceLike, DType, Tensor
from torch import addcmul, empty


class GlobalResponseNorm(Module):
    """Global Response Normalization (GRN) layer.

    Scales every channel by its L2 norm over the spatial axes, relative to the mean of those norms over the channels,
    applies a learned weight and bias per channel, and adds the input back. The arguments and the ``state_dict`` keys
    are those of the timm layer of the same name, so checkpoints load into either one. That layer has no
    ``reset_parameters``, which the sharded strategies need to initialize a model they build on the meta device.

    Attributes:
        eps: A value added to the denominator for numerical stability.
        channels_last: Whether the input is (N, H, W, C) instead of (N, C, H, W).
    """

    def __init__(
        self,
        dim: int,
        eps: float = 1e-6,
        channels_last: bool = True,
        device: DeviceLike | None = None,
        dtype: DType | None = None,
    ) -> None:
        """Initialize the layer for inputs of ``dim`` channels."""
        super().__init__()
        self.eps = eps
        self.channels_last = channels_last
        self.weight = Parameter(empty(dim, device=device, dtype=dtype))
        self.bias = Parameter(empty(dim, device=device, dtype=dtype))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Zero the weight and the bias, which makes the layer an identity."""
        zeros_(self.weight)
        zeros_(self.bias)

    def forward(self, input: Tensor) -> Tensor:
        """Apply Global Response Normalization to the input."""
        spatial, channel, shape = ((1, 2), -1, (-1,)) if self.channels_last else ((2, 3), 1, (-1, 1, 1))
        norm = input.norm(p=2, dim=spatial, keepdim=True)
        response = input * (norm / (norm.mean(dim=channel, keepdim=True) + self.eps))
        return input + addcmul(self.bias.view(shape), self.weight.view(shape), response)


__all__ = ["GlobalResponseNorm"]
