"""Gradient clipping."""

from collections.abc import Iterable
from typing import TYPE_CHECKING, Any

import torch

if TYPE_CHECKING:
    from torch.distributed import tensor as dtensor
else:
    from structcast.utils.lazy_import import LazyModuleImporter

    dtensor = LazyModuleImporter("torch.distributed.tensor")


def clip_gradients(
    parameters: Iterable[torch.Tensor], value: float, mode: str = "norm", norm_type: float = 2.0
) -> None:
    """Clip the gradients of *parameters* in place, including gradients laid out on different device meshes.

    A ``parallel_modules`` plan converts only the modules it names, so a tensor-parallel run holds plain
    gradients next to ``DTensor`` ones, and one that also shards on the data axis holds ``DTensor`` gradients
    on two meshes. torch's own clipping refuses the first mix, and a total norm over the second. Here each
    mesh is a group of its own, and in ``"norm"`` mode the norms of the groups are combined into one total
    that scales every gradient, which is the norm a single device would compute. They are gathered to plain
    tensors first, because a norm on one mesh neither combines with another's nor scales its gradients.
    Clipping each group by its own norm would raise nothing and scale the groups by different coefficients.

    When all gradients share one mesh, or none has any, this is torch's own clipping; only several meshes need
    the norm helpers that torch 2.5 lacks. The call has the shape of timm's ``dispatch_clip_grad``, so a
    ``CLIP`` pattern in its ``norm`` or ``value`` mode keeps its ``_bind_`` when it moves here.

    Args:
        parameters (Iterable[torch.Tensor]): The parameters whose gradients are clipped, or a single one. Those
            without a gradient are skipped.
        value (float): The largest total norm in ``"norm"`` mode, the largest absolute element in ``"value"`` mode.
        mode (str): ``"norm"`` or ``"value"``.
        norm_type (float): The p of the norm; ``"value"`` mode does not read it.

    Raises:
        ValueError: if *mode* is neither ``"norm"`` nor ``"value"``.
    """
    if mode not in ("norm", "value"):
        raise ValueError(f"Unknown clip mode {mode!r}. Available modes: norm, value.")
    groups: dict[Any, list[torch.Tensor]] = {}
    for parameter in [parameters] if isinstance(parameters, torch.Tensor) else parameters:
        if parameter.grad is not None:
            mesh = parameter.grad.device_mesh if isinstance(parameter.grad, dtensor.DTensor) else None
            groups.setdefault(mesh, []).append(parameter)
    if mode == "value":
        for group in groups.values():
            torch.nn.utils.clip_grad_value_(group, value)
    elif len(groups) < 2:
        for group in groups.values():
            torch.nn.utils.clip_grad_norm_(group, value, norm_type=norm_type)
    else:
        norms = [
            torch.nn.utils.get_total_norm([p.grad for p in group if p.grad is not None], norm_type)
            for group in groups.values()
        ]
        norms = [norm.full_tensor() if isinstance(norm, dtensor.DTensor) else norm for norm in norms]
        total = torch.nn.utils.get_total_norm(norms, norm_type)
        for group in groups.values():
            torch.nn.utils.clip_grads_with_norm_(group, value, total)


__all__ = ["clip_gradients"]
