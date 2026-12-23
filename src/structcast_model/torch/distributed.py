"""Distributed strategies: how models are wrapped, synchronized, and turned into checkpointable state.

A distributed strategy is the replaceable unit deciding how models are wrapped for a training run,
how their initial weights are made identical across ranks, whether their ``BatchNorm`` layers are
converted to ``SyncBatchNorm``, and how model/optimizer state becomes a loadable checkpoint. Exactly
one strategy is active per run; single-device training uses :class:`SingleDeviceStrategy` rather than
a special case.

Every ``state_dict``/``load_state_dict`` implementation routes through
``torch.distributed.checkpoint.state_dict`` so checkpoint keys are identical for raw,
``torch.compile``'d, DDP-wrapped, and ``fully_shard``'d models.
"""

from collections import OrderedDict
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from itertools import chain
from logging import getLogger
import os
import pickle
import random
import re
from types import MethodType, ModuleType
from typing import TYPE_CHECKING, Any, Literal, ParamSpec, TypeGuard, TypeVar, cast, overload

import numpy as np
from structcast.utils.lazy_import import try_import
from torch.distributed.tensor import DTensor
from torch.nn.modules.batchnorm import _BatchNorm
from torch.optim.swa_utils import AveragedModel, get_swa_multi_avg_fn
from torch.utils._python_dispatch import TorchDispatchMode
from typing_extensions import Protocol, runtime_checkable

from structcast_model.checkpoints import CheckpointStrategy
from structcast_model.torch.utils import get_torch_device, get_torch_device_type
import torch

if TYPE_CHECKING:
    from timm import layers as timm_layers
    from timm.utils import distributed as timm_distributed
else:
    from structcast.utils.lazy_import import LazyModuleImporter

    timm_layers = LazyModuleImporter("timm.layers")
    timm_distributed = LazyModuleImporter("timm.utils.distributed")

logger = getLogger(__name__)

with try_import() as _fsdp_imports:
    from torch.distributed.fsdp import FSDPModule, MixedPrecisionPolicy, fully_shard

with try_import() as _dcp_imports:
    from torch.distributed.checkpoint import state_dict as _dcp_state_dict
    from torch.distributed.device_mesh import DeviceMesh, init_device_mesh

with try_import() as _tp_imports:
    from torch.distributed.tensor.parallel import (
        ColwiseParallel,
        ParallelStyle,
        RowwiseParallel,
        SequenceParallel,
        parallelize_module,
    )

_ModuleT = TypeVar("_ModuleT", bound=torch.nn.Module)
_P = ParamSpec("_P")
_R = TypeVar("_R")


class _HasParamGroups(Protocol):
    """Anything exposing torch's mutable ``param_groups`` list: an optimizer or a proxy delegating to one."""

    param_groups: list[dict[str, Any]]


_DTYPES = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}

PARALLEL_STYLES = ("column", "row", "sequence", "column_heads")
"""The tensor-parallel styles a ``parallel_modules`` entry may name; any other value is used as the
``ParallelStyle`` instance itself, which is the escape hatch for the styles this vocabulary lacks."""


@overload
def initial_distributed_env(
    device: str | None = None,
    dist_backend: str | None = None,
    dist_url: str | None = None,
    *,
    return_dict: Literal[True] = True,
) -> dict[str, Any]: ...


@overload
def initial_distributed_env(
    device: str | None = None,
    dist_backend: str | None = None,
    dist_url: str | None = None,
    *,
    return_dict: Literal[False] = False,
) -> tuple[str, int, int, int, bool]: ...


def initial_distributed_env(
    device: str | None = None,
    dist_backend: str | None = None,
    dist_url: str | None = None,
    *,
    return_dict: bool = True,
) -> dict[str, Any] | tuple[str, int, int, int, bool]:
    """Initialize the distributed environment.

    One process group serves every strategy: DDP all-reduces over it, and
    :class:`FullyShardedDataParallelStrategy` derives its device mesh from it at wrap time, so
    there is no FSDP2-specific environment setup.

    Args:
        device (str | None): The device to run the model on, e.g., 'cuda' or 'cpu'.
        dist_backend (str | None): The backend to use for distributed training.
            If None, the backend will be automatically selected based on the device.
        dist_url (str | None): The URL to use for distributed training initialization.
            If None, the URL will be automatically generated based on the environment.
        return_dict (bool): Whether to return the result as a dictionary.

    Returns:
        If return_dict is False, returns a tuple of (device, global_rank, local_rank, world_size, distributed).
        If return_dict is True, returns a dictionary with device, global_rank, local_rank, world_size, distributed keys.
    """
    if timm_distributed.is_distributed_env() and torch.distributed.is_initialized():
        if "SLURM_PROCID" in os.environ:
            local_rank, global_rank, world_size = timm_distributed.world_info_from_env()
        else:
            local_rank, _, _ = timm_distributed.world_info_from_env()
            world_size = torch.distributed.get_world_size()
            global_rank = torch.distributed.get_rank()
        device_type = get_torch_device_type(device)
        result = {
            "device": f"{device_type}:{local_rank}" if device_type != "cpu" else "cpu",
            "global_rank": global_rank,
            "local_rank": local_rank,
            "world_size": world_size,
            "distributed": True,
        }
    else:
        device = get_torch_device(device)
        result = timm_distributed.init_distributed_device_so(
            device=device, dist_backend=dist_backend, dist_url=dist_url
        )
    if return_dict:
        return result
    return result["device"], result["global_rank"], result["local_rank"], result["world_size"], result["distributed"]


def sync_gate(module: object, armed: bool) -> None:
    """Arm or disarm *module*'s next gradient synchronization; a no-op for plain modules.

    Generated training steps call this immediately before every model invocation. ``armed`` is
    computed at code-generation time as "the model is owned by the current optimizer segment AND
    this is its last invocation in the segment", multiplied at runtime by the update-step flag, so
    gradient all-reduce (DDP) or reduce-scatter (FSDP2) fires exactly once per update, on the
    final backward.

    The flag is deliberately left in place rather than scoped: DDP reads it when the forward
    prepares the reducer, but FSDP2 reads it at backward time, after the gated invocation — any
    restore in between would re-enable reduce-scatter before the backward ran. The next gate on
    the same module overwrites the flag, so nothing ever needs restoring. On plain modules both
    branches are false, keeping single-device flow functions fully traceable.
    """
    if isinstance(module, torch.nn.parallel.DistributedDataParallel):
        module.require_backward_grad_sync = armed
    elif _fsdp_imports.is_successful and isinstance(module, FSDPModule):
        module.set_requires_gradient_sync(armed)


def split_mixed_param_groups(optimizer: _HasParamGroups) -> None:
    """Rewrite *optimizer*'s parameter groups so none of them mixes ``DTensor``s with plain tensors.

    Tensor parallelism converts only the parameters its ``parallel_modules`` globs name into
    ``DTensor``s; everything else -- a vision transformer's patch embedding, class token, layer norms
    and head -- stays a plain tensor, and a learner puts all of them into one parameter group. torch's
    default multi-tensor path then hands that group to a single ``_foreach_*`` call, whose dispatcher
    refuses a list holding both kinds, so a stock tensor-parallel run dies on its first
    ``optimizer.step()`` with ``aten._foreach_lerp_.Scalar got mixed torch.Tensor and DTensor``.

    A mixed group becomes one subgroup per kind, carrying the same hyperparameters and the same
    parameters in the same order. ``create_opt`` builds ``params`` and ``param_names`` in lockstep,
    so the names are cut along with the parameters: each subgroup's ``param_names`` names exactly its
    own parameters, and a group carrying no names produces subgroups carrying none either. A group
    that is already uniform is left as the very object it was, which makes this an identity for every
    run with no ``DTensor`` in it -- which is why it runs for every optimizer rather than under the
    tensor-parallel strategies alone: a hand-written strategy, or a wrapper added later, produces the
    same mixture and needs the same protection.

    Splitting is the fix that changes no arithmetic: an optimizer's update is independent per
    parameter, and the grouping decides only which of them are fused into one kernel call. Passing
    ``foreach=False`` would clear the crash too, but it gives up the fused path for the ``DTensor``
    majority as well and measurably moves the numerics; making every non-parallelized parameter a
    replicated ``DTensor`` instead breaks the forward pass, where those modules would then run
    ``DTensor`` parameters against plain activations.

    Must run before anything reads the group list back: a checkpoint written from a split optimizer
    has to load into an identically split one, and an LR scheduler snapshots one base rate per group
    when it is constructed.

    Args:
        optimizer (_HasParamGroups): The optimizer whose ``param_groups`` are rewritten in place. Duck-typed,
            because an optimizer proxy delegates ``param_groups`` to the optimizer it wraps, and that
            is the list that has to change.
    """
    groups: list[dict[str, Any]] = []
    for group in optimizer.param_groups:
        kinds: dict[bool, list[int]] = {}
        for index, parameter in enumerate(group["params"]):
            plain = type(parameter) in (torch.Tensor, torch.nn.Parameter)
            kinds.setdefault(plain, []).append(index)
        if len(kinds) < 2:
            groups.append(group)
        else:
            for indices in kinds.values():
                subgroup = {**group, "params": [group["params"][i] for i in indices]}
                if "param_names" in group:
                    subgroup["param_names"] = [group["param_names"][i] for i in indices]
                groups.append(subgroup)
    if len(groups) == len(optimizer.param_groups):
        return
    logger.info(
        "Splitting %d optimizer parameter group(s) into %d so that none of them mixes DTensor with "
        "plain parameters, which the multi-tensor optimizer path cannot fuse.",
        len(optimizer.param_groups),
        len(groups),
    )
    optimizer.param_groups[:] = groups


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
            mesh = parameter.grad.device_mesh if isinstance(parameter.grad, DTensor) else None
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
        norms = [norm.full_tensor() if isinstance(norm, DTensor) else norm for norm in norms]
        total = torch.nn.utils.get_total_norm(norms, norm_type)
        for group in groups.values():
            torch.nn.utils.clip_grads_with_norm_(group, value, total)


@runtime_checkable
class DistributedStrategy(CheckpointStrategy, Protocol):
    """Protocol for the strategy owning the distributed lifecycle of a training run.

    The learner creates any averages, then calls ``prepare`` before constructing optimizers
    and capturing the prepared modules in its step closures.

    Checkable with ``isinstance`` only: ``data_rank`` and ``data_world_size`` are non-method members,
    and ``issubclass`` against a protocol that has any of those raises ``TypeError`` by design --
    attribute-style annotations are counted the same way, so there is no spelling that keeps it.
    """

    compile_kw: Mapping[str, Any] | None

    @property
    def initialization_device(self) -> str:
        """Device on which the command builds the unprepared model."""

    def prepare(
        self, models: Mapping[str, torch.nn.Module], averages: Mapping[str, AveragedModel]
    ) -> OrderedDict[str, torch.nn.Module]:
        """Prepare the live models and their averages before an optimizer captures parameters."""

    @property
    def data_rank(self) -> int:
        """Which slice of the dataset this rank must consume, and what its seed is derived from.

        The global rank wherever every rank holds its own replica (DDP, FSDP2), but 0 on every rank
        of a tensor-parallel group: those ranks split one model and must run the identical batch
        through it under the identical dropout mask. A run reading the global
        rank instead would feed a tensor-parallel group as many different batches as it has ranks,
        and every shard would draw its own mask -- both silently wrong rather than failing.
        """

    @property
    def data_world_size(self) -> int:
        """How many distinct dataset slices the run is split into: the data axis of the mesh."""

    def wrap(self, models: "OrderedDict[str, torch.nn.Module]") -> "OrderedDict[str, torch.nn.Module]":
        """Wrap the models for this strategy and return the wrapped mapping."""

    @overload
    def compile(self, module: _ModuleT, compile_kw: Mapping[str, Any] | None) -> _ModuleT: ...

    @overload
    def compile(self, module: Callable[_P, _R], compile_kw: Mapping[str, Any] | None) -> Callable[_P, _R]: ...

    def compile(self, module: Callable[_P, _R], compile_kw: Mapping[str, Any] | None) -> Callable[_P, _R]:
        """Compile *module* where this strategy wants its compile units, and return what to use.

        ``compile_kw`` of ``None`` returns *module* unchanged. Modules are compiled in place, so the
        returned object is the one handed in; plain callables (the generated flow functions) have no
        in-place form and come back wrapped.
        """

    def sync_initial_weights(self, models: Mapping[str, torch.nn.Module]) -> None:
        """Make every rank's initial weights identical. Must be called on every rank, before wrap."""

    def state_dict(
        self,
        models: Mapping[str, torch.nn.Module],
        optimizers: Mapping[str, Any] | None = None,
        optimizer_models: Mapping[str, list[str]] | None = None,
        *,
        sharded: bool = False,
    ) -> dict[str, Any]:
        """Produce ``{"models": ..., "optimizers": ...}`` with wrapper-free keys.

        Collective for distributed strategies: every rank must call it; rank 0 receives the
        gathered tensors and the other ranks receive empty mappings. With sharded=True each
        rank receives its own DCP tensors.
        """

    def load_state_dict(
        self,
        models: Mapping[str, torch.nn.Module],
        optimizers: Mapping[str, Any],
        optimizer_models: Mapping[str, list[str]] | None,
        state: dict[str, Any] | None,
        *,
        shared: bool = False,
        sharded: bool = False,
    ) -> dict[str, Any]:
        """Load a training state produced by :meth:`state_dict` back into models and optimizers.

        Collective for distributed strategies: rank 0 passes the loaded *state*, the other ranks
        pass ``None``. Set shared=True when every rank has read a full checkpoint from
        shared storage, or sharded=True when DCP has loaded local shards. Returns the
        non-tensor parts of the state (``meta``, ``grad_scalers``) on every rank.
        """


def _optimizer_container(
    models: Mapping[str, torch.nn.Module],
    names: list[str],
) -> torch.nn.Module:
    """Group the models an optimizer owns so DCP can resolve its parameter FQNs."""
    return torch.nn.ModuleDict({n: models[n] for n in names})


def _split_optimizer(optimizer: Any) -> tuple[Any, Any]:
    """Keep the native optimizer visible to DCP and the scheduler in the small resume payload."""
    if hasattr(optimizer, "scheduler") and isinstance(getattr(optimizer, "optimizer", None), torch.optim.Optimizer):
        return optimizer.optimizer, optimizer.scheduler
    return optimizer, None


def _innermost_module(module: torch.nn.Module) -> torch.nn.Module:
    """Peel DDP and torch.compile wrappers off *module*, in whatever order they were applied.

    By type, never by attribute name: an `AveragedModel` keeps the module it averages under `.module`
    too, and peeling that one would save a fragment of the average and load it back into nothing.
    """
    while True:
        if isinstance(module, torch.nn.parallel.DistributedDataParallel):
            module = module.module
        elif isinstance(inner := getattr(module, "_orig_mod", None), torch.nn.Module):
            module = inner
        else:
            return module


@dataclass(kw_only=True)
class _StateDictMixin:
    """Shared DCP-based state production and loading."""

    _broadcast_on_load = False

    strict_optimizer_load: bool = True
    """Whether a resumed optimizer state must cover every trainable parameter. ``True`` keeps torch's
    rejection of a gap (descriptive on torch >= 2.10, a bare ``KeyError`` before); ``False`` accepts
    any coverage — even none — leaving unmatched parameters the zeroed state torch materializes.
    Missing state is never synthesized."""

    _api: Any = field(init=False, repr=False)

    def __post_init__(self) -> None:
        """Resolve the ``torch.distributed.checkpoint.state_dict`` module, or ``None`` on old torch.

        ``None`` selects the wrapper-free fallback in :meth:`state_dict` and :meth:`load_state_dict`.
        Every strategy defining its own ``__post_init__`` must chain into this one, or it inherits
        the field without ever getting a value.
        """
        post = getattr(super(), "__post_init__", None)
        if post is not None:
            post()
        self._api = _dcp_state_dict if _dcp_imports.is_successful else None

    def state_dict(
        self,
        models: Mapping[str, torch.nn.Module],
        optimizers: Mapping[str, Any] | None = None,
        optimizer_models: Mapping[str, list[str]] | None = None,
        *,
        sharded: bool = False,
    ) -> dict[str, Any]:
        """Produce wrapper-free model (and optimizer) state dicts. See :class:`DistributedStrategy`."""
        if sharded and optimizers:
            for name, optimizer in optimizers.items():
                if not optimizer_models or not optimizer_models.get(name):
                    raise ValueError(
                        f'DCP needs an optimizer_models pairing for "{name}" to allocate its state before restore.'
                    )
                native, _ = _split_optimizer(optimizer)
                if not isinstance(native, torch.optim.Optimizer):
                    raise ValueError(
                        f'DCP needs a torch.optim.Optimizer for "{name}", directly or inside a scheduler wrapper.'
                    )
        api = self._api
        if api is None:
            states: dict[str, Any] = {"models": {n: _innermost_module(m).state_dict() for n, m in models.items()}}
            if optimizers is not None:
                states["optimizers"] = {n: o.state_dict() for n, o in optimizers.items()}
            return states
        options = api.StateDictOptions(full_state_dict=not sharded, cpu_offload=not sharded)
        states = {"models": {n: api.get_model_state_dict(m, options=options) for n, m in models.items()}}
        if optimizers is not None:
            if not optimizer_models and optimizers:
                self._require_pairing_or_warn("saving")
            optimizer_states: dict[str, Any] = {}
            for name, optimizer in optimizers.items():
                if optimizer_models:
                    optimizer, scheduler = _split_optimizer(optimizer)
                    if scheduler is not None:
                        states.setdefault("schedulers", {})[name] = scheduler.state_dict()
                if optimizer_models and self._dcp_handles(optimizer, "saving"):
                    optimizer_states[name] = api.get_optimizer_state_dict(
                        _optimizer_container(models, optimizer_models[name]), optimizer, options=options
                    )
                else:
                    optimizer_states[name] = optimizer.state_dict()
            states["optimizers"] = optimizer_states
        return states

    def load_state_dict(
        self,
        models: Mapping[str, torch.nn.Module],
        optimizers: Mapping[str, Any],
        optimizer_models: Mapping[str, list[str]] | None,
        state: dict[str, Any] | None,
        *,
        shared: bool = False,
        sharded: bool = False,
    ) -> dict[str, Any]:
        """Load a saved training state. See :class:`DistributedStrategy`."""
        if not (shared or sharded):
            state = self._share_state(state)
        if state is None:
            raise ValueError("A training state is required to resume from.")
        api = self._api
        model_states = state.get("models", {})
        optimizer_states = state.get("optimizers", {})
        for name in models:
            if name not in model_states:
                raise ValueError(
                    f'The saved training state carries no state for model "{name}": it was written '
                    "before that model was declared -- an EMA shadow added to the learner since, most "
                    "likely. Resume with the learner the checkpoint was saved from, or start a fresh run."
                )
        for name in optimizers:
            if name not in optimizer_states:
                raise ValueError(f'The saved training state carries no state for optimizer "{name}".')
        if api is None:
            for name, module in models.items():
                _innermost_module(module).load_state_dict(model_states[name])
            for name, optimizer in optimizers.items():
                optimizer.load_state_dict(optimizer_states[name])
            return state
        for name, module in models.items():
            api.set_model_state_dict(
                module,
                model_states[name],
                options=api.StateDictOptions(
                    full_state_dict=not sharded,
                    broadcast_from_rank0=self._broadcast_on_load and not (shared or sharded),
                ),
            )
        if not optimizer_models and optimizers:
            self._require_pairing_or_warn("loading")
        for name, optimizer in optimizers.items():
            optimizer, scheduler = _split_optimizer(optimizer) if optimizer_models else (optimizer, None)
            if optimizer_models and self._dcp_handles(optimizer, "loading"):
                self._set_optimizer_state(
                    api,
                    _optimizer_container(models, optimizer_models[name]),
                    optimizer,
                    optimizer_states[name],
                    sharded=sharded,
                )
            else:
                optimizer.load_state_dict(optimizer_states[name])
            if scheduler is not None:
                scheduler.load_state_dict(state["schedulers"][name])
        return state

    def _dcp_handles(self, optimizer: object, action: str) -> TypeGuard[torch.optim.Optimizer]:
        """Whether DCP can key this optimizer's state by parameter FQNs.

        A proxy exposing a native optimizer and a scheduler has already been split.
        Other proxies require their own state dict on strategies with replicated weights.
        """
        return isinstance(optimizer, torch.optim.Optimizer)

    def _set_optimizer_state(
        self,
        api: ModuleType,
        container: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        osd: dict[str, Any],
        *,
        sharded: bool,
    ) -> None:
        """Load one optimizer's full or locally sharded state.

        Optimizer states load without the broadcast option: torch's ``set_optimizer_state_dict``
        must infer a placement device from the *local* optimizer state, and stateless optimizers
        (e.g. plain SGD) never have one. For those, the saved state carries nothing but
        hyperparameters, which are restored directly.

        State keyed by parameter index comes from a save that had no pairing; this path matches
        entries by parameter name and cannot resolve positions, so such a state is refused instead
        of being silently discarded or half-applied. Name-keyed state loads under
        ``strict_optimizer_load``, which decides whether it must cover every trainable parameter.

        Raises:
            ValueError: if the saved optimizer state is keyed by parameter index.
        """
        state = osd.get("state", {})
        if state and all(isinstance(key, int) for key in state):
            raise ValueError(
                "The saved optimizer state is keyed by parameter index, not by parameter name: it was "
                "saved without an optimizer_models pairing, so its entries cannot be matched to the "
                "parameter names of this run. Resume from a training state saved with the pairing, "
                "or restart training."
            )
        if any(state.values()):
            options = api.StateDictOptions(full_state_dict=not sharded, strict=self.strict_optimizer_load)
            api.set_optimizer_state_dict(container, optimizer, optim_state_dict=osd, options=options)
            return
        for group, saved in zip(optimizer.param_groups, osd.get("param_groups", []), strict=False):
            group.update({k: v for k, v in saved.items() if k != "params"})

    def _share_state(self, state: dict[str, Any] | None) -> dict[str, Any]:
        """Make the non-tensor state parts available on this rank. Overridden by distributed strategies."""
        if state is None:
            raise ValueError("A training state is required to resume from.")
        return state

    def _require_pairing_or_warn(self, action: str) -> None:
        """React to a learner that does not expose its optimizer-to-models pairing."""
        logger.warning(
            "The learner exposes no optimizer_models pairing; %s optimizer state with plain "
            "state_dict keys instead of parameter names.",
            action,
        )


def _local(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.to_local() if isinstance(tensor, DTensor) else tensor


def _seed_average(name: str, shadow: torch.nn.Module, model: torch.nn.Module) -> None:
    """Seed the average without consuming the first update or gathering full parameters."""
    for a, b in zip(
        chain(shadow.parameters(), shadow.buffers()),
        chain(model.parameters(), model.buffers()),
        strict=True,
    ):
        if isinstance(a, DTensor) != isinstance(b, DTensor) or (
            isinstance(a, DTensor)
            and isinstance(b, DTensor)
            and (a.device_mesh != b.device_mesh or a.placements != b.placements)
        ):
            raise ValueError(f"EMA and live parameter placements differ for {name}.")
        _local(a).copy_(_local(b))


def _to_empty(model: torch.nn.Module, device: str) -> None:
    """Allocate *model*'s storage on *device*, keeping a tensor object registered in several places one object.

    ``Module.to_empty`` replaces a plain tensor leaving meta once per slot holding it, so a tied weight
    or buffer would come back as independent copies that train apart without an error. ``DTensor``
    parameters are swapped in place and keep their ties.
    """
    slots: dict[int, list[tuple[dict[str, Any], str]]] = {}
    for module in model.modules():
        for tensors in cast(tuple[dict[str, Any], ...], (module._parameters, module._buffers)):
            for name, tensor in tensors.items():
                if tensor is not None:
                    slots.setdefault(id(tensor), []).append((tensors, name))
    model.to_empty(device=device)
    for (owner, key), *ties in slots.values():
        for tensors, name in ties:
            tensors[name] = owner[key]


def _update_sharded_average(average: AveragedModel, model: torch.nn.Module) -> None:
    """Blend *model* into *average* once every parameter it exposes is its local shard.

    With ``reshard_after_forward=False`` a forward no backward follows leaves FSDP2 modules exposing
    gathered plain parameters, which the average's shards cannot be blended with. A pending backward
    gathers them again by itself, and gradients still accumulating are kept.
    """
    for module in model.modules():
        if isinstance(module, FSDPModule):
            module.reshard()
    type(average).update_parameters(average, model)


def _localize_average(average: AveragedModel) -> None:
    """Keep native averaging semantics while passing only local tensors to foreach kernels."""
    if _fsdp_imports.is_successful:
        # torch offers no hook before an update reads the live parameters, and the learner already holds
        # this instance, so the method is overridden on it. A bound method follows a deepcopy.
        average.update_parameters = MethodType(_update_sharded_average, average)  # type: ignore[method-assign]
    if average.avg_fn is not None:
        fn = average.avg_fn

        def single(a: torch.Tensor, b: torch.Tensor, n: torch.Tensor | int) -> torch.Tensor:
            value = fn(_local(a), _local(b), n)
            if isinstance(a, DTensor):
                return DTensor.from_local(value, a.device_mesh, a.placements, shape=a.shape, stride=a.stride())
            return value

        average.avg_fn = single
    else:
        multi = average.multi_avg_fn or get_swa_multi_avg_fn()

        def blend(a: Any, b: Any, n: torch.Tensor | int) -> None:
            multi([_local(t) for t in a], [_local(t) for t in b], n)

        average.multi_avg_fn = blend


@contextmanager
def _host_rng(seed: int) -> Iterator[None]:
    """Isolate host RNGs and reject draws that bypass distributed tensor placement."""
    python_state = random.getstate()
    numpy_state = np.random.get_state(legacy=False)
    try:
        random.seed(seed)
        np.random.seed(seed)
        before = random.getstate(), pickle.dumps(np.random.get_state(legacy=False))
        yield
        if torch.distributed.is_initialized() and torch.distributed.get_world_size() > 1:
            if before != (random.getstate(), pickle.dumps(np.random.get_state(legacy=False))):
                raise ValueError(
                    "Python and NumPy random initialization cannot account for shard placement. "
                    "Supply a deterministic initializer or use supported DTensor random operations."
                )
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)


class _InitializationRNG(TorchDispatchMode):
    """Track random operations even when an initializer supplies a private generator."""

    used = False

    def __torch_dispatch__(
        self, func: Any, types: Any, args: tuple[Any, ...] = (), kwargs: dict[str, Any] | None = None
    ) -> Any:
        self.used |= torch.Tag.nondeterministic_seeded in func.tags
        return func(*args, **(kwargs or {}))


def _initialize_module(
    module: torch.nn.Module,
    initializer: Callable[[torch.nn.Module], object] | None,
    *,
    resume: bool,
    check_rng: bool,
) -> None:
    """Initialize direct state after to_empty, except for tensors supplied by a checkpoint."""
    direct = dict(chain(module.named_parameters(recurse=False), module.named_buffers(recurse=False)))
    if resume:
        direct = {k: v for k, v in direct.items() if k in module._non_persistent_buffers_set}
    if not direct:
        return
    versions = {k: v._version for k, v in direct.items()}
    reset = getattr(module, "reset_parameters", None)
    with _InitializationRNG() if check_rng else nullcontext() as rng:
        if callable(reset):
            reset()
        random_reset = rng is not None and rng.used
        if rng is not None:
            rng.used = False
        covered = initializer is not None and initializer(module) is True
    if (random_reset and not covered) or (rng is not None and rng.used):
        raise ValueError(
            f"{type(module).__name__} requires random initialization on a mesh without DTensor RNG support. "
            "Supply a deterministic initializer returning True for the complete direct state or resume."
        )
    if covered:
        return
    missing = [
        k for k, v in direct.items() if not callable(reset) or (getattr(module, k) is v and v._version == versions[k])
    ]
    if missing:
        raise ValueError(
            f"{type(module).__name__} left state {missing} uninitialized after to_empty. "
            "Implement reset_parameters or supply an initializer returning True for the complete direct state."
        )


@dataclass(kw_only=True)
class _PreparationMixin:
    """Prepare models before optimizer construction, compiling the model root by default."""

    device: str
    compile_kw: Mapping[str, Any] | None = None
    initializers: Mapping[str, Callable[[torch.nn.Module], Any]] = field(default_factory=dict)
    resume: bool = False
    seed: int = 0

    @property
    def initialization_device(self) -> str:
        """Sharded strategies defer storage allocation until the placement plan is applied."""
        return "meta" if isinstance(self, (FullyShardedDataParallelStrategy, TensorParallelStrategy)) else self.device

    @torch.no_grad()
    def prepare(
        self, models: Mapping[str, torch.nn.Module], averages: Mapping[str, AveragedModel]
    ) -> OrderedDict[str, torch.nn.Module]:
        """Prepare the live and shadow modules together. Only the live models enter DDP."""
        strategy = cast(DistributedStrategy, self)
        live = OrderedDict(models)
        devices = {t.is_meta for m in live.values() for t in chain(m.parameters(), m.buffers())}
        if len(devices) > 1:
            raise ValueError("All parameters and buffers must be on meta when using deferred initialization.")
        deferred = True in devices
        if not deferred and not self.resume:
            if not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0:
                for name, model in live.items():
                    if name in self.initializers:
                        model.apply(self.initializers[name])
            strategy.sync_initial_weights(live)
        shadows = OrderedDict((f"ema_{name}", average.module) for name, average in averages.items())
        wrapped = self._wrap_with_shadows(live, shadows)
        if deferred:
            self._materialize(wrapped)
        for name, average in averages.items():
            average.module = shadows[f"ema_{name}"]
            if deferred:
                _to_empty(average, self.device)
                average.n_averaged.zero_()
            model = _innermost_module(wrapped[name])
            if self.initialization_device == "meta":
                _localize_average(average)
            _seed_average(name, average.module, model)
        return wrapped

    def _wrap_with_shadows(
        self, live: OrderedDict[str, torch.nn.Module], shadows: OrderedDict[str, torch.nn.Module]
    ) -> OrderedDict[str, torch.nn.Module]:
        """Match patterns across the full model set and keep DDP off frozen averages."""
        combined = live | shadows
        for model in (live if isinstance(self, SingleDeviceStrategy) else combined).values():
            self.compile(model, self.compile_kw)
        if isinstance(self, DistributedDataParallelStrategy):
            if self.sync_batchnorm:
                shadows.update(_convert_sync_batchnorm(shadows, self.device))
            wrapped = self.wrap(live)
        else:
            if isinstance(self, FullyShardedDataParallelStrategy):
                wrapped = self.wrap(combined, shadows=frozenset(shadows))
            else:
                wrapped = cast(DistributedStrategy, self).wrap(combined)
            for name in shadows:
                shadows[name] = wrapped.pop(name)
        return wrapped

    def _materialize(self, models: Mapping[str, torch.nn.Module]) -> None:
        """Allocate local shards and use a common seed without changing the training RNG stream."""
        device = torch.device(self.device)
        with _host_rng(self.seed), torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
            torch.random.default_generator.manual_seed(self.seed)
            if device.type == "cuda":
                torch.cuda.manual_seed(self.seed)
            for name, model in models.items():
                _to_empty(model, self.device)
                check_rng = device.type == "cpu" and any(
                    isinstance(p, DTensor) and p.device_mesh.size() > 1 for p in model.parameters()
                )
                for module in reversed(list(model.modules())):
                    _initialize_module(module, self.initializers.get(name), resume=self.resume, check_rng=check_rng)

    @overload
    def compile(self, module: _ModuleT, compile_kw: Mapping[str, Any] | None) -> _ModuleT: ...

    @overload
    def compile(self, module: Callable[_P, _R], compile_kw: Mapping[str, Any] | None) -> Callable[_P, _R]: ...

    def compile(self, module: Callable[_P, _R], compile_kw: Mapping[str, Any] | None) -> Callable[_P, _R]:
        """Compile in place when *module* is an ``nn.Module``, else wrap with ``torch.compile``.

        In-place compilation (``nn.Module.compile``) keeps the object identity: no ``OptimizedModule``
        wrapper shifts ``named_modules()`` paths or prefixes checkpoint keys with ``_orig_mod.``. Plain
        callables (the generated flow functions) have no in-place form, so they keep the wrapper.
        """
        if compile_kw is None:
            return module
        if isinstance(module, torch.nn.Module):
            module.compile(**compile_kw)
            return module
        return torch.compile(module, **compile_kw)


@dataclass(kw_only=True)
class SingleDeviceStrategy(_PreparationMixin, _StateDictMixin):
    """Strategy for single-device training: no wrapping, no cross-rank synchronization."""

    device: str
    """Device the run trains on, e.g. ``"cuda:0"`` or ``"cpu"``."""

    local_rank: int = 0
    """Local rank; unused on a single device, accepted for a uniform constructor."""

    def primary(self, action: Callable[[], _R]) -> _R:
        """Execute the action locally."""
        return action()

    def barrier(self) -> None:
        """A single device has no peers to wait for."""

    @property
    def data_rank(self) -> int:
        """The only slice there is."""
        return 0

    @property
    def data_world_size(self) -> int:
        """One device consumes the whole dataset."""
        return 1

    def wrap(self, models: "OrderedDict[str, torch.nn.Module]") -> "OrderedDict[str, torch.nn.Module]":
        """Return the models unchanged."""
        return models

    def sync_initial_weights(self, models: Mapping[str, torch.nn.Module]) -> None:
        """Nothing to synchronize on a single device."""


def primary(action: Callable[[], _R]) -> _R:
    """Run an action on global rank zero and share its small result or error with all ranks."""
    if not torch.distributed.is_initialized():
        return action()
    message: list[Any] = [None, None]
    if torch.distributed.get_rank() == 0:
        try:
            message[0] = action()
        except Exception as exc:
            message[1] = f"{type(exc).__name__}: {exc}"
    torch.distributed.broadcast_object_list(message, src=0)
    if message[1] is not None:
        raise RuntimeError(message[1])
    return message[0]


def barrier() -> None:
    """Wait for all ranks in the active process group."""
    if torch.distributed.is_initialized():
        torch.distributed.barrier()


class _MultiRankMixin:
    """Behavior shared by the strategies that train across ranks.

    ``initial_distributed_env`` is exposed on the classes because initializing the process group is
    the first step of every run trained under them (the CLI calls it before the strategy is
    instantiated, since the strategy's constructor arguments come from its result).
    """

    primary = staticmethod(primary)
    barrier = staticmethod(barrier)
    initial_distributed_env = staticmethod(initial_distributed_env)

    _broadcast_on_load = True

    @property
    def data_rank(self) -> int:
        """The global rank: every rank holds a full replica and consumes its own slice."""
        return torch.distributed.get_rank() if torch.distributed.is_initialized() else 0

    @property
    def data_world_size(self) -> int:
        """The world size: one replica per rank. Outside a process group there is one of everything."""
        return torch.distributed.get_world_size() if torch.distributed.is_initialized() else 1

    def sync_initial_weights(self, models: Mapping[str, torch.nn.Module]) -> None:
        """Broadcast rank 0's parameters and buffers, making rank-0-only initializers authoritative.

        The broadcast runs on plain pre-wrap tensors, so one implementation serves DDP (whose
        constructor's own broadcast is a side effect nobody owns) and FSDP2 (which performs none).
        """
        for module in models.values():
            for tensor in chain(module.parameters(), module.buffers()):
                torch.distributed.broadcast(tensor.data, src=0)

    def _share_state(self, state: dict[str, Any] | None) -> dict[str, Any]:
        """Broadcast everything but the model tensors from rank 0 to every rank.

        Model states stay rank-0-only and travel through ``set_model_state_dict``'s efficient
        ``broadcast_from_rank0`` path; optimizer states are object-broadcast here because that path
        cannot infer a device from stateless optimizers such as plain SGD.
        """
        payload = [None if state is None else {**state, "models": {name: {} for name in state.get("models", {})}}]
        torch.distributed.broadcast_object_list(payload, src=0)
        shared = payload[0] or {}
        if state is None:
            return shared
        return state


def _convert_module_sync_batchnorm(module: torch.nn.Module, converted: dict[int, torch.nn.Module]) -> torch.nn.Module:
    """Return *module* with every ``_BatchNorm`` layer that is not already synchronized converted.

    Walks the tree instead of handing the root to timm's converter, because that converter is not
    idempotent: it matches ``_BatchNorm``, and ``SyncBatchNormAct`` — timm's fused variant — is a
    ``torch.nn.SyncBatchNorm`` subclass but not a ``BatchNormAct2d``, so a second pass rebuilds it as a
    plain ``SyncBatchNorm`` and silently drops the activation, leaving the ``state_dict`` keys
    unchanged. A layer that already is a ``torch.nn.SyncBatchNorm`` is therefore left completely
    untouched — same object, same hooks, same ``process_group``.

    Every other ``_BatchNorm`` goes through timm's converter, so timm's fused norm-act layers survive:
    ``BatchNormAct2d`` becomes a ``SyncBatchNormAct`` that keeps running its activation, where torch's
    converter would replace it with a plain ``SyncBatchNorm`` and drop it. Other third-party
    ``_BatchNorm`` subclasses are still flattened to plain ``SyncBatchNorm``; the off-switch is their
    escape.
    """
    if id(module) in converted:
        return converted[id(module)]
    result = module
    if isinstance(module, _BatchNorm) and not isinstance(module, torch.nn.SyncBatchNorm):
        result = timm_layers.convert_sync_batchnorm(module)
    converted[id(module)] = result
    if result is module and not isinstance(module, torch.nn.SyncBatchNorm):
        for name, child in module._modules.items():
            if child is not None:
                replacement = _convert_module_sync_batchnorm(child, converted)
                if replacement is not child:
                    module.add_module(name, replacement)
    return result


def _convert_sync_batchnorm(
    models: "OrderedDict[str, torch.nn.Module]",
    device: str,
) -> "OrderedDict[str, torch.nn.Module]":
    """Return *models* with every ``_BatchNorm`` layer replaced by its ``SyncBatchNorm`` equivalent.

    Runs before any wrapping or sharding: the wrapper must see the final module tree, and per-block
    sharding matches paths on it. The conversion's return value is what callers must use — containers
    are converted in place, but a model that *is* a ``_BatchNorm`` comes back as a new module.
    Parameters and buffers are carried over by reference, so the rank-0 broadcast that ran before
    wrapping survives the conversion.

    The conversion is idempotent: layers that already are ``torch.nn.SyncBatchNorm`` instances, timm's
    fused ones included, are skipped along with their ``process_group``, so a pre-converted model comes
    back as it went in.

    Skipped on CPU devices, where ``SyncBatchNorm``'s training forward rejects the input outright
    once a process group is initialized, even with a single rank.
    """
    if "cpu" in device:
        return models
    converted: dict[int, torch.nn.Module] = {}
    return OrderedDict((n, _convert_module_sync_batchnorm(m, converted)) for n, m in models.items())


@dataclass(kw_only=True)
class DistributedDataParallelStrategy(_MultiRankMixin, _PreparationMixin, _StateDictMixin):
    """Strategy wrapping every model in ``DistributedDataParallel``."""

    device: str
    """Device this rank trains on."""

    local_rank: int = 0
    """Local rank used as the single CUDA device id; ignored on CPU."""

    sync_batchnorm: bool = True
    """Whether to convert ``BatchNorm`` layers to ``SyncBatchNorm`` before wrapping; a no-op on CPU."""

    def wrap(self, models: "OrderedDict[str, torch.nn.Module]") -> "OrderedDict[str, torch.nn.Module]":
        """Wrap every model in DDP. ``device_ids`` must be ``None`` on CPU, where passing one raises."""
        if self.sync_batchnorm:
            models = _convert_sync_batchnorm(models, self.device)
        device_ids = None if "cpu" in self.device else [self.local_rank]
        return OrderedDict(
            (n, torch.nn.parallel.DistributedDataParallel(m, device_ids=device_ids)) for n, m in models.items()
        )


def _compile_shard_pattern(pattern: str) -> "re.Pattern[str]":
    """Compile a shard_modules glob into a regex whose ``*``/``?`` stay within one path segment."""
    parts = []
    for char in pattern:
        if char == "*":
            parts.append("[^.]*")
        elif char == "?":
            parts.append("[^.]")
        else:
            parts.append(re.escape(char))
    return re.compile("".join(parts) + r"\Z")


def _matched_in_model(
    model: torch.nn.Module,
    patterns: Sequence[str],
) -> tuple[list[tuple[str, torch.nn.Module]], set[str]]:
    """Return *model*'s matching ``named_modules()`` entries and the patterns that hit at least one.

    Never raises on a pattern matching nothing: one model matching none of them is normal (a CycleGAN
    discriminator has no blocks). Only :func:`matched_shard_modules`, which sees every model, can tell
    a legitimate miss from a typo.
    """
    compiled = {p: _compile_shard_pattern(p) for p in patterns}
    entries: list[tuple[str, torch.nn.Module]] = []
    hits: set[str] = set()
    for path, submodule in model.named_modules():
        stripped = path.removeprefix("_orig_mod.")
        if not stripped or stripped == "_orig_mod":
            continue
        matching = {p for p, rx in compiled.items() if rx.match(stripped)}
        if matching:
            entries.append((path, submodule))
            hits |= matching
    return entries, hits


def matched_shard_modules(
    models: Mapping[str, torch.nn.Module],
    patterns: Sequence[str],
    *,
    option: str = "shard_modules",
) -> "OrderedDict[str, list[tuple[str, torch.nn.Module]]]":
    """Return, per model, the ``named_modules()`` entries whose path matches one of *patterns*.

    Patterns are globs whose ``*`` and ``?`` never cross a ``.``: ``backbone.block*`` matches
    ``backbone.block0`` but not its children (``backbone.block0.layer_norm``, ...). ``fnmatch``
    semantics, where ``*`` crosses ``.``, would silently match a block's whole subtree and shard
    every leaf as its own communication group — the opposite of one all-gather per block.

    Entries keep ``named_modules()`` (pre-order DFS) order, which the per-block wrap reverses to
    shard descendants before ancestors. A leading ``_orig_mod.`` is stripped before matching so the
    same patterns keep working on a root already wrapped by ``torch.compile``. *option* is the name
    of the strategy field the patterns came from, so the rejection below names the one to fix --
    ``parallel_modules`` compiles its globs through here too.

    Raises:
        ValueError: if a pattern matches no module in any of the models. A pattern matching nothing
            anywhere is a typo; matching nothing in *one* model is normal for multi-model learners
            (a CycleGAN discriminator has no blocks).
    """
    matched: OrderedDict[str, list[tuple[str, torch.nn.Module]]] = OrderedDict()
    unmatched = set(patterns)
    for name, model in models.items():
        matched[name], hits = _matched_in_model(model, patterns)
        unmatched -= hits
    if unmatched:
        available = [p for m in models.values() for p, _ in m.named_modules() if p][:10]
        raise ValueError(
            f"{option} pattern(s) {sorted(unmatched)} matched no module; available module paths include {available}."
        )
    return matched


def _check_tied_parameters(model: torch.nn.Module, paths: Sequence[str], option: str = "shard_modules") -> None:
    """Refuse to shard *model* when a tied parameter would land in two sharding groups.

    Each parameter belongs to the innermost matched module containing it, or to the root group when
    no matched path contains it. ``fully_shard`` replaces a group's parameters with its own sharded
    copies and checks nothing, so a tie split across two groups silently becomes two parameters that
    drift apart; ``parallelize_module`` does the same with the styles' own DTensors, and can even
    give the two ends different placements. A tie staying inside one group is untouched and fine.
    """
    groups: dict[int, tuple[str, str]] = {}
    for occurrence, parameter in model.named_parameters(remove_duplicate=False):
        group = max((p for p in paths if occurrence.startswith(f"{p}.")), key=len, default="")
        owner, first = groups.setdefault(id(parameter), (group, occurrence))
        if owner != group:
            raise RuntimeError(
                f"Tied parameter {first!r} and {occurrence!r} would be sharded into different "
                f"groups ({owner or '<root>'} and {group or '<root>'}); "
                f"{option} must keep tied parameters inside one group."
            )


def _device_mesh(device: str, **dims: int) -> "DeviceMesh":
    """Build a named device mesh over the process group's ranks, on *device*'s own device type.

    Without an explicit mesh, ``fully_shard`` follows the accelerator, which reports CUDA on
    CUDA-enabled builds even when the strategy trains on CPU -- the mesh must follow the strategy's
    device instead. Every dimension is named, so a two-dimensional mesh hands out its submeshes by
    axis (``mesh["dp"]``, ``mesh["tp"]``) and the keyword order is the mesh order.
    """
    device_type = "cpu" if "cpu" in device else device.split(":", maxsplit=1)[0]
    return init_device_mesh(device_type, tuple(dims.values()), mesh_dim_names=tuple(dims))


def _parallel_style(style: "str | ParallelStyle") -> "ParallelStyle":
    """Return the ``ParallelStyle`` a plan entry names, or *style* itself when it is not a name.

    The vocabulary covers the four shapes a transformer needs; anything else -- ``PrepareModuleInput``,
    a custom style, a ``ColwiseParallel`` with hand-picked layouts -- is written as an object pattern
    in the strategy pattern, which the CLI instantiates before the strategy sees it.

    Raises:
        ValueError: if *style* is a string the vocabulary does not have.
    """
    if not isinstance(style, str):
        return style
    if style == "column":
        return ColwiseParallel()
    if style == "row":
        return RowwiseParallel()
    if style == "sequence":
        return SequenceParallel()
    if style == "column_heads":
        return ColwiseParallel(use_local_output=False)
    raise ValueError(f"Unknown parallel style {style!r}. Available styles: {', '.join(PARALLEL_STYLES)}.")


def _parallelize_models(
    models: Mapping[str, torch.nn.Module],
    mesh: "DeviceMesh",
    parallel_modules: "Sequence[tuple[str, str | ParallelStyle]]",
) -> None:
    """Apply *parallel_modules* to every model in place, over the one-dimensional *mesh*.

    The globs are the ``shard_modules`` ones -- ``*`` and ``?`` never cross a ``.`` -- and go through
    the same machinery: a pattern matching nothing anywhere is a typo and is refused, and every model
    is checked for a tie split across two matched modules before any of them is parallelized. The
    first entry matching a path decides its style, as the Flax and Keras rule tables do.
    """
    matched = matched_shard_modules(models, [pattern for pattern, _ in parallel_modules], option="parallel_modules")
    for name, model in models.items():
        _check_tied_parameters(model, [path for path, _ in matched[name]], "parallel_modules")
    for model in models.values():
        plan: dict[str, ParallelStyle] = {}
        for pattern, style in parallel_modules:
            instance = _parallel_style(style)
            for path, _ in _matched_in_model(model, [pattern])[0]:
                plan.setdefault(path, instance)
        if plan:
            parallelize_module(model, mesh, plan)


@dataclass(kw_only=True)
class TensorParallelStrategy(_MultiRankMixin, _PreparationMixin, _StateDictMixin):
    """Strategy splitting the matched layers of every model across all ranks (tensor parallelism).

    One tensor-parallel group spans the whole world: each rank holds a shard of every matched layer
    and runs the *same* batch through it, so the run has a single data slice
    (:attr:`data_rank` 0 of :attr:`data_world_size` 1) and its loader must hand every rank identical
    items -- a ``DistributedSampler`` keyed on the global rank would give each shard a different
    batch and quietly train nonsense.

    Nothing is gated: DTensor inserts each layer's collective inside the operation that needs it, so
    there is no deferred bucket for :func:`sync_gate` to arm, and a parallelized module is a plain
    ``nn.Module`` neither of its branches fires on. ``BatchNorm`` is likewise left alone -- every rank
    already computes the statistics of the same batch, so there is nothing to synchronize.

    Requires torch >= 2.4. ``loss_parallel`` is out of scope: it constrains the
    loss to cross-entropy with a mean reduction, which the generated learners do not promise.
    """

    device: str
    """Device this rank trains on."""

    local_rank: int = 0
    """Local rank; the mesh is derived from the default process group."""

    parallel_modules: Sequence[tuple[str, Any]] = ()
    """Ordered (glob over ``named_modules()`` paths, style) pairs, e.g. ``[("*.wq", "column_heads")]``.
    A style is one of :data:`PARALLEL_STYLES` or a ``ParallelStyle`` instance written as an object
    pattern; the first entry matching a path wins."""

    _mesh: Any = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        """Fail loud when the installed torch has no tensor-parallel API, or the plan is empty.

        Raises:
            ImportError: if ``torch.distributed.tensor.parallel`` is missing.
            ValueError: if no ``parallel_modules`` entry was given, which would parallelize nothing.
        """
        super().__post_init__()
        if not _tp_imports.is_successful:
            raise ImportError(
                "TensorParallelStrategy requires torch>=2.4 for the DTensor tensor-parallel API; the "
                "installed torch does not provide torch.distributed.tensor.parallel.parallelize_module."
            )
        if not self.parallel_modules:
            raise ValueError(
                "TensorParallelStrategy needs a parallel_modules plan naming which submodules to split "
                "and how; without one it would run every rank on the whole model and the whole batch."
            )

    @property
    def data_rank(self) -> int:
        """0 on every rank: the ranks of a tensor-parallel group consume one and the same slice."""
        return 0

    @property
    def data_world_size(self) -> int:
        """One slice: the whole world is a single tensor-parallel group."""
        return 1

    def wrap(self, models: "OrderedDict[str, torch.nn.Module]") -> "OrderedDict[str, torch.nn.Module]":
        """Parallelize every model's matched submodules in place and return the same modules."""
        if self._mesh is None:
            self._mesh = _device_mesh(self.device, tp=torch.distributed.get_world_size())
        _parallelize_models(models, self._mesh, self.parallel_modules)
        return models


@dataclass(kw_only=True)
class FullyShardedDataParallelStrategy(_MultiRankMixin, _PreparationMixin, _StateDictMixin):
    """Strategy sharding every model in place with ``fully_shard`` (FSDP2).

    Each model is one communication group by default; ``shard_modules`` splits it into one group per
    matched submodule, so a block's parameters are all-gathered right before it runs and freed right
    after instead of the whole model being resident for the whole forward.

    Requires torch >= 2.6. fp16 learners built under this strategy use the plain
    ``torch.amp.GradScaler``: since torch 2.5 the DTensor dispatcher all-reduces ``found_inf``
    across ranks inside ``unscale_``, so no sharded scaler class is needed.

    Environment initialization is identical to DDP's — one default process group serves both;
    the FSDP2-specific device mesh is derived from it lazily at wrap time.
    """

    device: str
    """Device this rank trains on."""

    local_rank: int = 0
    """Local rank; the device mesh is derived from the default process group."""

    reshard_after_forward: bool = True
    """Whether to reshard parameters after forward, trading memory for an extra all-gather."""

    mp_policy: dict[str, str] | None = None
    """Mixed precision policy dtypes by ``MixedPrecisionPolicy`` field name, e.g. ``{"param_dtype": "bfloat16"}``."""

    shard_modules: list[str] | None = None
    """Glob patterns over ``named_modules()`` paths to shard as their own communication groups,
    e.g. ``["backbone.block*"]``; ``*`` and ``?`` never cross a ``.``. ``None`` shards each model
    as a single group."""

    sync_batchnorm: bool = True
    """Whether to convert ``BatchNorm`` layers to ``SyncBatchNorm`` before sharding; a no-op on CPU."""

    _mesh: Any = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        """Fail loud when the installed torch has no stable ``fully_shard``."""
        super().__post_init__()
        if not _fsdp_imports.is_successful:
            raise ImportError(
                "FullyShardedDataParallelStrategy requires torch>=2.6 for the stable fully_shard "
                "(FSDP2) API; the installed torch does not provide torch.distributed.fsdp.fully_shard."
            )

    def wrap(
        self, models: OrderedDict[str, torch.nn.Module], *, shadows: frozenset[str] = frozenset()
    ) -> OrderedDict[str, torch.nn.Module]:
        """Shard every model in place with ``fully_shard`` and return the same (now sharded) modules.

        With ``shard_modules`` set, the matched submodules are sharded first and the root last: the
        root's managed-module walk stops at children that are already ``FSDPModule``s, so the root
        group ends up holding exactly the parameters no matched submodule claimed.

        The ``SyncBatchNorm`` conversion runs before everything else, so the patterns match — and
        ``fully_shard`` shards — the converted tree rather than modules about to be replaced.
        """
        if self.sync_batchnorm:
            models = _convert_sync_batchnorm(models, self.device)
        if self._mesh is None:
            self._mesh = _device_mesh(self.device, dp=torch.distributed.get_world_size())
        return self._shard(models, shadows)

    def _shard(
        self, models: OrderedDict[str, torch.nn.Module], shadows: frozenset[str]
    ) -> "OrderedDict[str, torch.nn.Module]":
        """Shard *models* over ``self._mesh``: the matched submodules first, then every root.

        Split out of :meth:`wrap` so the combination with tensor parallelism can put its own two
        steps -- a two-dimensional mesh and ``parallelize_module`` -- in front of exactly this.
        """
        kwargs: dict[str, Any] = {"reshard_after_forward": self.reshard_after_forward, "mesh": self._mesh}
        if self.mp_policy:
            dtypes: dict[str, Any] = {k: _DTYPES[v] for k, v in self.mp_policy.items()}
            kwargs["mp_policy"] = MixedPrecisionPolicy(**dtypes)
        if self.shard_modules:
            matched = matched_shard_modules(models, self.shard_modules)
            for name, model in models.items():
                _check_tied_parameters(model, [path for path, _ in matched[name]])
        for name, model in models.items():
            kwargs["reshard_after_forward"] = name in shadows or self.reshard_after_forward
            if self.shard_modules:
                for _, submodule in reversed(matched[name]):
                    fully_shard(submodule, **kwargs)
            fully_shard(model, **kwargs)
        return OrderedDict(models)

    @overload
    def compile(self, module: _ModuleT, compile_kw: Mapping[str, Any] | None) -> _ModuleT: ...

    @overload
    def compile(self, module: Callable[_P, _R], compile_kw: Mapping[str, Any] | None) -> Callable[_P, _R]: ...

    def compile(self, module: Callable[_P, _R], compile_kw: Mapping[str, Any] | None) -> Callable[_P, _R]:
        """Compile the submodules the shard globs name, so compile units follow the shard boundaries.

        Named, not yet sharded: compile runs before wrap, so this walks the plain modules
        the patterns match and :meth:`wrap` shards exactly those afterwards.

        Compiling the root instead would bury the per-block all-gather/reduce-scatter hooks inside one
        graph. A module none of the patterns match keeps the default root compile: matching
        nothing in one model is normal for a multi-model learner, unlike matching nothing anywhere,
        which :func:`matched_shard_modules` rejects at wrap time.
        """
        if compile_kw is None or not self.shard_modules or not isinstance(module, torch.nn.Module):
            return super().compile(module, compile_kw)
        matched, _ = _matched_in_model(module, self.shard_modules)
        if not matched:
            return super().compile(module, compile_kw)
        for _, submodule in matched:
            submodule.compile(**compile_kw)
        return module

    def _require_pairing_or_warn(self, action: str) -> None:
        raise ValueError(
            f"{action.capitalize()} optimizer state under FSDP2 requires the learner to expose an "
            "optimizer_models pairing (optimizer name -> model names): sharded optimizer state can "
            "only be resolved through parameter FQNs."
        )

    def _dcp_handles(self, optimizer: object, action: str) -> TypeGuard[torch.optim.Optimizer]:
        if not isinstance(optimizer, torch.optim.Optimizer):
            raise ValueError(
                f"{action.capitalize()} optimizer state under FSDP2 requires torch.optim.Optimizer "
                f"instances, got {type(optimizer).__name__}: an optimizer proxy's own state dict "
                "would hold unsharded DTensor fragments that no single artifact can represent."
            )
        return True


@dataclass(kw_only=True)
class FullyShardedTensorParallelStrategy(FullyShardedDataParallelStrategy):
    """Strategy combining FSDP2 and tensor parallelism on a two-dimensional ``(dp, tp)`` mesh.

    The ranks are laid out row-major, so rank ``r`` is tensor-parallel shard
    ``r % tensor_parallel_size`` of data replica ``r // tensor_parallel_size``: the ranks of one
    tensor-parallel group are adjacent and share :attr:`data_rank`, which is what the loader and the
    seed derivation must follow.

    ``parallelize_module`` runs first and ``fully_shard`` wraps its result on the data submesh --
    torchtitan's order. Reversing it hands the tensor-parallel styles the ``fully_shard`` parameters
    instead of the module's own, and the sharded model is then not the one the plan describes.
    :func:`sync_gate` keeps working unchanged: ``fully_shard`` still runs on the model root, so the
    root is an ``FSDPModule`` whose reduce-scatter -- over the data axis alone -- the gate arms.
    """

    tensor_parallel_size: int = 1
    """How many ranks one tensor-parallel group spans; the world size divided by it is the data axis."""

    parallel_modules: Sequence[tuple[str, Any]] = ()
    """The tensor-parallel plan, in :class:`TensorParallelStrategy`'s form."""

    _tp_mesh: Any = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        """Fail loud when FSDP2 or the tensor-parallel API is missing, or the plan or degree is unusable.

        Raises:
            ImportError: if either API is unavailable in the installed torch.
            ValueError: if no ``parallel_modules`` entry was given, or the degree is not a usable one.
        """
        super().__post_init__()
        if not _tp_imports.is_successful:
            raise ImportError(
                "FullyShardedTensorParallelStrategy requires torch>=2.4 for the DTensor tensor-parallel "
                "API; the installed torch does not provide "
                "torch.distributed.tensor.parallel.parallelize_module."
            )
        if not self.parallel_modules:
            raise ValueError(
                "FullyShardedTensorParallelStrategy needs a parallel_modules plan naming which submodules "
                "to split and how; without one, select FullyShardedDataParallelStrategy instead."
            )
        self._check_degree()

    def _check_degree(self) -> None:
        """Refuse a tensor-parallel degree no ``(dp, tp)`` mesh can express.

        Runs at construction and again at wrap. Construction is where it matters: the CLI builds the
        strategy inside an already-initialized process group and reads :attr:`data_rank` immediately
        after, which divides by the degree -- a zero would surface as a bare ``ZeroDivisionError``
        from the seeding line and a negative one would publish a negative world size. A strategy
        built before the group can only be checked against a world size at wrap.

        Raises:
            ValueError: if the degree is below 1, or does not divide the world size.
        """
        if self.tensor_parallel_size < 1:
            raise ValueError(
                f"tensor_parallel_size must be at least 1, got {self.tensor_parallel_size}: it is how many "
                "ranks one tensor-parallel group spans, and the world size divided by it is the data axis."
            )
        if not torch.distributed.is_initialized():
            return
        world_size = torch.distributed.get_world_size()
        if world_size % self.tensor_parallel_size:
            raise ValueError(
                f"A tensor_parallel_size of {self.tensor_parallel_size} does not divide the world size "
                f"{world_size}: the (dp, tp) mesh needs every rank in exactly one group of each axis."
            )

    @property
    def data_rank(self) -> int:
        """The data-axis coordinate: every rank of one tensor-parallel group reports the same one."""
        return super().data_rank // self.tensor_parallel_size

    @property
    def data_world_size(self) -> int:
        """The size of the data axis: the world size divided by the tensor-parallel degree."""
        return super().data_world_size // self.tensor_parallel_size

    def wrap(
        self, models: OrderedDict[str, torch.nn.Module], *, shadows: frozenset[str] = frozenset()
    ) -> OrderedDict[str, torch.nn.Module]:
        """Parallelize the matched submodules on the model axis, then shard on the data axis.

        Raises:
            ValueError: if the tensor-parallel degree does not divide the world size, which no mesh
                can express and which would otherwise leave ranks out of the run.
        """
        if self.sync_batchnorm:
            models = _convert_sync_batchnorm(models, self.device)
        if self._mesh is None:
            self._check_degree()
            world_size = torch.distributed.get_world_size()
            mesh = _device_mesh(self.device, dp=world_size // self.tensor_parallel_size, tp=self.tensor_parallel_size)
            self._tp_mesh, self._mesh = mesh["tp"], mesh["dp"]
        _parallelize_models(models, self._tp_mesh, self.parallel_modules)
        return self._shard(models, shadows)


__all__ = [
    "PARALLEL_STYLES",
    "DistributedDataParallelStrategy",
    "DistributedStrategy",
    "FullyShardedDataParallelStrategy",
    "FullyShardedTensorParallelStrategy",
    "SingleDeviceStrategy",
    "TensorParallelStrategy",
    "barrier",
    "clip_gradients",
    "initial_distributed_env",
    "matched_shard_modules",
    "primary",
    "split_mixed_param_groups",
    "sync_gate",
]
