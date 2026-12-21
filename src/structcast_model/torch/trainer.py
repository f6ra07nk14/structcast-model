"""Trainer for PyTorch models."""

from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass, field
from logging import getLogger
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeVar, cast

from pydantic import TypeAdapter, ValidationError
import torch.distributed.checkpoint as dcp
from torch.distributed.fsdp import FSDPModule
from torch.distributed.tensor import DTensor

from structcast_model import checkpoints
from structcast_model.base_trainer import BaseInfo, BaseTrainer, BestCriterion, Learner
from structcast_model.builders.schema import TensorSpec, TensorSpecTree
from structcast_model.loggers.base import Logger
from structcast_model.torch.distributed import (
    DistributedStrategy,
    FullyShardedDataParallelStrategy,
    TensorParallelStrategy,
    initial_distributed_env,
)
from structcast_model.torch.layers.criteria_tracker import CriteriaTracker
from structcast_model.torch.types import Tensor
from structcast_model.torch.utils import get_torch_device, get_torch_device_type
from structcast_model.utils.base import resolve_input_shapes, resolve_tensor_initializer
import torch

_logger = getLogger(__name__)

DTYPES = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "int32": torch.int32,
    "int64": torch.int64,
}

T = TypeVar("T")


def create_torch_inputs(shape: Any, *, batch_size: int = 1) -> Any:
    """Create dummy inputs based on the provided shape.

    Args:
        shape (Any): The shape of the inputs to create. This can be a tensor specification,
            which is a tuple of integers or a mapping with the `_SHAPE_` key,
            a dictionary of shapes, or a list/tuple of shapes.
        batch_size (int): The batch size to use for the inputs.
            This will be prepended to the shape of every tensor specification.

    Returns:
        Any: A tensor, a dictionary of tensors or a list of tensors. Meta inputs use float32
            for shape inference when the requested dtype would require autocast.

    Raises:
        ValueError: If the shape is neither a tensor specification nor a dictionary or list nesting more of them.
    """
    try:
        node: TensorSpecTree = TypeAdapter(TensorSpecTree).validate_python(shape)
    except ValidationError:
        raise ValueError(f"Invalid tensor shape: {shape}") from None
    if isinstance(node, TensorSpec):
        initializer = resolve_tensor_initializer(
            node.INIT,
            node.DTYPE,
            float_default=torch.rand,
            int_default=torch.zeros,
        )
        dtype = DTYPES[node.DTYPE]
        if torch.get_default_device().type == "meta" and dtype in (torch.float16, torch.bfloat16):
            dtype = torch.float32
        return initializer((batch_size, *node.SHAPE), dtype=dtype)
    if isinstance(node, Mapping):
        return {k: create_torch_inputs(v, batch_size=batch_size) for k, v in node.items()}
    return [create_torch_inputs(v, batch_size=batch_size) for v in node]


def _low_precision_dtype(inputs: Any) -> Any:
    """Return the first `float16` or `bfloat16` element type found in the inputs, or `None` if there is none."""
    if isinstance(inputs, torch.Tensor):
        return inputs.dtype if inputs.dtype in (torch.float16, torch.bfloat16) else None
    if isinstance(inputs, Mapping):
        inputs = inputs.values()
    elif not isinstance(inputs, (list, tuple)):
        return None
    return next((dtype for value in inputs if (dtype := _low_precision_dtype(value)) is not None), None)


def autocast_inputs(inputs: Any, device_type: str) -> AbstractContextManager[Any]:
    """Get the autocast context to run a model on the given dummy inputs in.

    Tensor specifications declare `bfloat16` by default while model parameters are created as `float32`,
    so running a model on the dummy inputs directly would fail on mismatched element types.
    Autocast resolves this the same way mixed precision training does.

    Args:
        inputs (Any): The dummy inputs, which can be a tensor, a dictionary of tensors, or a list of tensors.
        device_type (str): The device type to autocast on, e.g. "cpu" or "cuda".

    Returns:
        AbstractContextManager[Any]: An autocast context for the element type of the inputs,
            or a null context when the inputs contain no low precision floating point tensor.
    """
    dtype = _low_precision_dtype(inputs)
    return nullcontext() if dtype is None else torch.autocast(device_type, dtype=dtype)


def initial_model(model: Any, shapes: dict[str, Any] | None = None) -> tuple[Any, Any]:
    """Initialize the model by creating dummy inputs based on the provided shapes and running a forward pass.

    Args:
        model (Any): The model to initialize. Can be any nested structure containing PyTorch modules.
        shapes (dict[str, Any] | None): A dictionary mapping module names to their input shapes.
            If empty or None, the shapes declared by the model itself are used, and the model
            will not be initialized with dummy inputs when it declares none either.

    Returns:
        A tuple containing the inputs created based on the shapes,
            and the outputs forwarded through the model using the dummy inputs.
    """
    shapes = resolve_input_shapes(model, shapes)
    inputs = None if shapes is None else create_torch_inputs(shapes)
    device_type = torch.get_default_device().type

    def _init(raw: Any) -> Any:
        if isinstance(raw, torch.nn.Module):
            if inputs is None:
                return None
            with autocast_inputs(inputs, device_type):
                return raw(**inputs)
        if isinstance(raw, Mapping):
            res = {k: _init(v) for k, v in raw.items()}
            return res if (cls := type(raw)) is dict else cls(**res)
        if isinstance(raw, (list, tuple)):
            return type(raw)(_init(v) for v in raw)
        return raw

    return inputs, _init(model)


@dataclass(kw_only=True, slots=True)
class TorchTracker:
    """A tracker for PyTorch models."""

    tracker: CriteriaTracker
    """The tracker to use for tracking the criteria."""

    distributed: bool = field(default_factory=torch.distributed.is_initialized)
    """Whether the tracker is being used in a distributed training environment."""

    def on_training_begin(self, info: BaseInfo) -> None:
        """Reset the tracker so an epoch's training averages start empty."""
        self.tracker.reset()

    def on_validation_begin(self, info: BaseInfo) -> None:
        """Reset the tracker so validation averages do not carry training values."""
        self.tracker.reset()

    def __call__(self, **criteria: Tensor) -> dict[str, float]:
        """Log the criteria and return the average values."""
        res: dict[str, Tensor] = self.tracker(criteria)
        if self.distributed:
            for key, tensor in res.items():
                new_tensor = tensor.clone()
                torch.distributed.all_reduce(new_tensor, op=torch.distributed.ReduceOp.AVG)
                res[key] = new_tensor
        return {k: v.item() for k, v in res.items()}

    @classmethod
    def from_criteria(
        cls,
        outputs: list[str],
        compile_fn: Callable[[torch.nn.Module], torch.nn.Module] | None = None,
        distributed: bool | None = None,
    ) -> "TorchTracker":
        """Create a tracker from the given loss and metric modules.

        Args:
            outputs (list[str]): The names of the outputs to track from the loss and metric modules.
            compile_fn (Callable[[torch.nn.Module], torch.nn.Module] | None):
                An optional function to compile the loss and metric modules.
            distributed (bool | None): Whether the tracker will be used in a distributed training environment.

        Returns:
            A TorchTracker instance with the specified loss and metric trackers.
        """
        tracker = CriteriaTracker(outputs)
        if compile_fn is not None:
            tracker = cast("CriteriaTracker", compile_fn(tracker))
        if distributed is None:
            distributed = torch.distributed.is_initialized()
        return cls(tracker=tracker, distributed=distributed)


@dataclass(kw_only=True)
class TorchTrainer(BaseTrainer[torch.nn.Module]):
    """Trainer for PyTorch models."""

    device: str
    """Device to run the model on, e.g., 'cuda' or 'cpu'."""

    def sync(self) -> None:
        """Synchronize the device if it is a CUDA device."""
        if "cuda" in self.device:
            torch.cuda.synchronize()


@dataclass(kw_only=True, slots=True)
class TorchBestCriterion(BestCriterion[torch.nn.Module]):
    """Track the best training or validation criterion for Torch models."""


def _inference_models(models: Mapping[str, torch.nn.Module]) -> dict[str, torch.nn.Module]:
    """Store averaged weights under the same keys as an unwrapped inference model."""
    return {
        name: model.module if isinstance(model, torch.optim.swa_utils.AveragedModel) else model
        for name, model in models.items()
    }


def _gradient_parameters(models: Mapping[str, torch.nn.Module]) -> Iterator[tuple[str, torch.Tensor]]:
    """Expose deferred gradients one FSDP group at a time, visiting inner groups first."""
    for name, model in models.items():
        if isinstance(model, torch.optim.swa_utils.AveragedModel):
            continue
        seen: set[str] = set()
        for prefix, group in reversed(list(model.named_modules())):
            if prefix and not isinstance(group, FSDPModule):
                continue
            if isinstance(group, FSDPModule):
                group.unshard()
            try:
                for key, param in group.named_parameters(prefix=prefix):
                    if key not in seen:
                        seen.add(key)
                        yield f"{name}.{key}", param
            finally:
                if isinstance(group, FSDPModule):
                    group.reshard()


def _gradient_layout(strategy: DistributedStrategy) -> tuple[str, int, int]:
    """Pending gradients are local to the data slice and tensor partition of each rank."""
    world = torch.distributed.get_world_size() if torch.distributed.is_initialized() else 1
    return type(strategy).__name__, world, strategy.data_world_size


def _gradient_io(path: Path, gradients: dict[str, Any] | None = None) -> dict[str, Any]:
    """Read or write the local rank's gradients and report I/O failures before the next collective."""
    distributed = torch.distributed.is_initialized()
    rank = torch.distributed.get_rank() if distributed else 0
    file = path / f"gradients-{rank}.pt"
    error = None
    try:
        if gradients is None:
            gradients = torch.load(file, map_location="cpu", weights_only=True)
        else:
            torch.save(gradients, file)
    except Exception as exc:
        if not distributed:
            raise
        error = f"Pending gradients for rank {rank}: {exc}"
    if distributed:
        errors: list[str | None] = [None] * torch.distributed.get_world_size()
        torch.distributed.all_gather_object(errors, error)
        if any(errors):
            raise RuntimeError("; ".join(e for e in errors if e))
    return gradients or {}


def _save_gradients(
    path: Path, strategy: DistributedStrategy, models: Mapping[str, torch.nn.Module], state: dict[str, Any]
) -> None:
    """Save each rank's deferred gradients without reducing them or changing the next backward."""
    state["gradient_layout"] = _gradient_layout(strategy)
    policy = getattr(strategy, "mp_policy", None) or {}
    reduction = getattr(torch, policy["reduce_dtype"]) if policy.get("reduce_dtype") else None
    gradients = {}
    for key, param in _gradient_parameters(models):
        grad = param.grad
        if grad is not None:
            tensor = grad.to_local() if isinstance(grad, DTensor) else grad
            gradients[key] = (tensor.cpu(), str(getattr(grad, "placements", None)))
        elif reduction and reduction != param.dtype:
            state["hidden_gradients"] = True
    if state.get("hidden_gradients"):
        _logger.warning("FSDP reduction dtype can hide pending gradients. This checkpoint cannot resume.")
    _gradient_io(path, gradients)


def _restore_gradients(gradients: dict[str, Any], models: Mapping[str, torch.nn.Module]) -> None:
    """Reattach unsynchronized gradients before the next accumulation microbatch."""
    for key, param in _gradient_parameters(models):
        if key not in gradients:
            continue
        gradient, placement = gradients.pop(key)
        if placement != str(getattr(param, "placements", None)):
            raise ValueError(f"Pending gradient layout changed for {key}.")
        gradient = gradient.to(param.device)
        if isinstance(param, DTensor):
            gradient = DTensor.from_local(
                gradient, param.device_mesh, param.placements, shape=param.shape, stride=param.stride()
            )
        param.grad = gradient
    if gradients:
        raise ValueError(f"Missing parameters for pending gradients: {list(gradients)}")


@dataclass(kw_only=True, slots=True)
class TrainingStateSaver:
    """Publish one set of inference weights and its matching resume data per epoch."""

    logger: Logger
    strategy: DistributedStrategy
    bests: Sequence[TorchBestCriterion] = ()
    dcp: bool | None = None

    def on_epoch_end(self, info: BaseInfo[torch.nn.Module]) -> None:
        """Gather full tensors or save shards collectively on the node's shared filesystem.

        DCP initializes empty Adam state with a synthetic step. Keep uninitialized optimizers
        separate before the first update to preserve their bias correction.
        """
        learner = cast("TorchTrainer", info).learner
        distributed = torch.distributed.is_initialized()
        sharded = (
            self.dcp
            if self.dcp is not None
            else isinstance(self.strategy, (FullyShardedDataParallelStrategy, TensorParallelStrategy))
        )
        models = dict(info.models)
        pending = bool(info.step and not getattr(learner, "has_updated", True))
        cold = {
            n: opt.state_dict()
            for n, opt in learner.optimizers.items()
            if pending and not info.update and not getattr(opt, "state", None)
        }
        optimizers = {n: opt for n, opt in learner.optimizers.items() if n not in cold}
        states = self.strategy.state_dict(
            _inference_models(models), optimizers, learner.optimizer_models, sharded=sharded
        )
        states["uninitialized"] = cold
        weights = states.pop("models")
        states["n_averaged"] = {
            name: int(m.n_averaged) for name, m in models.items() if isinstance(m, torch.optim.swa_utils.AveragedModel)
        }
        states["grad_scalers"] = {n: s.state_dict() for n, s in getattr(learner, "grad_scalers", {}).items()}
        states["meta"] = {"epoch": info.epoch, "step": info.step, "update": info.update}
        with checkpoints.saving(
            self.logger, self.bests, storage="dcp" if sharded else "pt", distributed=distributed
        ) as path:
            if pending:
                _save_gradients(path, self.strategy, models, states)
            if sharded:
                dcp.save(weights, checkpoint_id=path / "weights")
                dcp.save(states.pop("optimizers"), checkpoint_id=path / "resume")
                checkpoints.primary(distributed, lambda: torch.save(states, path / "resume" / "trainer.pt"))
            else:
                checkpoints.primary(distributed, lambda: torch.save(weights, path / "weights.pt"))
                checkpoints.primary(distributed, lambda: torch.save(states, path / "resume.pt"))


def _read_checkpoint(
    path: Path,
    sharded: bool,
    strategy: DistributedStrategy,
    models: Mapping[str, torch.nn.Module],
    learner: Learner[torch.nn.Module],
) -> dict[str, Any]:
    """Read full files by memory mapping them on each rank, or load DCP into the current layout."""
    weights = _inference_models(models)
    source = path / "resume" / "trainer.pt" if sharded else path / "resume.pt"
    state = torch.load(source, map_location="cpu", weights_only=True, mmap=True)
    if state.get("hidden_gradients"):
        raise ValueError("This checkpoint lacks pending FSDP gradients. Resume at an update boundary.")
    if "gradient_layout" in state and state["gradient_layout"] != _gradient_layout(strategy):
        raise ValueError("Pending gradients require the original distributed layout.")
    gradients = _gradient_io(path) if "gradient_layout" in state else None
    cold = state.get("uninitialized", {})
    optimizers = {n: opt for n, opt in learner.optimizers.items() if n not in cold}
    if sharded:
        target = strategy.state_dict(weights, optimizers, learner.optimizer_models, sharded=True)
        dcp.load(target["models"], checkpoint_id=path / "weights")
        dcp.load(target["optimizers"], checkpoint_id=path / "resume")
        state.update(models=target["models"], optimizers=target["optimizers"])
    else:
        state["models"] = torch.load(path / "weights.pt", mmap=True, map_location="cpu", weights_only=True)
    strategy.load_state_dict(weights, optimizers, learner.optimizer_models, state, shared=True, sharded=sharded)
    for name, saved in cold.items():
        learner.optimizers[name].load_state_dict(saved)
    if gradients is not None:
        _restore_gradients(gradients, models)
    for name, model in models.items():
        if isinstance(model, torch.optim.swa_utils.AveragedModel):
            model.n_averaged.fill_(state["n_averaged"][name])
    return state


def restore_training_state(
    *,
    resume: str,
    strategy: DistributedStrategy,
    models: Mapping[str, torch.nn.Module],
    learner: Learner[torch.nn.Module],
    start_epoch: int,
    logger: Logger,
    is_main: bool = True,
    bests: Sequence[TorchBestCriterion] = (),
) -> int:
    """Download a completed checkpoint once, restore all ranks and return the next epoch."""
    with checkpoints.loading(
        logger, resume, bests, formats=("pt", "dcp"), distributed=torch.distributed.is_initialized()
    ) as (path, storage):
        state = _read_checkpoint(path, storage == "dcp", strategy, models, learner)
    for scaler_name, scaler in getattr(learner, "grad_scalers", {}).items():
        if state.get("grad_scalers", {}).get(scaler_name):
            scaler.load_state_dict(state["grad_scalers"][scaler_name])
    meta = state["meta"]
    learner.restore_counters(int(meta["step"]), int(meta["update"]))
    resumed_epoch = int(meta["epoch"]) + 1
    if start_epoch != 1 and is_main:
        _logger.info("Ignoring --start-epoch %s: the resumed state continues at epoch %s.", start_epoch, resumed_epoch)
    return resumed_epoch


__all__ = [
    "CriteriaTracker",
    "TorchBestCriterion",
    "TorchTracker",
    "TorchTrainer",
    "TrainingStateSaver",
    "autocast_inputs",
    "create_torch_inputs",
    "get_torch_device",
    "get_torch_device_type",
    "initial_distributed_env",
    "initial_model",
    "resolve_input_shapes",
    "restore_training_state",
]


if not TYPE_CHECKING:
    import sys

    from structcast.utils.lazy_import import LazySelectedImporter

    sys.modules[__name__] = LazySelectedImporter(__name__, globals())
