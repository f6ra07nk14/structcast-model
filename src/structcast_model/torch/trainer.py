"""Trainer for PyTorch models."""

from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, contextmanager, nullcontext
from dataclasses import dataclass, field
from logging import getLogger
from typing import TYPE_CHECKING, Any, TypeVar, cast

from pydantic import TypeAdapter, ValidationError
from torch.nn.modules.batchnorm import _BatchNorm

from structcast_model import checkpoints
from structcast_model.base_trainer import BaseInfo, BaseTrainer, BestCriterion, Learner
from structcast_model.builders.schema import TensorSpec, TensorSpecTree
from structcast_model.loggers.base import Logger
from structcast_model.torch.checkpoints import load_checkpoint, save_checkpoint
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


@contextmanager
def _batch_norm_out_of_training(model: torch.nn.Module) -> Iterator[None]:
    """Clear the training flag of every BatchNorm layer in *model*, and give each its own value back on exit.

    Their training forward cannot run on meta: `SyncBatchNorm` rejects non-GPU input once a process group exists,
    and `BatchNorm(momentum=None)` reads its step counter. Only their own flags are cleared, neither those of their
    children nor the rest of the model's, because a training-only branch must still run for its lazy layers to get
    their shapes.
    """
    flags = [(m, m.training) for m in model.modules() if isinstance(m, _BatchNorm)]
    for layer, _ in flags:
        layer.training = False
    try:
        yield
    finally:
        for layer, training in flags:
            layer.training = training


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
            batch_norm = _batch_norm_out_of_training(raw) if device_type == "meta" else nullcontext()
            with batch_norm, autocast_inputs(inputs, device_type):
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


@dataclass(kw_only=True, slots=True)
class TrainingStateSaver:
    """Publish one set of inference weights and its matching resume data per epoch."""

    logger: Logger
    strategy: DistributedStrategy
    bests: Sequence[TorchBestCriterion] = ()
    dcp: bool | None = None

    def on_epoch_end(self, info: BaseInfo[torch.nn.Module]) -> None:
        """Publish the completed epoch using the selected checkpoint format."""
        sharded = (
            self.dcp
            if self.dcp is not None
            else isinstance(self.strategy, (FullyShardedDataParallelStrategy, TensorParallelStrategy))
        )
        with checkpoints.saving(
            self.logger, self.bests, storage="dcp" if sharded else "pt", strategy=self.strategy
        ) as path:
            save_checkpoint(path, cast("TorchTrainer", info), self.strategy, sharded=sharded)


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
    """Restore a freshly constructed learner on all ranks and return the next epoch.

    Each rank starts a new accumulation window. Use fresh FSDP modules so that no
    unsynchronized gradients from an earlier backward survive in the process.
    """
    with checkpoints.loading(logger, resume, bests, formats=("pt", "dcp"), strategy=strategy) as (path, storage):
        meta = load_checkpoint(path, storage == "dcp", strategy, models, learner)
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
