"""Trainer helpers for Flax models."""

from collections import deque
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import closing
from dataclasses import dataclass, field
from logging import getLogger
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, cast

import jax
import jax.numpy as jnp
from jax.typing import DTypeLike
import numpy as np
import orbax.checkpoint as ocp
from pydantic import TypeAdapter, ValidationError

from flax import nnx
from structcast_model.base_trainer import (
    EVENTS,
    BaseInfo,
    BaseTrainer,
    BestCriterion,
    DatasetLike,
    Learner,
    get_dataset,
    get_dataset_size,
)
from structcast_model.builders.schema import TensorSpec, TensorSpecTree
from structcast_model.checkpoints import loading, saving
from structcast_model.flax.distributed import FlaxDistributedStrategy
from structcast_model.loggers.base import Logger
from structcast_model.loggers.state_backends import load_checkpoint, save_checkpoint
from structcast_model.utils.base import resolve_input_shapes, resolve_tensor_initializer

_logger = getLogger(__name__)

DTYPES = {
    "float32": jax.numpy.float32,
    "float16": jax.numpy.float16,
    "bfloat16": jax.numpy.bfloat16,
    "int32": jax.numpy.int32,
    "int64": jax.numpy.int64,
}
"""JAX element types of the supported tensor element types.

`int64` is truncated to `int32` unless JAX is configured with `jax_enable_x64`.
"""


def random_array(size: tuple[int, ...], *, dtype: DTypeLike) -> jax.Array:
    """Create a uniformly distributed random JAX array, the default initializer for floating point types.

    `jax.random` cannot be used as an initializer directly, since it requires an explicit key.

    Args:
        size (tuple[int, ...]): The size of the array, including the batch dimension.
        dtype (DTypeLike): The element type of the array.

    Returns:
        jax.Array: The created array.
    """
    return jax.numpy.array(np.random.random(size), dtype=dtype)


def create_jax_inputs(shape: Any, *, batch_size: int = 1) -> Any:
    """Create dummy JAX inputs based on the provided shape.

    Args:
        shape (Any): The shape of the inputs to create. This can be a tensor specification,
            which is a tuple of integers or a mapping with the `_SHAPE_` key,
            a dictionary of shapes, or a list of shapes.
        batch_size (int): The batch size to use for the inputs.
            This will be prepended to the shape of every tensor specification.

    Returns:
        Any: The created inputs, which can be a JAX array, a dictionary of arrays, or a list of arrays.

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
            float_default=random_array,
            int_default=jax.numpy.zeros,
        )
        return initializer((batch_size, *node.SHAPE), dtype=DTYPES[node.DTYPE])
    if isinstance(node, Mapping):
        return {key: create_jax_inputs(value, batch_size=batch_size) for key, value in node.items()}
    return [create_jax_inputs(value, batch_size=batch_size) for value in node]


class _BatchSharder(Protocol):
    """What :class:`ShardedDataset` needs of a strategy: placing one batch, as `FlaxDistributedStrategy` does."""

    def shard_batch(self, batch: dict[str, Any]) -> dict[str, Any]:
        """Return *batch* placed on the devices."""


@dataclass(frozen=True)
class ShardedDataset:
    """A dataset whose batches are placed across the strategy's mesh as they are read.

    Built once per run and handed to the data provider, whose properties must return the same object
    on every read. Counting an epoch goes to the wrapped dataset, so it places nothing. The queue
    keeps two batches in flight by default, matching Flax's GPU prefetch recommendation: JAX's
    asynchronous placement can then overlap the next transfer with the current step.
    """

    dataset: DatasetLike | Callable[[], DatasetLike]
    """The dataset producing the batches."""

    strategy: _BatchSharder
    """The strategy whose mesh the batches are placed on."""

    prefetch_size: int = 2
    """Number of batches kept in the device placement buffer."""

    def __iter__(self) -> Iterator[dict[str, Any]]:
        """Yield every batch of one epoch, placed on the mesh and prefetched ahead."""
        batches = iter(get_dataset(self.dataset))
        pending: deque[dict[str, Any]] = deque()
        for _ in range(self.prefetch_size):
            try:
                pending.append(self.strategy.shard_batch(next(batches)))
            except StopIteration:
                break
        while pending:
            yield pending.popleft()
            try:
                pending.append(self.strategy.shard_batch(next(batches)))
            except StopIteration:
                pass

    def __len__(self) -> int:
        """Return the number of batches in one epoch."""
        return get_dataset_size(self.dataset)

    def __post_init__(self) -> None:
        """Take over the wrapped dataset's event methods, so the trainer still routes them to it.

        Copied onto the instance rather than forwarded from `__getattr__`: the trainer selects the
        participants of an event with `isinstance` against a protocol, and a protocol check looks its
        attributes up statically, which never reaches a `__getattr__`.
        """
        if self.prefetch_size < 1:
            raise ValueError(f"prefetch_size must be at least 1, got {self.prefetch_size}")
        for event in EVENTS:
            method = getattr(self.dataset, event, None)
            if method is not None:
                object.__setattr__(self, event, method)


@dataclass(kw_only=True, slots=True)
class FlaxTracker:
    """Running mean of the criteria of one training or validation split.

    The device-side sums are plain JAX arrays, so accumulating a step costs one asynchronous add.
    The means come back as Python floats, not arrays: `BaseTrainer.tracker` is typed
    `Callable[..., dict[str, float]]` and everything downstream -- the epoch history, the
    `BestCriterion` comparison against a float infinity, and the loggers' `log_metric(value: float)`
    -- consumes that contract, as the torch tracker's `.item()` does. The host read is a single
    `jax.device_get` over all criteria at once, and it lands inside the region `BaseTrainer.train`
    times, where the torch loop blocks on `torch.cuda.synchronize()` for the same reason.

    Unlike the torch tracker there is no all-reduce: this project runs JAX in one process, and GSPMD
    under `nnx.jit` makes a criterion computed from a sharded batch already the global value.

    Example:
        >>> import jax.numpy as jnp
        >>> from structcast_model.flax.trainer import FlaxTracker
        >>> tracker = FlaxTracker.from_criteria(["loss"])
        >>> tracker(loss=jnp.asarray(1.0))
        {'loss': 1.0}
        >>> tracker(loss=jnp.asarray(3.0))
        {'loss': 2.0}
        >>> tracker.reset()
        >>> tracker.logs()
        {}
    """

    criteria: tuple[str, ...]
    """Names of the criteria to track; a step must report every one of them."""

    sums: dict[str, jax.Array] = field(init=False)
    """Device-side sum of each criterion over the steps seen since the last reset."""

    count: int = field(default=0, init=False)
    """Number of steps summed since the last reset."""

    def __post_init__(self) -> None:
        """Start every criterion at a zero sum."""
        self.reset()

    def reset(self) -> None:
        """Zero the sums and the step count."""
        self.sums = {criterion: jnp.zeros((), jnp.float32) for criterion in self.criteria}
        self.count = 0

    def on_training_begin(self, info: BaseInfo[nnx.Module]) -> None:
        """Reset the tracker so an epoch's training averages start empty."""
        self.reset()

    def on_validation_begin(self, info: BaseInfo[nnx.Module]) -> None:
        """Reset the tracker so validation averages do not carry training values."""
        self.reset()

    def __call__(self, **criteria: jax.Array | float) -> dict[str, float]:
        """Add one step's criteria to the sums and return the running means."""
        for criterion in self.criteria:
            self.sums[criterion] += criteria[criterion]
        self.count += 1
        return self.logs()

    def logs(self) -> dict[str, float]:
        """Return the running mean of each criterion, or an empty mapping before the first step."""
        if not self.count:
            return {}
        return {name: float(total) / self.count for name, total in jax.device_get(self.sums).items()}

    @classmethod
    def from_criteria(cls, outputs: Iterable[str]) -> "FlaxTracker":
        """Create a tracker for the named criteria, mirroring `TorchTracker.from_criteria`."""
        return cls(criteria=tuple(outputs))


@dataclass(kw_only=True)
class FlaxTrainer(BaseTrainer[nnx.Module]):
    """Trainer for Flax (nnx) models.

    `BaseTrainer.sync` stays the inherited no-op: `FlaxTracker.logs` reads the criteria to host
    memory on every step, which already waits for the step's program, and the device a run uses is
    the strategy's mesh, not a trainer field.
    """


@dataclass(kw_only=True, slots=True)
class FlaxBestCriterion(BestCriterion[nnx.Module]):
    """Track the best training or validation criterion for Flax models."""


@dataclass(kw_only=True, slots=True)
class FlaxTrainingStateSaver:
    """Callback saving models, optimizers, loss scales and loop counters through a logger.

    The twin of `structcast_model.torch.trainer.TrainingStateSaver`. The `grad_scalers` slot both
    frameworks resume from carries the `flax.training.dynamic_scale.DynamicScale` of each scaled
    segment as its two carried numbers -- the current scale and the run of finite steps behind it --
    which is what keeps the slot JSON on the way out, as it was when it was always empty. A learner
    without a scaled segment leaves it empty, exactly as before.
    """

    logger: Logger
    """The logger the training-state artifacts are written through."""

    strategy: FlaxDistributedStrategy
    """The strategy producing the model and optimizer states to save."""

    bests: Sequence[BestCriterion[Any]] = ()
    """Monitors already updated at this epoch boundary."""

    extra_meta: Mapping[str, Any] = field(default_factory=dict)
    """Run facts the loop does not know, recorded next to the counters: seed, configuration and
    optimizer hashes, which the resume path compares against the rebuilt configuration."""

    def on_epoch_end(self, info: BaseInfo[nnx.Module]) -> None:
        """Save the full training state of the finished epoch, so a run can be resumed from it."""
        learner = cast("FlaxTrainer", info).learner
        states = self.strategy.checkpoint_state(dict(info.models), learner.optimizers)
        states.setdefault("optimizers", {})
        states["grad_scalers"] = {
            name: {"scale": float(scale.scale), "fin_steps": int(scale.fin_steps)}
            for name, scale in getattr(learner, "grad_scalers", {}).items()
        }
        states["meta"] = {"epoch": info.epoch, "step": info.step, "update": info.update, **dict(self.extra_meta)}
        with saving(self.logger, self.bests, storage="orbax") as directory:
            save_checkpoint(directory, states, orbax=True)


def _restore_target(directory: Path, live: dict[str, Any]) -> dict[str, Any]:
    """Shape the restore target's models like the saved ones, which a strict Orbax restore requires.

    A saved model the learner still declares restores onto its live layout. One it no longer declares
    -- an `EMA` shadow switched off since -- is read back to host memory and never loaded, as Torch
    loads only the live models. One only the learner declares is left out, so `load_state_dict`
    refuses it by name.
    """
    with closing(ocp.StandardCheckpointHandler()) as handler:
        saved = handler.metadata((directory / "weights" / "models").resolve()).tree
    models = live["models"]
    # An ndarray leaf restores the saved array to host whatever the mesh it was written from.
    live["models"] = {
        name: models[name] if name in models else jax.tree.map(lambda leaf: np.empty(0, leaf.dtype), tree)
        for name, tree in saved.items()
    }
    return live


def restore_training_state(
    *,
    resume: str,
    strategy: FlaxDistributedStrategy,
    models: Mapping[str, nnx.Module],
    learner: Learner[nnx.Module],
    start_epoch: int,
    logger: Logger,
    optimizer_hashes: Mapping[str, str] | None = None,
    config_hash: str | None = None,
    is_main: bool = True,
    bests: Sequence[BestCriterion[Any]] = (),
) -> int:
    """Load the resumed state into the models, optimizers and loss scales, and return the epoch to continue at.

    The saved epoch wins over *start_epoch*, as in the torch loader. *optimizer_hashes* are the hashes
    of the optimizer patterns the current configuration rebuilt: optax builds `tx` from configuration
    and the state restore cannot see it, so a schedule swapped between save and resume would silently
    continue the new schedule from the old count. A mismatch warns rather than refuses -- extending a
    schedule or lowering the rate of a fine-tune is legitimate.

    Args:
        resume (str): The training state reference, in whatever form *logger* accepts.
        strategy (FlaxDistributedStrategy): The strategy placing the restored arrays.
        models (Mapping[str, nnx.Module]): The live models to restore into.
        learner (Learner[nnx.Module]): The learner owning the optimizers and loss scales to restore into.
        start_epoch (int): The epoch the command line asked for, reported when the state overrides it.
        logger (Logger): The logger the state is fetched through.
        optimizer_hashes (Mapping[str, str] | None): Hashes of the rebuilt optimizer patterns, by segment.
        config_hash (str | None): Digest of what this run trains, compared with the saved one.
        is_main (bool): Whether this process logs the override message.
        bests: Restore these monitors before the first resumed epoch.

    Returns:
        int: The epoch to continue at: the saved one plus one.
    """
    with loading(logger, resume, bests, formats=("orbax",)) as (directory, _):
        target = _restore_target(directory, strategy.checkpoint_state(models, learner.optimizers))
        saved_state = load_checkpoint(directory, target, orbax=True)
        meta = saved_state["meta"]
        epoch, steps, updates = int(meta["epoch"]), int(meta["step"]), int(meta["update"])
        scales = {}
        for name, scale in getattr(learner, "grad_scalers", {}).items():
            saved = saved_state["grad_scalers"].get(name)
            if saved is None:
                raise ValueError(f"Checkpoint has no loss scale for {name!r}.")
            scales[name] = scale.replace(
                fin_steps=jnp.asarray(int(saved["fin_steps"]), jnp.int32),
                scale=jnp.asarray(float(saved["scale"]), jnp.float32),
            )
        strategy.load_state_dict(models, learner.optimizers, learner.optimizer_models, saved_state)
        for name, restored in scales.items():
            setattr(learner, name, restored)
        learner.restore_counters(steps, updates)
    saved_hashes = meta.get("optimizer_hashes", {})
    for segment, digest in (optimizer_hashes or {}).items():
        if segment in saved_hashes and saved_hashes[segment] != digest:
            _logger.warning(
                'The optimizer of segment "%s" is not the one the state was saved with: optax rebuilds '
                "it from the configuration, so the run continues with the new one from the saved step count.",
                segment,
            )
    if config_hash is not None and meta.get("config_hash", config_hash) != config_hash:
        _logger.warning(
            "The state was saved from a different model, learner or shape configuration: the arrays it holds "
            "are restored into whatever the current one built, wherever the two still line up."
        )
    resumed_epoch = epoch + 1
    if start_epoch != 1 and is_main:
        _logger.info("Ignoring --start-epoch %s: the resumed state continues at epoch %s.", start_epoch, resumed_epoch)
    return resumed_epoch


__all__ = [
    "FlaxBestCriterion",
    "FlaxTracker",
    "FlaxTrainer",
    "FlaxTrainingStateSaver",
    "ShardedDataset",
    "create_jax_inputs",
    "resolve_input_shapes",
    "restore_training_state",
]


if not TYPE_CHECKING:
    import sys

    from structcast.utils.lazy_import import LazySelectedImporter

    sys.modules[__name__] = LazySelectedImporter(__name__, globals())
