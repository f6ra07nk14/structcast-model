"""Unit tests for structcast_model.torch.trainer - utility functions and classes."""

from __future__ import annotations

from functools import partial
import logging
from pathlib import Path
from shutil import copytree
from typing import Any

import pytest
from timm.layers import BatchNormAct2d
from torch.nn import Module

from structcast_model.base_trainer import BaseInfo, SimpleDataProvider
from structcast_model.loggers.base import NullLogger
from structcast_model.torch.distributed import FullyShardedDataParallelStrategy, SingleDeviceStrategy, sync_gate
from structcast_model.torch.trainer import (
    TorchBestCriterion,
    TorchTracker,
    TorchTrainer,
    TrainingStateSaver,
    autocast_inputs,
    create_torch_inputs,
    get_torch_device,
    initial_distributed_env,
    initial_model,
    restore_training_state,
)
from tests.fakes import CountingLearner, SteppedInfo
import torch

# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------


class _IdentityModel(Module):
    """A model that passes all inputs through unchanged."""

    def forward(self, **kwargs: Any) -> dict[str, Any]:
        return {}


class _LossModule(Module):
    """A loss module that always returns a fixed loss tensor."""

    def forward(self, **kwargs: Any) -> dict[str, torch.Tensor]:
        return {"loss": torch.tensor(0.5)}


class _StubLearner(CountingLearner):
    """A minimal stub implementing the Learner protocol for tests that don't exercise a real step."""

    def __init__(
        self,
        models: dict[str, Any] | None = None,
        learning_rates: dict[str, float] | None = None,
        optimizers: dict[str, Any] | None = None,
    ) -> None:
        """Initialize with optional models, optimizers, and the learning rates a real learner would report."""
        super().__init__()
        self._models = models or {}
        self._optimizers = optimizers or {}
        self._learning_rates = learning_rates or {}

    @property
    def models(self) -> dict[str, Any]:
        """Return the models dict."""
        return self._models

    @property
    def optimizers(self) -> dict[str, Any]:
        """Return the optimizers dict; the trainer scan must handle an empty mapping."""
        return self._optimizers

    @property
    def optimizer_models(self) -> dict[str, list[str]]:
        """Pair every optimizer with every model, which is the pairing a single-model learner reports."""
        return {name: list(self._models) for name in self._optimizers}

    @property
    def learning_rates(self) -> dict[str, float]:
        """Return the learning rates a real learner would report."""
        return self._learning_rates


class _MetricModule(Module):
    """A metric module that always returns a fixed accuracy tensor."""

    def forward(self, **kwargs: Any) -> dict[str, torch.Tensor]:
        return {"acc": torch.tensor(0.9)}


# ---------------------------------------------------------------------------
# create_torch_inputs
# ---------------------------------------------------------------------------


def test_create_torch_inputs_from_int_tuple_returns_tensor() -> None:
    """A tuple of ints produces a bfloat16 tensor with batch dimension 1, bfloat16 being the default dtype."""
    result = create_torch_inputs((3, 4))
    assert isinstance(result, torch.Tensor)
    assert result.shape == (1, 3, 4)
    assert result.dtype == torch.bfloat16


def test_create_torch_inputs_from_list_returns_list() -> None:
    """A list of shapes returns a list of tensors."""
    result = create_torch_inputs([(3,), (4,)])
    assert isinstance(result, list)
    assert len(result) == 2
    assert all(isinstance(t, torch.Tensor) for t in result)


def test_create_torch_inputs_from_dict_returns_dict() -> None:
    """A dict of shapes returns a dict of tensors."""
    result = create_torch_inputs({"image": (3, 4), "mask": (1, 4)})
    assert isinstance(result, dict)
    assert set(result.keys()) == {"image", "mask"}
    assert all(isinstance(v, torch.Tensor) for v in result.values())


def test_create_torch_inputs_invalid_shape_raises() -> None:
    """A non-shape scalar raises ValueError."""
    with pytest.raises(ValueError, match="Invalid tensor shape"):
        create_torch_inputs("not_a_shape")


def test_create_torch_inputs_int_dtype_falls_back_to_zeros_with_warning(caplog: pytest.LogCaptureFixture) -> None:
    """An integer dtype without an initializer falls back to zeros, because rand cannot produce integers.

    The fallback is a guess about the caller's intent, so it must be reported.
    """
    with caplog.at_level(logging.WARNING):
        result = create_torch_inputs({"_SHAPE_": [5], "_DTYPE_": "int64"})
    assert result.dtype == torch.int64
    assert torch.equal(result, torch.zeros((1, 5), dtype=torch.int64))
    assert "Falling back to zeros" in caplog.text


def test_create_torch_inputs_honours_explicit_initializer() -> None:
    """An explicit `_INIT_` address replaces the dtype-based default initializer."""
    result = create_torch_inputs({"_SHAPE_": [4], "_INIT_": "torch.ones"})
    assert torch.equal(result, torch.ones((1, 4), dtype=torch.bfloat16))


def test_create_torch_inputs_rejects_non_callable_initializer() -> None:
    """A `_INIT_` address resolving to a non-callable is rejected, instead of failing later at call time."""
    with pytest.raises(TypeError, match="not callable as a tensor initializer"):
        create_torch_inputs({"_SHAPE_": [4], "_INIT_": "torch.pi"})


# ---------------------------------------------------------------------------
# get_torch_device
# ---------------------------------------------------------------------------


def test_get_torch_device_returns_cpu_when_explicit() -> None:
    """Passing 'cpu' always returns 'cpu'."""
    assert get_torch_device("cpu") == "cpu"


def test_get_torch_device_returns_cpu_for_none_when_cuda_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    """Returns 'cpu' when device=None and CUDA is unavailable."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert get_torch_device(None) == "cpu"


def test_get_torch_device_returns_cuda_for_none_when_cuda_available(monkeypatch: pytest.MonkeyPatch) -> None:
    """Returns 'cuda' when device=None and CUDA is available."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert get_torch_device(None) == "cuda"


def test_get_torch_device_cuda_falls_back_to_cpu_when_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    """'cuda' requested but unavailable falls back to 'cpu' with a warning."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    result = get_torch_device("cuda")
    assert result == "cpu"


def test_get_torch_device_raises_for_invalid_device() -> None:
    """Unsupported device string raises ValueError."""
    with pytest.raises(ValueError, match="invalid device"):
        get_torch_device("tpu")


# ---------------------------------------------------------------------------
# initial_model
# ---------------------------------------------------------------------------


def test_initial_model_returns_model_none_inputs_when_shapes_is_none() -> None:
    """When shapes=None, inputs is None and the model is returned unchanged."""
    model = _IdentityModel()
    inputs, outputs = initial_model(model, shapes=None)
    assert inputs is None


def test_initial_model_runs_forward_when_shapes_provided() -> None:
    """With shapes provided, forward() is called and inputs are returned."""

    class SimpleModel(Module):
        def forward(self, x: torch.Tensor) -> dict[str, Any]:
            return {}

    model = SimpleModel()
    inputs, outputs = initial_model(model, shapes={"x": (3,)})
    assert inputs is not None
    assert "x" in inputs


def test_initial_model_applies_compile_fn() -> None:
    """initial_model returns 2-tuple without compile_fn parameter."""
    model = _IdentityModel()
    inputs, outputs = initial_model(model, shapes=None)
    assert inputs is None


def test_initial_model_handles_dict_of_modules() -> None:
    """A dict of modules is handled correctly."""
    models = {"a": _IdentityModel(), "b": _IdentityModel()}
    inputs, outputs = initial_model(models, shapes=None)
    assert inputs is None


def test_initial_model_handles_list_of_modules() -> None:
    """A list of modules is handled correctly."""
    models = [_IdentityModel(), _IdentityModel()]
    inputs, outputs = initial_model(models, shapes=None)
    assert inputs is None


def test_initial_model_falls_back_to_the_shapes_declared_by_the_model() -> None:
    """Without requested shapes, the model is initialized from the `input_shapes` the builder emitted."""

    class DeclaredModel(Module):
        input_shapes = {"x": (3,)}

        def forward(self, x: torch.Tensor) -> dict[str, Any]:
            return {"x": x}

    inputs, outputs = initial_model(DeclaredModel())
    assert inputs["x"].shape == (1, 3)
    assert outputs["x"].shape == (1, 3)


def test_initial_model_runs_low_precision_inputs_through_float32_parameters() -> None:
    """Dummy inputs default to `bfloat16` while parameters stay `float32`, so the forward pass needs autocast."""
    model = torch.nn.Linear(4, 2)
    inputs, outputs = initial_model(model, shapes={"input": [4]})
    assert inputs["input"].dtype is torch.bfloat16
    assert next(model.parameters()).dtype is torch.float32
    assert outputs.dtype is torch.bfloat16


class _BatchNormBranches(Module):
    """BatchNorm layers in every state the meta shape pass meets, beside a branch that runs in training only."""

    def __init__(self) -> None:
        super().__init__()
        self.lazy = torch.nn.LazyBatchNorm2d()
        self.fused = BatchNormAct2d(3, drop_layer=torch.nn.Dropout)
        self.fused.momentum = None
        self.frozen = BatchNormAct2d(3, drop_layer=torch.nn.Dropout)
        self.frozen.training = False  # its children stay in training mode, unlike after `eval()`
        self.auxiliary = torch.nn.LazyConv2d(2, 1)
        self.failure: Exception | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run the layers, then the training-only branch."""
        if self.failure is not None:
            raise self.failure
        assert self.fused.drop.training
        x = self.frozen(self.fused(self.lazy(x)))
        return self.auxiliary(x) if self.training else x


@pytest.mark.parametrize(
    "layer", [torch.nn.SyncBatchNorm, partial(torch.nn.BatchNorm2d, momentum=None)], ids=["sync", "cumulative"]
)
def test_initial_model_runs_batch_norm_on_meta(single_process_gloo: None, layer: Any) -> None:
    """A model holding these layers must reach a sharded strategy, which takes its shapes on meta.

    Their training forward cannot run there: one rejects input that is not on a GPU as soon as a process group
    exists, the other reads its step counter.
    """
    with torch.device("meta"):
        model = torch.nn.Sequential(layer(3))
        _, outputs = initial_model(model, shapes={"input": [3, 4, 4]})
    assert outputs.shape == (1, 3, 4, 4)


def test_initial_model_takes_only_batch_norm_out_of_training_on_meta() -> None:
    """The rest of the model must see training mode, or a training-only branch keeps its lazy layers unshaped."""
    with torch.device("meta"):
        model = _BatchNormBranches()
        flags = [module.training for module in model.modules()]
        _, outputs = initial_model(model, shapes={"x": [3, 4, 4]})
    assert outputs.shape == (1, 2, 4, 4)
    assert model.auxiliary.weight.shape == (2, 3, 1, 1)
    assert model.lazy.weight.shape == model.lazy.get_buffer("running_mean").shape == (3,)
    assert [module.training for module in model.modules()] == flags


def test_initial_model_restores_batch_norm_when_the_meta_forward_raises() -> None:
    """A caller that handles the error must not go on with BatchNorm layers that no longer train."""
    with torch.device("meta"):
        model = _BatchNormBranches()
        flags = [module.training for module in model.modules()]
        model.failure = RuntimeError("no such shape")
        with pytest.raises(RuntimeError, match="no such shape"):
            initial_model(model, shapes={"x": [3, 4, 4]})
    assert [module.training for module in model.modules()] == flags


def test_initial_model_leaves_batch_norm_in_training_on_a_real_device() -> None:
    """The dummy forward has always counted as a training step there, and only meta is an exception."""
    model = torch.nn.BatchNorm2d(3)
    initial_model(model, shapes={"input": [3, 4, 4]})
    assert model.num_batches_tracked is not None
    assert model.num_batches_tracked.item() == 1


def test_autocast_inputs_is_a_null_context_for_float32_inputs() -> None:
    """Inputs that already match `float32` parameters must keep running without autocast."""
    with autocast_inputs({"x": torch.rand((1, 4), dtype=torch.float32)}, "cpu"):
        assert not torch.is_autocast_enabled("cpu")


# ---------------------------------------------------------------------------
# TorchTracker
# ---------------------------------------------------------------------------


def test_torch_tracker_from_criteria_creates_tracker() -> None:
    """TorchTracker.from_criteria returns a valid TorchTracker."""
    tracker = TorchTracker.from_criteria(["loss"])
    assert isinstance(tracker, TorchTracker)


def test_torch_tracker_from_criteria_with_metric_outputs() -> None:
    """TorchTracker.from_criteria accepts a combined outputs list."""
    tracker = TorchTracker.from_criteria(["loss", "acc"])
    assert isinstance(tracker, TorchTracker)


def test_torch_tracker_buffers_follow_the_ambient_device() -> None:
    """The CLI builds the tracker inside `with torch.device(device)`.

    The buffers must land on that device, or the first CUDA training step mixes CUDA criteria with
    CPU buffers and crashes.
    """
    with torch.device("meta"):
        tracker = TorchTracker.from_criteria(["loss"], None, False)
    assert tracker.tracker.total.device.type == "meta"


def test_torch_tracker_call_returns_float_values() -> None:
    """__call__ returns a dict of float values from Tensor criteria."""
    tracker = TorchTracker.from_criteria(["loss"])
    result = tracker(loss=torch.tensor(0.42))
    assert "loss" in result
    assert isinstance(result["loss"], float)
    assert result["loss"] == pytest.approx(0.42)


def test_torch_tracker_call_with_metrics() -> None:
    """__call__ includes metric values when combined outputs list is used."""
    tracker = TorchTracker.from_criteria(["loss", "acc"])
    result = tracker(loss=torch.tensor(0.4), acc=torch.tensor(0.8))
    assert "loss" in result
    assert "acc" in result


def test_torch_tracker_is_routed_into_the_reset_events_by_the_trainer() -> None:
    """The tracker is scanned like any participant: its reset methods alone put it on both events."""
    tracker = TorchTracker.from_criteria(["loss"], distributed=False)
    trainer = TorchTrainer(
        device="cpu", learner=_StubLearner(), tracker=tracker, data=SimpleDataProvider(training_dataset=[])
    )
    assert trainer.describe() == {
        "on_training_begin": ["TorchTracker"],
        "on_validation_begin": ["TorchTracker"],
    }


def test_torch_tracker_reset_clears_the_running_average_between_splits() -> None:
    """Without the reset, validation averages would carry the training values of the same epoch."""
    tracker = TorchTracker.from_criteria(["loss"], distributed=False)
    tracker(loss=torch.tensor(1.0))
    tracker.on_validation_begin(BaseInfo())
    assert tracker(loss=torch.tensor(0.0))["loss"] == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# TorchTrainer.sync
# ---------------------------------------------------------------------------


def test_torch_trainer_sync_cpu_is_noop() -> None:
    """sync() on a CPU trainer should not raise."""
    trainer = TorchTrainer(
        device="cpu",
        learner=_StubLearner(),
        tracker=TorchTracker.from_criteria(["loss"]),
        data=SimpleDataProvider(training_dataset=[]),
    )
    trainer.sync()  # should not raise


# ---------------------------------------------------------------------------
# initial_model – non-Module, non-Mapping, non-list/tuple passthrough (lines 97, 107)
# ---------------------------------------------------------------------------


def test_initial_model_non_module_passthrough() -> None:
    """A plain scalar passes through _init unchanged."""
    inputs, outputs = initial_model(42)
    assert inputs is None
    assert outputs == 42


# ---------------------------------------------------------------------------
# TorchTracker.from_criteria – compile_fn branches (lines 211–213)
# ---------------------------------------------------------------------------


def test_torch_tracker_from_criteria_applies_compile_fn_to_losses() -> None:
    """compile_fn is invoked on losses_tracker (line 211) when provided."""
    compiled: list[Any] = []

    def fake_compile(m: torch.nn.Module) -> torch.nn.Module:
        compiled.append(m)
        return m

    tracker = TorchTracker.from_criteria(["loss"], compile_fn=fake_compile)
    assert len(compiled) == 1
    assert isinstance(tracker, TorchTracker)


def test_torch_tracker_from_criteria_applies_compile_fn_to_both_trackers() -> None:
    """compile_fn is applied to the tracker when provided."""
    compiled: list[Any] = []

    def fake_compile(m: torch.nn.Module) -> torch.nn.Module:
        compiled.append(m)
        return m

    tracker = TorchTracker.from_criteria(["loss", "acc"], compile_fn=fake_compile)
    assert len(compiled) == 1
    assert isinstance(tracker, TorchTracker)


# ---------------------------------------------------------------------------
# TorchTrainer.sync – CUDA path (line 287)
# ---------------------------------------------------------------------------


def test_torch_trainer_sync_cuda_calls_synchronize(monkeypatch: pytest.MonkeyPatch) -> None:
    """sync() calls torch.cuda.synchronize() when device contains 'cuda' (line 287)."""
    synced: list[bool] = []
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: synced.append(True))
    trainer = TorchTrainer(
        device="cuda",
        learner=_StubLearner(),
        tracker=TorchTracker.from_criteria(["loss"]),
        data=SimpleDataProvider(training_dataset=[]),
    )
    trainer.sync()
    assert synced == [True]


# ---------------------------------------------------------------------------
# Strategy 2: real gloo process group (single-process distributed tests)
# ---------------------------------------------------------------------------

# --- initial_distributed_env ---


def test_initial_distributed_env_non_distributed_returns_cpu() -> None:
    """Non-distributed env returns cpu device, rank=0, world_size=1, distributed=False."""
    result = initial_distributed_env(device="cpu")
    assert result["device"] == "cpu"
    assert result["global_rank"] == 0
    assert result["world_size"] == 1
    assert result["distributed"] is False


def test_initial_distributed_env_return_dict_false_returns_tuple() -> None:
    """return_dict=False returns a 5-element tuple."""
    result = initial_distributed_env(device="cpu", return_dict=False)
    assert isinstance(result, tuple)
    assert len(result) == 5
    device, global_rank, local_rank, world_size, distributed = result
    assert device == "cpu"
    assert distributed is False


def test_initial_distributed_env_with_gloo_non_slurm(
    single_process_gloo: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With gloo PG initialized and env vars set, detects distributed (non-SLURM path)."""
    # WORLD_SIZE must be > 1 for timm's is_distributed_env() to return True
    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.setenv("RANK", "0")
    monkeypatch.delenv("SLURM_PROCID", raising=False)
    monkeypatch.delenv("SLURM_NTASKS", raising=False)
    result = initial_distributed_env(device="cpu")
    assert result["distributed"] is True
    assert result["device"] == "cpu"
    # world_size and rank come from the actual PG (world_size=1)
    assert result["world_size"] == 1
    assert result["global_rank"] == 0
    assert result["local_rank"] == 0


def test_initial_distributed_env_with_gloo_slurm_path(
    single_process_gloo: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With gloo PG initialized and SLURM env vars, takes the SLURM branch."""
    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("SLURM_PROCID", "0")
    monkeypatch.setenv("SLURM_NTASKS", "2")
    result = initial_distributed_env(device="cpu")
    assert result["distributed"] is True
    assert result["device"] == "cpu"


def test_initial_distributed_env_with_gloo_return_tuple(
    single_process_gloo: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """return_dict=False with active gloo PG returns a distributed tuple."""
    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.setenv("RANK", "0")
    monkeypatch.delenv("SLURM_PROCID", raising=False)
    monkeypatch.delenv("SLURM_NTASKS", raising=False)
    device, global_rank, local_rank, world_size, distributed = initial_distributed_env(device="cpu", return_dict=False)
    assert distributed is True
    assert world_size == 1


# --- get_torch_device_type ---


def test_get_torch_device_type_cpu() -> None:
    """get_torch_device split returns 'cpu' for cpu device."""
    assert get_torch_device("cpu").split(":")[0] == "cpu"


def test_get_torch_device_type_cuda_with_rank(monkeypatch: pytest.MonkeyPatch) -> None:
    """get_torch_device split returns 'cuda' for 'cuda:0'."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert get_torch_device("cuda:0").split(":")[0] == "cuda"


# --- TorchTracker distributed all_reduce ---


def test_torch_tracker_distributed_all_reduce_identity(single_process_gloo: None) -> None:
    """all_reduce(AVG) with world_size=1 is identity; verifies distributed branch."""
    tracker = TorchTracker.from_criteria(["loss"], distributed=True)
    result = tracker(loss=torch.tensor(0.5))
    assert "loss" in result
    assert result["loss"] == pytest.approx(0.5)


def test_torch_tracker_distributed_all_reduce_multiple_criteria(single_process_gloo: None) -> None:
    """Distributed all_reduce works for multiple criteria simultaneously."""
    tracker = TorchTracker.from_criteria(["loss", "acc"], distributed=True)
    result = tracker(loss=torch.tensor(0.3), acc=torch.tensor(0.85))
    assert result["loss"] == pytest.approx(0.3)
    assert result["acc"] == pytest.approx(0.85)


def test_torch_tracker_from_criteria_auto_detects_distributed(single_process_gloo: None) -> None:
    """from_criteria with distributed=None auto-detects is_initialized() → True."""
    tracker = TorchTracker.from_criteria(["loss"], distributed=None)
    assert tracker.distributed is True


def test_torch_tracker_from_criteria_auto_detects_non_distributed() -> None:
    """from_criteria with distributed=None when no PG returns distributed=False."""
    tracker = TorchTracker.from_criteria(["loss"], distributed=None)
    assert tracker.distributed is False


# ---------------------------------------------------------------------------
# TrainingStateSaver
# ---------------------------------------------------------------------------


class _RecordingLogger(NullLogger):
    """Keep a published checkpoint for an offline restore."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def publish_checkpoint(self, directory: Path, reference: str) -> None:
        copytree(directory, self.path)


@pytest.mark.parametrize("dcp", [False, True])
def test_training_state_saver_records_everything_needed_to_resume(tmp_path: Path, dcp: bool) -> None:
    """Inference consumes bare weights, while resuming also requires EMA count and optimizer state."""
    model = torch.nn.Linear(4, 2)
    ema = torch.optim.swa_utils.AveragedModel(model)
    ema.update_parameters(model)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    learner = _StubLearner(models={"model": model, "ema_model": ema}, optimizers={"opt": optimizer})
    trainer = TorchTrainer(
        device="cpu",
        learner=learner,
        tracker=TorchTracker.from_criteria(["loss"], distributed=False),
        data=SimpleDataProvider(training_dataset=[]),
    )
    trainer.epoch = 3
    learner.restore_counters(steps=7, updates=2)
    learner.has_updated = True
    recorder = _RecordingLogger(tmp_path / "checkpoint")
    strategy = SingleDeviceStrategy(device="cpu")
    TrainingStateSaver(logger=recorder, strategy=strategy, dcp=dcp).on_epoch_end(trainer)
    assert not list(recorder.path.glob("gradients-*.pt"))
    if not dcp:
        weights = torch.load(recorder.path / "weights.pt", weights_only=True)
        torch.nn.Linear(4, 2).load_state_dict(weights["ema_model"], strict=True)
    ema.n_averaged.zero_()
    ema.get_parameter("module.weight").detach().zero_()
    learner.restore_counters(steps=0, updates=0)
    optimizer.param_groups[0]["lr"] = 2.0
    epoch = restore_training_state(
        resume=str(recorder.path),
        strategy=strategy,
        models=learner.models,
        learner=learner,
        start_epoch=1,
        logger=recorder,
    )
    assert (epoch, learner.steps, learner.updates) == (4, 7, 2)
    assert optimizer.param_groups[0]["lr"] == 0.1
    assert int(ema.n_averaged) == 1
    torch.testing.assert_close(ema.module.weight, model.weight)


class _RecordingStrategy(SingleDeviceStrategy):
    """A strategy recording that its collective state production ran, returning a recognisable state."""

    def __init__(self) -> None:
        """Start with nothing recorded."""
        super().__init__(device="cpu")
        self.calls: list[dict[str, Any]] = []
        self.pairings: list[Any] = []

    def state_dict(
        self, models: Any, optimizers: Any = None, optimizer_models: Any = None, *, sharded: bool = False
    ) -> dict[str, Any]:
        """Record the models and pairing handed over, returning a state no plain `state_dict()` could produce."""
        self.calls.append(dict(models))
        self.pairings.append(optimizer_models)
        return {"models": {"gathered": True}, "optimizers": {}}


def test_training_state_saver_produces_state_on_null_logger_ranks() -> None:
    """Producing the state is a collective, so a rank that writes nothing must still take part in it.

    Skipping the producer on the null-logger ranks hangs the job under FSDP2.
    """
    model = torch.nn.Linear(4, 2)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    learner = _StubLearner(models={"model": model}, optimizers={"opt": optimizer})
    trainer = TorchTrainer(
        device="cpu",
        learner=learner,
        tracker=TorchTracker.from_criteria(["loss"], distributed=False),
        data=SimpleDataProvider(training_dataset=[]),
    )
    strategy = _RecordingStrategy()
    TrainingStateSaver(logger=NullLogger(), strategy=strategy).on_epoch_end(trainer)
    assert strategy.calls == [{"model": model}]
    # The learner's own pairing must reach the strategy: without it the strategy cannot key sharded
    # optimizer state by parameter name and falls back to unloadable plain state dicts.
    assert strategy.pairings == [learner.optimizer_models] == [{"opt": ["model"]}]


# ---------------------------------------------------------------------------
# TorchBestCriterion.from_criteria
# ---------------------------------------------------------------------------


class _BestRecordingLogger(NullLogger):
    """Logger recording the metrics and state-dict names the best monitors produce."""

    def __init__(self) -> None:
        """Start with nothing recorded."""
        self.metrics: list[tuple[str, float, int]] = []
        self.states: list[str] = []
        self.payloads: list[Any] = []

    def log_metric(self, name: str, value: float, step: int) -> None:
        """Record a logged best value."""
        self.metrics.append((name, value, step))

    def log_state_dict(self, states: Any, name: str) -> None:
        """Record the name a state dictionary was saved under, and the state itself."""
        self.states.append(name)
        self.payloads.append(states)


def test_from_criteria_builds_one_wired_monitor_per_criterion() -> None:
    """The CLI hands its criteria lists straight to this factory, so the modes must map correctly."""
    monitors = TorchBestCriterion.from_criteria(["acc"], ["loss"], ["acc"], _BestRecordingLogger())
    assert [(monitor.target, monitor.mode) for monitor in monitors] == [("acc", "max"), ("loss", "min")]
    assert all(len(monitor.callbacks) == 1 for monitor in monitors)


def test_from_criteria_monitor_logs_the_best_value_each_epoch() -> None:
    """The best value must land in the run as a metric: that is what makes a run comparable afterwards."""
    logger = _BestRecordingLogger()
    (monitor,) = TorchBestCriterion.from_criteria([], ["val_loss"], [], logger)
    info = SteppedInfo(named_models={"model": torch.nn.Linear(4, 2)})
    info.epoch, info.current_step = 1, 5
    info.history[1] = {"val_loss": 0.3}
    monitor.on_epoch_end(info)
    assert logger.metrics == [("best_val_loss", 0.3, 1)]
    assert logger.states == []


def test_two_improvements_share_one_weights_snapshot(tmp_path: Path) -> None:
    """The monitors record decisions and the saver runs one collective for the entire epoch."""
    logger = _RecordingLogger(tmp_path / "checkpoint")
    strategy = _RecordingStrategy()
    model = torch.nn.Linear(4, 2)
    bests = TorchBestCriterion.from_criteria(["acc"], ["loss"], ["acc", "loss"], logger)
    trainer = TorchTrainer(
        device="cpu",
        learner=_StubLearner(models={"model": model}),
        tracker=TorchTracker.from_criteria(["loss"], distributed=False),
        data=SimpleDataProvider(training_dataset=[]),
    )
    trainer.epoch = 1
    trainer.history[1] = {"loss": 0.3, "acc": 0.9}
    for monitor in bests:
        monitor.on_epoch_end(trainer)
    TrainingStateSaver(logger=logger, strategy=strategy, bests=bests).on_epoch_end(trainer)
    assert strategy.calls == [{"model": model}]
    assert torch.load(logger.path / "weights.pt", weights_only=True) == {"gathered": True}
    assert bests[0].reference == bests[1].reference
    assert all(monitor.improved for monitor in bests)


@pytest.mark.parametrize("dcp", [False, True])
@pytest.mark.parametrize("updates", [0, 1])
@pytest.mark.parametrize("optimizer", [torch.optim.AdamW, torch.optim.SGD])
def test_resume_mid_window_discards_unfinished_gradients(
    tmp_path: Path, dcp: bool, updates: int, optimizer: Any
) -> None:
    """Saving keeps live gradients while a restart uses only new batches for the next update.

    The rate a per-epoch schedule already moved must come back too, even before the first update,
    when the optimizer has no state for DCP to restore: otherwise the next update uses the base rate.
    """

    def build() -> Any:
        model = torch.nn.Linear(2, 1)
        opt = optimizer(model.parameters(), lr=0.1)
        return _StubLearner(models={"model": model}, optimizers={"opt": opt})

    def microstep(learner: Any, index: int) -> None:
        model, opt = learner.models["model"], learner.optimizers["opt"]
        (model(torch.tensor([[1.0, float(index)]])) * (1 if index < 4 else -1)).sum().backward()
        if index == 4:
            opt.step()
            opt.zero_grad()

    learner = build()
    if updates:
        microstep(learner, 4)
    for index in range(1, 4):
        microstep(learner, index)
    learner.restore_counters(steps=updates * 4 + 3, updates=updates)
    learner.optimizers["opt"].param_groups[0]["lr"] = 0.05
    trainer = TorchTrainer(
        device="cpu",
        learner=learner,
        tracker=TorchTracker.from_criteria(["loss"]),
        data=SimpleDataProvider(training_dataset=[]),
    )
    trainer.epoch = 1
    recorder = _RecordingLogger(tmp_path / "checkpoint")
    strategy = SingleDeviceStrategy(device="cpu")
    pending = [p.grad.clone() for p in learner.models["model"].parameters()]
    TrainingStateSaver(logger=recorder, strategy=strategy, dcp=dcp).on_epoch_end(trainer)
    assert not list(recorder.path.glob("gradients-*.pt"))
    torch.testing.assert_close([p.grad for p in learner.models["model"].parameters()], pending)
    if updates == 0:
        assert not learner.optimizers["opt"].state
    fresh = build()
    microstep(fresh, 1)
    restore_training_state(
        resume=str(recorder.path), strategy=strategy, models=fresh.models, learner=fresh, start_epoch=1, logger=recorder
    )
    assert (fresh.steps, fresh.updates) == (updates * 4 + 3, updates)
    assert fresh.optimizers["opt"].param_groups[0]["lr"] == 0.05
    assert all(p.grad is None for p in fresh.models["model"].parameters())
    learner.optimizers["opt"].zero_grad()
    for item in (learner, fresh):
        for index in range(1, 5):
            microstep(item, index)
    torch.testing.assert_close(fresh.models["model"].state_dict(), learner.models["model"].state_dict(), rtol=0, atol=0)
    torch.testing.assert_close(
        fresh.optimizers["opt"].state_dict()["state"], learner.optimizers["opt"].state_dict()["state"], rtol=0, atol=0
    )


def test_resume_restores_the_loss_scale_the_run_learned(tmp_path: Path) -> None:
    """A float16 run's loss scale and growth count are learned state, so a resume must carry them on.

    Restarting at the initial scale overflows again and skips updates until the scale backs off to
    where the interrupted run already was, so the resumed updates differ from an uninterrupted run.
    """

    def build() -> Any:
        model = torch.nn.Linear(2, 1)
        learner: Any = _StubLearner(
            models={"model": model}, optimizers={"opt": torch.optim.SGD(model.parameters(), lr=0.1)}
        )
        learner.grad_scalers = {"opt": torch.amp.GradScaler("cpu")}
        return learner

    learner = build()
    model, opt, scaler = learner.models["model"], learner.optimizers["opt"], learner.grad_scalers["opt"]
    for factor in (float("inf"), 1.0):  # One overflow backs the scale off, one clean step counts toward growth.
        scaler.scale(model(torch.ones(1, 2)).sum() * factor).backward()
        scaler.step(opt)
        scaler.update()
        opt.zero_grad()
    saved = scaler.state_dict()
    assert (saved["scale"], saved["_growth_tracker"]) == (2.0**15, 1)
    learner.restore_counters(steps=2, updates=1)
    learner.has_updated = True
    trainer = TorchTrainer(
        device="cpu",
        learner=learner,
        tracker=TorchTracker.from_criteria(["loss"], distributed=False),
        data=SimpleDataProvider(training_dataset=[]),
    )
    recorder = _RecordingLogger(tmp_path / "checkpoint")
    strategy = SingleDeviceStrategy(device="cpu")
    TrainingStateSaver(logger=recorder, strategy=strategy).on_epoch_end(trainer)
    fresh = build()
    restore_training_state(
        resume=str(recorder.path), strategy=strategy, models=fresh.models, learner=fresh, start_epoch=1, logger=recorder
    )
    assert fresh.grad_scalers["opt"].state_dict() == saved


def test_hidden_fsdp_accumulation_restarts_with_a_fresh_window(tmp_path: Path, single_process_gloo: None) -> None:
    """FSDP retains hidden gradients during training and a fresh learner starts without them."""
    strategy = FullyShardedDataParallelStrategy(
        device="cpu", mp_policy={"param_dtype": "bfloat16", "reduce_dtype": "float32"}
    )
    models = strategy.prepare({"model": torch.nn.Linear(2, 1)}, {})
    model = models["model"]
    sync_gate(model, False)
    model(torch.ones(1, 2)).sum().backward()
    learner = _StubLearner(models=models, optimizers={"opt": torch.optim.SGD(model.parameters(), lr=0.1)})
    learner.restore_counters(steps=1, updates=0)
    info = TorchTrainer(
        device="cpu",
        learner=learner,
        tracker=TorchTracker.from_criteria(["loss"]),
        data=SimpleDataProvider(training_dataset=[]),
    )
    recorder = _RecordingLogger(tmp_path / "checkpoint")
    TrainingStateSaver(logger=recorder, strategy=strategy).on_epoch_end(info)
    assert (recorder.path / "weights" / ".metadata").exists()
    assert not list(recorder.path.glob("gradients-*.pt"))
    strategy.resume = True
    with torch.device("meta"):
        module = torch.nn.Linear(2, 1)
    restored = strategy.prepare({"model": module}, {})
    fresh = _StubLearner(models=restored, optimizers={"opt": torch.optim.SGD(restored["model"].parameters(), lr=0.1)})
    restore_training_state(
        resume=str(recorder.path), strategy=strategy, models=restored, learner=fresh, start_epoch=1, logger=recorder
    )
    assert (fresh.steps, fresh.updates) == (1, 0)
    for current, expected in ((model, 2.0), (restored["model"], 1.0)):
        sync_gate(current, True)
        current(torch.ones(1, 2)).sum().backward()
        for parameter in current.parameters():
            assert isinstance(parameter.grad, torch.distributed.tensor.DTensor)
            gradient = parameter.grad.to_local()
            torch.testing.assert_close(gradient, torch.full_like(gradient, expected))
