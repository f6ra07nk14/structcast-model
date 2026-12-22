"""Tests for the Keras training-state callbacks.

The payload is produced by real collaborators here -- a learner generated from a fixture
configuration, its Keras optimizer and the backend adapter that runs the steps -- because every part
of it only takes its final shape when those actually run.
"""

from __future__ import annotations

from collections.abc import Callable
from importlib.util import module_from_spec, spec_from_file_location
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import keras
from structcast_model.base_trainer import SimpleDataProvider
from structcast_model.builders.keras import KerasBuilder, KerasLearnerBuilder
from structcast_model.keras.distributed import KerasDistributedStrategy
from structcast_model.keras.trainer import (
    KerasBestCriterion,
    KerasTracker,
    KerasTrainer,
    KerasTrainingStateSaver,
    initial_model,
    restore_training_state,
)
from structcast_model.loggers.base import NullLogger
from structcast_model.loggers.state_backends import load_checkpoint, save_checkpoint
from tests import FIXTURES_DIR

CFG_DIR = FIXTURES_DIR / "cfg" / "keras"

X = np.asarray([[1.0, 0.5, -0.5, 2.0], [0.0, 1.0, 1.0, -1.0]], dtype="float32")
"""One fixed batch, as in the learner runtime tests."""

Y = np.asarray([[1.0, -1.0], [0.5, 0.25]], dtype="float32")


def _load(path: Path, name: str) -> Any:
    """Load a generated module by file path, the way a configuration does: not by import name."""
    spec = spec_from_file_location(name, path)
    assert spec is not None
    assert spec.loader is not None
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def make_learner(tmp_path_factory: pytest.TempPathFactory) -> Callable[..., Any]:
    """Return a factory building a fresh learner from the generated linear fixture."""
    directory = tmp_path_factory.mktemp("generated")
    KerasBuilder.from_path(CFG_DIR / "Linear.yaml")()(directory / "model.py")
    KerasLearnerBuilder.from_path(CFG_DIR / "LinearLearner.yaml")()(directory / "learner.py")
    KerasLearnerBuilder.from_path(CFG_DIR / "LinearLearner.yaml")(parameters={"DEFAULT": {"accumulate_gradients": 2}})(
        directory / "windowed.py"
    )
    model_type = _load(directory / "model.py", "generated_model").Model
    learner_type = _load(directory / "learner.py", "generated_learner").Learner
    windowed_type = _load(directory / "windowed.py", "generated_windowed").Learner

    def _build(seed: int = 0, window: bool = False) -> Any:
        """Build a learner over a model initialized from *seed*, as the training CLI builds it.

        The session is cleared first because a Keras state is keyed by `variable.path`, and a path
        carries the layer counter of the *process*: a second model built in the same one is named
        `model_1/dense_1/...` and would not line up with a state saved from the first. A resumed run
        is a fresh process, where the counter starts over -- which is what this reproduces. With
        *window*, the optimizer accumulates gradients over two steps.
        """
        keras.backend.clear_session()
        keras.utils.set_random_seed(seed)
        return (windowed_type if window else learner_type)(model=initial_model(model_type(), {"x": (4,)}))

    return _build


class _RecordingLogger(NullLogger):
    """Logger recording the state dictionaries and best values the callbacks produce."""

    def __init__(self) -> None:
        """Start with nothing recorded."""
        self.states: list[tuple[dict[str, Any], str]] = []
        self.metrics: list[tuple[str, float, int]] = []

    def publish_checkpoint(self, directory: Path, reference: str) -> None:
        """Capture both payloads while the staged files still exist."""
        self.states.append((load_checkpoint(directory, orbax=False), reference))

    def log_metric(self, name: str, value: float, step: int) -> None:
        """Record a logged best value."""
        self.metrics.append((name, value, step))


def _trainer(learner: Any, callbacks: list[Any]) -> KerasTrainer:
    """Build a trainer running one batch per epoch through *learner*."""
    return KerasTrainer(
        learner=learner,
        tracker=KerasTracker.from_criteria(["loss"]),
        data=SimpleDataProvider(training_dataset=[{"x": X, "y": Y}]),
        callbacks=callbacks,
    )


def test_the_saver_writes_one_resumable_state_per_epoch(make_learner: Callable[..., Any]) -> None:
    """A run resumes from the weights, the optimizer state and the loop counters together.

    The payload keys are the torch ones -- an empty `grad_scalers` slot included, since Keras loss
    scaling lives inside the optimizer -- so a resume path reads the same shape whichever framework
    wrote the state, plus the backend a Keras resume refuses a mismatch on.
    """
    recorder = _RecordingLogger()
    saver = KerasTrainingStateSaver(logger=recorder, strategy=KerasDistributedStrategy(), extra_meta={"seed": 42})

    _trainer(make_learner(), [saver]).fit(epochs=2)

    assert len({reference for _, reference in recorder.states}) == 2
    states, _ = recorder.states[-1]
    assert sorted(states) == ["grad_scalers", "meta", "models", "optimizers"]
    assert states["grad_scalers"] == {}
    assert states["meta"] == {
        "epoch": 2,
        "step": 2,
        "update": 2,
        "backend": keras.backend.backend(),
        "seed": 42,
    }
    assert list(states["models"]) == ["model"]
    assert list(states["optimizers"]) == ["optimizer"]


def test_the_best_criterion_references_the_shared_epoch_checkpoint(make_learner: Callable[..., Any]) -> None:
    """An improvement must reference the same weights saved for resume."""
    recorder = _RecordingLogger()
    monitors = KerasBestCriterion.from_criteria([], ["loss"], ["loss"], logger=recorder)

    assert [(monitor.target, monitor.mode) for monitor in monitors] == [("loss", "min")]

    saver = KerasTrainingStateSaver(logger=recorder, strategy=KerasDistributedStrategy(), bests=monitors)
    _trainer(make_learner(), [*monitors, saver]).fit(epochs=1)

    assert [(name, step) for name, _, step in recorder.metrics] == [("best_loss", 1)]
    (checkpoint,) = recorder.states
    payload, reference = checkpoint
    assert monitors[0].reference == reference
    assert list(payload["models"]) == ["model"]


class _StateLogger(NullLogger):
    """Logger handing back one prepared state, standing in for a fetch from a tracking service."""

    def __init__(self, state: dict[str, Any]) -> None:
        """Remember the state to hand back."""
        self.state = state

    def download_checkpoint(self, reference: str, directory: Path) -> Path:
        """Download a checkpoint with the saved state under test."""
        save_checkpoint(directory, self.state, orbax=False)
        (directory / "manifest.json").write_text(
            '{"bests": [], "format": "npz", "weights": "weights.npz", "resume": "resume.npz"}'
        )
        return directory


def _saved_state(learner: Any, **meta: Any) -> dict[str, Any]:
    """Produce the payload a saver would have written for *learner*, with *meta* merged in."""
    states = KerasDistributedStrategy().state_dict(dict(learner.models), learner.optimizers)
    states["grad_scalers"] = {}
    states["meta"] = {"epoch": 4, "step": 8, "update": 8, "backend": keras.backend.backend(), **meta}
    return states


def _restore(learner: Any, state: dict[str, Any], **kwargs: Any) -> int:
    """Restore *state* into *learner* the way the training command does."""
    return restore_training_state(
        resume="whatever",
        strategy=KerasDistributedStrategy(),
        models=learner.models,
        learner=learner,
        start_epoch=kwargs.pop("start_epoch", 1),
        logger=_StateLogger(state),
        **kwargs,
    )


def test_restoring_continues_the_run_the_saved_state_left_off(make_learner: Callable[..., Any]) -> None:
    """A resumed run must continue the old one: same weights, same counters, next epoch.

    The counters matter as much as the weights: they are what the optimizer's schedule, its
    accumulation window and every `on_update` consumer are indexed by, so a run that restored the
    weights alone would take its next step as if it were the first.
    """
    recorder = _RecordingLogger()
    trained = make_learner()
    _trainer(trained, [KerasTrainingStateSaver(logger=recorder, strategy=KerasDistributedStrategy())]).fit(epochs=2)
    saved, _ = recorder.states[-1]

    resumed = make_learner(seed=7)
    before = float(keras.ops.convert_to_numpy(resumed.models["model"].variables[0].value)[0, 0])

    epoch = _restore(resumed, saved)

    assert epoch == 3
    assert before != float(keras.ops.convert_to_numpy(trained.models["model"].variables[0].value)[0, 0])
    for restored, original in zip(resumed.models["model"].variables, trained.models["model"].variables, strict=True):
        assert np.array_equal(keras.ops.convert_to_numpy(restored.value), keras.ops.convert_to_numpy(original.value))
    assert int(keras.ops.convert_to_numpy(resumed.optimizers["optimizer"].iterations)) == 2
    # The trainer views delegate to the learner, so the counts the meta carried continue too.
    resumed_trainer = _trainer(resumed, [])
    assert (resumed_trainer.step, resumed_trainer.update) == (2, 2)


def test_restoring_rebaselines_the_update_detection_of_a_windowed_learner(
    make_learner: Callable[..., Any],
) -> None:
    """The first post-resume step of a mid-window run must not misfire `has_updated`.

    The `updates` count self-restores through the optimizer counter the state round-trips, so the
    resume path seeds `steps` and re-baselines the cached last read instead. A
    skipped re-baseline would leave the fresh baseline at zero, and the first delta against the
    restored count would report an update no step landed.
    """
    recorder = _RecordingLogger()
    trained = make_learner(window=True)
    _trainer(trained, [KerasTrainingStateSaver(logger=recorder, strategy=KerasDistributedStrategy())]).fit(epochs=2)
    saved, _ = recorder.states[-1]
    assert (saved["meta"]["step"], saved["meta"]["update"]) == (2, 1)

    resumed = make_learner(seed=7, window=True)
    _restore(resumed, saved)

    assert (resumed.steps, resumed.updates) == (2, 1)
    resumed.training_step(x=X, y=Y)
    # Step 3 buffers: the restored window of two closes on step 4, not on a restarted clock.
    assert resumed.has_updated is False
    assert (resumed.steps, resumed.updates) == (3, 1)
    resumed.training_step(x=X, y=Y)
    assert resumed.has_updated is True
    assert (resumed.steps, resumed.updates) == (4, 2)


def test_the_saved_epoch_overrides_start_epoch_and_says_so(
    make_learner: Callable[..., Any], caplog: pytest.LogCaptureFixture
) -> None:
    """Resuming into a different epoch silently would misalign every schedule the run reports."""
    learner = make_learner()

    with caplog.at_level(logging.INFO, logger="structcast_model.keras.trainer"):
        epoch = _restore(learner, _saved_state(learner), start_epoch=9)

    assert epoch == 5
    assert "Ignoring --start-epoch 9" in caplog.text


def test_a_state_written_on_another_keras_backend_is_refused(make_learner: Callable[..., Any]) -> None:
    """Backends are not interchangeable mid-run, and the arrays alone cannot tell them apart.

    Normalization statistics and RNG trajectories are not verified equivalent across the Keras
    backends, so a state written on one must not quietly continue on another --
    and nothing is assigned before the check, so a refused resume leaves the fresh run untouched.
    """
    learner = make_learner()
    active = keras.backend.backend()
    other = "jax" if active != "jax" else "torch"
    original = np.asarray(keras.ops.convert_to_numpy(learner.models["model"].variables[0].value)).copy()
    state = _saved_state(learner, backend=other)
    # Emptied, so a restore that got as far as assigning would fail on the missing paths instead:
    # the refusal has to come before anything is written.
    state["models"]["model"] = {}

    with pytest.raises(ValueError, match=f'saved on the "{other}" Keras backend') as error:
        _restore(learner, state)

    assert f'this run is on "{active}"' in str(error.value)
    assert np.array_equal(keras.ops.convert_to_numpy(learner.models["model"].variables[0].value), original)


def test_an_optimizer_rebuilt_differently_warns_naming_the_segment(
    make_learner: Callable[..., Any], caplog: pytest.LogCaptureFixture
) -> None:
    """A rebuilt optimizer must be reported, not accepted in silence.

    The learner rebuilds its optimizer from the configuration, so a swapped schedule restores
    cleanly and continues the new one from the old step count: the loader says so rather than
    refusing.
    """
    learner = make_learner()
    state = _saved_state(learner, optimizer_hashes={"optimizer": "saved-digest"})

    with caplog.at_level(logging.WARNING, logger="structcast_model.keras.trainer"):
        _restore(learner, state, optimizer_hashes={"optimizer": "rebuilt-digest"})
    assert 'segment "optimizer"' in caplog.text


def test_a_state_saved_from_another_configuration_warns(
    make_learner: Callable[..., Any], caplog: pytest.LogCaptureFixture
) -> None:
    """Restoring arrays into another model, learner or shape configuration must be reported."""
    learner = make_learner()
    state = _saved_state(learner, config_hash="saved-digest")

    with caplog.at_level(logging.WARNING, logger="structcast_model.keras.trainer"):
        _restore(learner, state, config_hash="rebuilt-digest")
    assert "different model, learner or shape configuration" in caplog.text

    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="structcast_model.keras.trainer"):
        _restore(learner, state, config_hash="saved-digest")
    assert not caplog.records


@pytest.mark.parametrize(
    "hashes", [None, {"optimizer": "saved-digest"}], ids=["state-without-hashes", "matching-hashes"]
)
def test_an_unchanged_optimizer_resumes_without_a_warning(
    make_learner: Callable[..., Any], hashes: dict[str, str] | None, caplog: pytest.LogCaptureFixture
) -> None:
    """States written before the hashes existed, and runs that changed nothing, must stay quiet."""
    learner = make_learner()
    state = _saved_state(learner, **({} if hashes is None else {"optimizer_hashes": hashes}))

    with caplog.at_level(logging.WARNING, logger="structcast_model.keras.trainer"):
        _restore(learner, state, optimizer_hashes={"optimizer": "saved-digest"})
    assert not caplog.records


def test_a_state_missing_a_live_variable_is_refused(make_learner: Callable[..., Any]) -> None:
    """A silently partial restore trains half-resumed weights, so the missing path is named."""
    learner = make_learner()
    state = _saved_state(learner)
    state["models"]["model"] = {}

    with pytest.raises(ValueError, match="holds no value for"):
        _restore(learner, state)


@pytest.mark.parametrize(
    "corrupt",
    [lambda value: value.astype("float16"), lambda value: np.concatenate([value, value])],
    ids=["dtype", "shape"],
)
def test_a_value_that_does_not_fit_its_variable_is_refused_before_anything_is_assigned(
    make_learner: Callable[..., Any], corrupt: Callable[[np.ndarray], np.ndarray]
) -> None:
    """Every saved value is checked against its variable before the first one is written.

    The bias is assigned after the kernel, so a restore that checked each value only as it assigned
    it would refuse the bias with the kernel already overwritten -- or, for a narrower dtype, not
    refuse it at all and cast it silently. Either way the run would hold half a checkpoint.
    """
    state = _saved_state(make_learner())
    learner = make_learner(seed=7)
    kernel, bias = learner.models["model"].variables
    *parents, leaf = bias.path.split("/")
    branch = state["models"]["model"]
    for part in parents:
        branch = branch[part]
    branch[leaf] = corrupt(branch[leaf])
    before = np.asarray(keras.ops.convert_to_numpy(kernel.value)).copy()

    with pytest.raises(ValueError, match="Checkpoint shape or dtype differs"):
        _restore(learner, state)

    np.testing.assert_array_equal(keras.ops.convert_to_numpy(kernel.value), before)


def test_a_state_resumes_when_the_backend_stores_another_dtype_than_declared() -> None:
    """A run must be able to resume from the checkpoint it wrote itself.

    JAX stores a variable declared float64 as float32 unless x64 is enabled, so the state holds
    float32: compared with the declaration, it would be refused only once the run needs it back. The
    other backends store float64 as declared and must accept it just the same.
    """
    strategy = KerasDistributedStrategy()

    def build() -> Any:
        keras.backend.clear_session()
        return keras.Sequential([keras.Input((4,)), keras.layers.Dense(2, dtype="float64")])

    trained = build()
    state = strategy.state_dict({"model": trained})
    resumed = build()
    strategy.load_state_dict({"model": resumed}, {}, None, state)

    for restored, original in zip(resumed.variables, trained.variables, strict=True):
        assert restored.dtype == "float64"
        np.testing.assert_array_equal(keras.ops.convert_to_numpy(restored), keras.ops.convert_to_numpy(original))


def test_missing_optimizer_leaves_live_model_untouched(make_learner: Callable[..., Any]) -> None:
    """Refusing a partial checkpoint must not partially restore the weights."""
    state = _saved_state(make_learner())
    state["optimizers"].clear()
    learner = make_learner(seed=7)
    weight = learner.models["model"].variables[0]
    before = keras.ops.convert_to_numpy(weight).copy()
    with pytest.raises(ValueError, match="optimizer"):
        _restore(learner, state)
    np.testing.assert_array_equal(before, keras.ops.convert_to_numpy(weight))
