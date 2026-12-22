"""Tests for the Flax training-state callbacks and the resume helper.

The state a run is resumed from is produced by real collaborators here -- a learner generated from a
fixture configuration, its nnx optimizer and the single-device strategy -- because every part of the
payload only takes its final shape when those actually run.
"""

from __future__ import annotations

from collections.abc import Callable
from importlib.util import module_from_spec, spec_from_file_location
import logging
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import pytest

from flax import nnx
from structcast_model.base_trainer import SimpleDataProvider
from structcast_model.builders.flax import FlaxBuilder, FlaxLearnerBuilder
from structcast_model.flax.distributed import FlaxDistributedStrategy
from structcast_model.flax.trainer import (
    FlaxBestCriterion,
    FlaxTracker,
    FlaxTrainer,
    FlaxTrainingStateSaver,
    restore_training_state,
)
from structcast_model.loggers.base import NullLogger
from structcast_model.loggers.state_backends import load_checkpoint, save_checkpoint
from tests import FIXTURES_DIR

CFG_DIR = FIXTURES_DIR / "cfg" / "flax"

X = jnp.asarray([[1.0, 0.5, -0.5, 2.0], [0.0, 1.0, 1.0, -1.0]])
"""One fixed batch, as in the learner runtime tests."""

Y = jnp.asarray([[1.0, -1.0], [0.5, 0.25]])


@pytest.fixture(autouse=True)
def _clear_mesh() -> Any:
    """Unset the mesh a strategy activated, so it does not leak into unrelated tests.

    ``jax.set_mesh`` is process-wide, as in ``tests/flax/test_distributed``.
    """
    yield
    jax.set_mesh(None)


def _logged_warnings(caplog: pytest.LogCaptureFixture) -> list[str]:
    """Return the warnings this package logged, ignoring whatever jax, optax or mlflow logged."""
    return [
        record.message
        for record in caplog.records
        if record.levelno >= logging.WARNING and record.name.startswith("structcast_model")
    ]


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
    FlaxBuilder.from_path(CFG_DIR / "Linear.yaml")()(directory / "model.py")
    FlaxLearnerBuilder.from_path(CFG_DIR / "LinearLearner.yaml")()(directory / "learner.py")
    FlaxLearnerBuilder.from_path(CFG_DIR / "LinearLearner.yaml")(parameters={"DEFAULT": {"accumulate_gradients": 2}})(
        directory / "windowed.py"
    )
    # A growth interval of one so two clean steps actually move the scale: a scale that never left
    # its initial value would survive a resume that restored nothing at all.
    FlaxLearnerBuilder.from_path(CFG_DIR / "LinearLearner.yaml")(
        parameters={"DEFAULT": {"mixed_precision": {"scale": 1024.0, "growth_interval": 1}}}
    )(directory / "scaled.py")
    model_type = _load(directory / "model.py", "generated_model").Model
    learner_type = _load(directory / "learner.py", "generated_learner").Learner
    windowed_type = _load(directory / "windowed.py", "generated_windowed").Learner
    scaled_type = _load(directory / "scaled.py", "generated_scaled").Learner

    def _build(seed: int = 0, window: bool = False, scaled: bool = False) -> Any:
        """Build a learner over a model initialized from *seed*.

        With *window*, a `MultiSteps` of two; with *scaled*, a `DynamicScale` on its loss.
        """
        if scaled:
            return scaled_type(model_type(rngs=nnx.Rngs(seed)))
        return (windowed_type if window else learner_type)(model_type(rngs=nnx.Rngs(seed)))

    return _build


@pytest.fixture
def strategy() -> FlaxDistributedStrategy:
    """The single-device strategy every test here produces and places states through."""
    return FlaxDistributedStrategy(preset="single")


class _RecordingLogger(NullLogger):
    """Logger recording the state dictionaries and best values the callbacks produce."""

    def __init__(self) -> None:
        """Start with nothing recorded."""
        self.states: list[tuple[dict[str, Any], str]] = []
        self.metrics: list[tuple[str, float, int]] = []

    def publish_checkpoint(self, directory: Path, reference: str) -> None:
        """Capture both payloads while the staged files still exist."""
        self.states.append((load_checkpoint(directory, orbax=True), reference))

    def log_metric(self, name: str, value: float, step: int) -> None:
        """Record a logged best value."""
        self.metrics.append((name, value, step))


class _StateLogger(NullLogger):
    """Logger handing back one prepared state, standing in for a fetch from a tracking service."""

    def __init__(self, state: dict[str, Any]) -> None:
        """Remember the state to hand back."""
        self.state = state

    def download_checkpoint(self, reference: str, directory: Path) -> Path:
        """Download a checkpoint with the saved state under test."""
        save_checkpoint(directory, self.state, orbax=True)
        (directory / "manifest.json").write_text(
            '{"bests": [], "format": "orbax", "weights": "weights", "resume": "resume"}'
        )
        return directory


def _trainer(learner: Any, callbacks: list[Any]) -> FlaxTrainer:
    """Build a trainer running one batch per epoch through *learner*."""
    return FlaxTrainer(
        learner=learner,
        tracker=FlaxTracker.from_criteria(["loss"]),
        data=SimpleDataProvider(training_dataset=[{"x": X, "y": Y}]),
        callbacks=callbacks,
    )


def _saved_state(strategy: FlaxDistributedStrategy, learner: Any, **meta: Any) -> dict[str, Any]:
    """Produce the payload a saver would have written for *learner*, with *meta* merged in."""
    states = strategy.state_dict(dict(learner.models), learner.optimizers, learner.optimizer_models)
    states["grad_scalers"] = {}
    states["meta"] = {"epoch": 4, "step": 8, "update": 8, **meta}
    return states


def test_the_saver_writes_one_resumable_state_per_epoch(
    make_learner: Callable[..., Any], strategy: FlaxDistributedStrategy
) -> None:
    """A run resumes from the weights, the optimizer state and the loop counters together.

    The payload keys are the torch ones -- an empty `grad_scalers` slot included -- so a resume path
    reads the same shape whichever framework wrote the state.
    """
    recorder = _RecordingLogger()
    saver = FlaxTrainingStateSaver(logger=recorder, strategy=strategy, extra_meta={"seed": 42})

    _trainer(make_learner(), [saver]).fit(epochs=2)

    assert len({reference for _, reference in recorder.states}) == 2
    states, _ = recorder.states[-1]
    assert sorted(states) == ["grad_scalers", "meta", "models", "optimizers"]
    assert states["grad_scalers"] == {}
    assert states["meta"] == {"epoch": 2, "step": 2, "update": 2, "seed": 42}
    assert list(states["models"]) == ["model"]
    assert list(states["optimizers"]) == ["optimizer"]


def test_a_loss_scale_that_moved_comes_back_from_the_saved_state(
    make_learner: Callable[..., Any], strategy: FlaxDistributedStrategy
) -> None:
    """A float16 run carries its loss scale beside its weights, and a resume has to continue it.

    The scale converges on the largest factor the gradients tolerate, so a resume that restarted it
    at the configured value would spend those steps again -- and overflow through every one of them.
    It travels in the same `grad_scalers` slot the torch scaler states travel in, as the two numbers
    a `DynamicScale` carries, which is what keeps the slot JSON on the way out as it was when it was
    always empty.
    """
    recorder = _RecordingLogger()
    trained = make_learner(scaled=True)
    _trainer(trained, [FlaxTrainingStateSaver(logger=recorder, strategy=strategy)]).fit(epochs=2)
    saved, _ = recorder.states[-1]

    assert saved["grad_scalers"] == {"optimizer_dynamic_scale": {"scale": 2048.0, "fin_steps": 0}}

    resumed = make_learner(seed=7, scaled=True)
    restore_training_state(
        resume="whatever",
        strategy=strategy,
        models=resumed.models,
        learner=resumed,
        start_epoch=1,
        logger=_StateLogger(saved),
    )

    restored = resumed.grad_scalers["optimizer_dynamic_scale"]
    assert (float(restored.scale), int(restored.fin_steps)) == (2048.0, 0)
    # The dynamics themselves stay the ones the learner was rebuilt with, as optax's own do.
    assert restored.growth_interval == 1


def test_a_state_without_the_loss_scale_is_refused_before_anything_is_loaded(
    make_learner: Callable[..., Any], strategy: FlaxDistributedStrategy
) -> None:
    """A loss-scaled learner must not resume a state that carries no scale for it, nor half-resume it.

    Restarting the scale at its configured value would spend again the steps the saved run took to
    find it, overflowing through each one. The refusal must also come before the weights and the
    optimizer are written: a learner left holding the saved weights but its own scale and counters is
    neither the saved run nor a fresh one.
    """
    recorder = _RecordingLogger()
    _trainer(make_learner(), [FlaxTrainingStateSaver(logger=recorder, strategy=strategy)]).fit(epochs=1)
    saved, _ = recorder.states[-1]
    resumed = make_learner(seed=7, scaled=True)
    kernel = jnp.copy(resumed.models["model"].fc.kernel[...])

    with pytest.raises(ValueError, match="no loss scale for 'optimizer_dynamic_scale'"):
        restore_training_state(
            resume="whatever",
            strategy=strategy,
            models=resumed.models,
            learner=resumed,
            start_epoch=1,
            logger=_StateLogger(saved),
        )

    assert not jnp.array_equal(kernel, saved["models"]["model"]["fc"]["kernel"])
    assert jnp.array_equal(kernel, resumed.models["model"].fc.kernel[...])


def test_the_best_criterion_references_the_shared_epoch_checkpoint(
    make_learner: Callable[..., Any], strategy: FlaxDistributedStrategy
) -> None:
    """An improvement must reference the same weights saved for resume."""
    recorder = _RecordingLogger()
    monitors = FlaxBestCriterion.from_criteria([], ["loss"], ["loss"], recorder)

    assert [(monitor.target, monitor.mode) for monitor in monitors] == [("loss", "min")]

    saver = FlaxTrainingStateSaver(logger=recorder, strategy=strategy, bests=monitors)
    _trainer(make_learner(), [*monitors, saver]).fit(epochs=1)

    assert [(name, step) for name, _, step in recorder.metrics] == [("best_loss", 1)]
    (checkpoint,) = recorder.states
    payload, reference = checkpoint
    assert monitors[0].reference == reference
    assert list(payload["models"]) == ["model"]


def test_restoring_continues_the_run_the_saved_state_left_off(
    make_learner: Callable[..., Any], strategy: FlaxDistributedStrategy
) -> None:
    """A resumed run must continue the old one: same weights, same counters, next epoch.

    The counters matter as much as the weights: they are what every `on_update` consumer and save
    gate is indexed by, so a resume that restored the weights alone would count its next step as
    the first.
    """
    recorder = _RecordingLogger()
    trained = make_learner()
    _trainer(trained, [FlaxTrainingStateSaver(logger=recorder, strategy=strategy)]).fit(epochs=2)
    saved, _ = recorder.states[-1]

    resumed = make_learner(seed=7)
    epoch = restore_training_state(
        resume="whatever",
        strategy=strategy,
        models=resumed.models,
        learner=resumed,
        start_epoch=1,
        logger=_StateLogger(saved),
    )

    assert epoch == 3
    assert jnp.array_equal(resumed.models["model"].fc.kernel[...], trained.models["model"].fc.kernel[...])
    assert nnx.state(resumed.optimizers["optimizer"]).step[...] == nnx.state(trained.optimizers["optimizer"]).step[...]
    # The trainer views delegate to the learner, so the counts the meta carried continue too.
    resumed_trainer = _trainer(resumed, [])
    assert (resumed_trainer.step, resumed_trainer.update) == (2, 2)


def test_restoring_rebaselines_the_update_detection_of_a_windowed_learner(
    make_learner: Callable[..., Any], strategy: FlaxDistributedStrategy
) -> None:
    """The first post-resume step of a mid-window run must not misfire `has_updated`.

    Both counts are seeded from the meta, while the window's own phase rides along in the restored
    optimizer state: detection compares the count across each update, so the resumed run keeps
    accumulating into the window the saved one left open instead of restarting it.
    """
    recorder = _RecordingLogger()
    trained = make_learner(window=True)
    _trainer(trained, [FlaxTrainingStateSaver(logger=recorder, strategy=strategy)]).fit(epochs=2)
    saved, _ = recorder.states[-1]
    assert saved["meta"] == {"epoch": 2, "step": 2, "update": 1}

    resumed = make_learner(seed=7, window=True)
    epoch = restore_training_state(
        resume="whatever",
        strategy=strategy,
        models=resumed.models,
        learner=resumed,
        start_epoch=1,
        logger=_StateLogger(saved),
    )

    assert epoch == 3
    assert (resumed.steps, resumed.updates) == (2, 1)
    resumed.training_step(x=X, y=Y)
    # Step 3 buffers: the restored window of two closes on step 4, not on a restarted clock.
    assert resumed.has_updated is False
    assert (resumed.steps, resumed.updates) == (3, 1)
    resumed.training_step(x=X, y=Y)
    assert resumed.has_updated is True
    assert (resumed.steps, resumed.updates) == (4, 2)


def test_the_saved_epoch_overrides_start_epoch_and_says_so(
    make_learner: Callable[..., Any], strategy: FlaxDistributedStrategy, caplog: pytest.LogCaptureFixture
) -> None:
    """Resuming into a different epoch silently would misalign every schedule the run reports."""
    learner = make_learner()

    with caplog.at_level(logging.INFO, logger="structcast_model.flax.trainer"):
        epoch = restore_training_state(
            resume="whatever",
            strategy=strategy,
            models=learner.models,
            learner=learner,
            start_epoch=9,
            logger=_StateLogger(_saved_state(strategy, learner)),
        )

    assert epoch == 5
    assert "Ignoring --start-epoch 9" in caplog.text


def test_an_optimizer_rebuilt_differently_warns_naming_the_segment(
    make_learner: Callable[..., Any], strategy: FlaxDistributedStrategy, caplog: pytest.LogCaptureFixture
) -> None:
    """A rebuilt optimizer must be reported, not accepted in silence.

    optax rebuilds `tx` from configuration, so a swapped schedule restores cleanly and continues the
    new one from the old step count: the loader says so rather than refusing.
    """
    learner = make_learner()
    state = _saved_state(strategy, learner, optimizer_hashes={"optimizer": "saved-digest"})

    with caplog.at_level(logging.WARNING):
        restore_training_state(
            resume="whatever",
            strategy=strategy,
            models=learner.models,
            learner=learner,
            start_epoch=1,
            logger=_StateLogger(state),
            optimizer_hashes={"optimizer": "rebuilt-digest"},
        )

    assert 'segment "optimizer"' in caplog.text


def test_a_state_saved_from_another_configuration_warns(
    make_learner: Callable[..., Any], strategy: FlaxDistributedStrategy, caplog: pytest.LogCaptureFixture
) -> None:
    """Restoring arrays into another model, learner or shape configuration must be reported.

    The digest is recorded exactly so a resume can say so; a mismatch warns rather than refuses,
    because restoring what still lines up is how a run is continued with a widened input.
    """
    learner = make_learner()
    state = _saved_state(strategy, learner, config_hash="saved-digest")

    def _restore(config_hash: str) -> None:
        """Resume the prepared state as a run built from *config_hash* would."""
        restore_training_state(
            resume="whatever",
            strategy=strategy,
            models=learner.models,
            learner=learner,
            start_epoch=1,
            logger=_StateLogger(state),
            config_hash=config_hash,
        )

    with caplog.at_level(logging.WARNING):
        _restore("rebuilt-digest")

    assert "different model, learner or shape configuration" in caplog.text

    caplog.clear()
    with caplog.at_level(logging.WARNING):
        _restore("saved-digest")

    assert _logged_warnings(caplog) == []


@pytest.mark.parametrize(
    "hashes", [None, {"optimizer": "saved-digest"}], ids=["state-without-hashes", "matching-hashes"]
)
def test_an_unchanged_optimizer_resumes_without_a_warning(
    make_learner: Callable[..., Any],
    strategy: FlaxDistributedStrategy,
    hashes: dict[str, str] | None,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """States written before the hashes existed, and runs that changed nothing, must stay quiet."""
    learner = make_learner()
    state = _saved_state(strategy, learner, **({} if hashes is None else {"optimizer_hashes": hashes}))

    with caplog.at_level(logging.WARNING):
        restore_training_state(
            resume="whatever",
            strategy=strategy,
            models=learner.models,
            learner=learner,
            start_epoch=1,
            logger=_StateLogger(state),
            optimizer_hashes={"optimizer": "saved-digest"},
        )

    assert _logged_warnings(caplog) == []
