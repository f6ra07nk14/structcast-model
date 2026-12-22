"""Runtime tests for the learner modules `KerasLearnerBuilder` generates.

The generated script is exec'd from a file, the way a run would import it, and driven with real
Keras models on whichever backend `KERAS_BACKEND` selects (the conftest defaults it to tensorflow):
one backend-neutral learner has to train identically on all three, and everything asserted here --
who owns which variables, when an update lands, what an inference step touches -- is only decided
when the emitted code actually runs.

The loss assertions reuse one fixed batch. A moving batch hides a dead optimizer: the loss wanders
on its own and a step that updates nothing still produces a plausible-looking curve.
"""

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from shutil import copytree
from types import ModuleType
from typing import Any

import numpy as np
import pytest

import keras
from structcast_model.base_trainer import BaseInfo, Learner, SimpleDataProvider
from structcast_model.builders.keras import KerasBuilder, KerasLearnerBuilder
from structcast_model.keras import KerasDistributedStrategy, KerasTrainingStateSaver, restore_training_state
from structcast_model.keras.trainer import KerasBestCriterion, KerasTracker, KerasTrainer, initial_model
from structcast_model.loggers.base import NullLogger
from structcast_model.loggers.state_backends import KerasStateBackend
from structcast_model.utils.base import load_any
from tests import FIXTURES_DIR

CFG_DIR = FIXTURES_DIR / "cfg" / "keras"
MODEL_YAML = CFG_DIR / "Linear.yaml"
LEARNER_YAML = CFG_DIR / "LinearLearner.yaml"
SEGMENTS_YAML = CFG_DIR / "TwoSegmentLearner.yaml"

X = np.asarray([[1.0, 0.5, -0.5, 2.0], [0.0, 1.0, 1.0, -1.0]], dtype="float32")
"""One fixed batch, so a loss that moves can only be the optimizer's doing."""

Y = np.asarray([[1.0, -1.0], [0.5, 0.25]], dtype="float32")

BATCH = {"x": X, "y": Y}


def _load(path: Path, name: str) -> ModuleType:
    """Load a generated module by file path, the way a configuration does: not by import name."""
    spec = spec_from_file_location(name, path)
    assert spec is not None
    assert spec.loader is not None
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _model_type(tmp_path: Path) -> Any:
    """Generate the tiny linear layer the learner fixtures are written against."""
    KerasBuilder.from_path(MODEL_YAML)()(tmp_path / "model.py")
    return _load(tmp_path / "model.py", "generated_model").Model


def _models(tmp_path: Path, count: int = 1) -> list[Any]:
    """Build *count* seeded copies of the fixture model, the way the training CLI builds them."""
    model_type = _model_type(tmp_path)
    models = []
    for seed in range(count):
        keras.utils.set_random_seed(seed)
        models.append(initial_model(model_type(), {"x": (4,)}))
    return models


def _learner_type(tmp_path: Path, path: Path = LEARNER_YAML, name: str = "learner", **kwargs: Any) -> Any:
    """Generate a learner from a fixture configuration and return its class."""
    KerasLearnerBuilder.from_path(path)(**kwargs)(tmp_path / f"{name}.py")
    return _load(tmp_path / f"{name}.py", f"generated_{name}").Learner


def _values(variables: Any) -> list[np.ndarray]:
    """Read the host-side values of variables (or tensors), in the order they were given."""
    return [np.asarray(keras.ops.convert_to_numpy(getattr(v, "value", v))) for v in variables]


def _moved(before: list[np.ndarray], after: list[np.ndarray]) -> float:
    """Return the largest absolute change between two reads of the same variables."""
    return max(float(np.abs(a - b).max()) for a, b in zip(before, after, strict=True))


class _MovementRecorder:
    """Records, per training step the trainer runs, whether the watched variables moved."""

    def __init__(self, variables: Any) -> None:
        """Read the values the first step is compared against."""
        self.variables = variables
        self.previous = _values(variables)
        self.moved: list[bool] = []

    def on_training_step_end(self, info: BaseInfo) -> None:
        """Record whether the step that just ended moved the variables."""
        current = _values(self.variables)
        self.moved.append(_moved(self.previous, current) > 0.0)
        self.previous = current


EMA_OPTIMIZER = [
    "_obj_",
    {"_addr_": "keras.optimizers.SGD"},
    {"_call_": {"learning_rate": 0.1, "use_ema": True, "ema_momentum": 0.5}},
]
"""An averaging optimizer, which is the only way a Keras learner declares an EMA at all."""


def _averaged(tmp_path: Path, name: str, **fields: Any) -> Any:
    """Generate the linear learner over `EMA_OPTIMIZER`, with any extra learner fields merged in."""
    raw = {**load_any(LEARNER_YAML), **fields}
    raw["LEARNERS"][0]["OPTIMIZER"] = EMA_OPTIMIZER
    KerasLearnerBuilder(raw=raw, current_path=str(LEARNER_YAML))()(tmp_path / f"{name}.py")
    return _load(tmp_path / f"{name}.py", f"{name}_learner").Learner


def _averages(learner: Any) -> list[np.ndarray]:
    """Read the moving averages the segment's inner optimizer keeps, in trainable-variable order."""
    optimizer = learner.optimizers["optimizer"]
    inner = getattr(optimizer, "inner_optimizer", optimizer)
    return _values(inner._model_variables_moving_average)


def _squared_error(variables: list[np.ndarray]) -> float:
    """The loss the fixture flow reports for one `[kernel, bias]` pair, computed on the host.

    The fixture model is a single `keras.layers.Dense`, so the expected value goes through neither
    the generated code nor the swap it runs: it is what those weights mean.
    """
    kernel, bias = variables
    return float(np.mean((X @ kernel + bias - Y) ** 2))


def _sgd_step(model: Any, learning_rate: float) -> tuple[np.ndarray, np.ndarray]:
    """Return the kernel and bias one plain SGD step on the fixed batch should produce.

    The fixture model is a single `keras.layers.Dense`, so the expected update is analytic: it goes
    through neither the generated code, nor the optimizer, nor the adapter.
    """
    kernel, bias = _values(model.trainable_variables)
    difference = X @ kernel + bias - Y
    scale = 2.0 / difference.size
    return kernel - learning_rate * scale * (X.T @ difference), bias - learning_rate * scale * difference.sum(axis=0)


def test_generated_learner_satisfies_the_trainer_learner_protocol(tmp_path: Path) -> None:
    """The trainer drives learners through the protocol only, so a missing member breaks every run."""
    learner = _learner_type(tmp_path)(*_models(tmp_path))

    assert learner.outputs == ["loss"]
    assert learner.optimizer_models == {"optimizer": ["model"]}
    assert learner.learning_rates == {"optimizer": pytest.approx(0.1)}
    assert isinstance(learner, Learner)


def test_training_step_lowers_the_loss_it_reports_and_moves_the_weights(tmp_path: Path) -> None:
    """Three steps on one batch must bring the reported loss down and actually move a kernel.

    A learner that differentiated the wrong variables, or handed the adapter a segment whose
    variables belong to a copy of the model, still returns finite losses -- they just would not move.
    """
    model = _models(tmp_path)[0]
    learner = _learner_type(tmp_path)(model)
    before = _values(model.trainable_variables)

    losses = []
    for _ in range(3):
        losses.append(float(keras.ops.convert_to_numpy(learner.training_step(**BATCH)["loss"])))
        assert learner.has_updated is True

    assert losses == sorted(losses, reverse=True)
    assert _moved(before, _values(model.trainable_variables)) > 0.0


def test_the_flows_and_the_built_steps_take_the_batch_by_name(tmp_path: Path) -> None:
    """Everything under `training_step` is called with keyword arguments, on every backend.

    The adapters spread the batch over the flow's own parameters, and the MirroredStrategy wrapper
    forwards the same keywords into `strategy.run`: a flow taking one mapping would fail there,
    inside a traced graph and a process away from the learner, rather than here.
    """
    learner = _learner_type(tmp_path)(_models(tmp_path)[0])

    loss, criteria = learner._flow_optimizer(**BATCH)

    assert sorted(criteria) == ["loss"]
    assert float(keras.ops.convert_to_numpy(loss)) == float(keras.ops.convert_to_numpy(criteria["loss"]))
    assert sorted(learner._training_step(**BATCH)) == ["loss"]
    assert sorted(learner._inference_step(**BATCH)) == ["loss"]
    with pytest.raises(TypeError):
        learner._flow_optimizer(BATCH)


def test_each_optimizer_moves_only_the_models_it_owns(tmp_path: Path) -> None:
    """Two segments, two variable lists: each optimizer applies its own rate to its own variables.

    The first optimizer owns two models and the second owns one; a variable list that leaked into
    the other segment would show up as the wrong rate on the wrong model.
    """
    models = _models(tmp_path, 3)
    expected = [_sgd_step(models[0], 0.1), _sgd_step(models[1], 0.1), _sgd_step(models[2], 0.01)]
    learner = _learner_type(tmp_path, SEGMENTS_YAML, name="segments")(*models)

    criteria = learner.training_step(**BATCH)

    assert sorted(criteria) == ["loss_ab", "loss_c"]
    for model, (kernel, bias) in zip(models, expected, strict=True):
        actual_kernel, actual_bias = _values(model.trainable_variables)
        assert np.allclose(actual_kernel, kernel, atol=1e-6)
        assert np.allclose(actual_bias, bias, atol=1e-6)


def test_accumulated_gradients_reach_the_optimizer_and_has_updated_detects_the_apply(tmp_path: Path) -> None:
    """`gradient_accumulation_steps: 3` in the OPTIMIZER pattern is the window, and the learner detects it.

    Keras accumulates the gradients and gates the apply inside `optimizer.apply`, so the variables
    may only move on every third step; the learner reads the optimizer's public `iterations` back
    after each step -- pinned here against the applies that actually landed, so a Keras release
    where the property counted something else (the raw call count, or a window ahead of the apply)
    fails loudly -- and `has_updated` must answer False on the two buffering steps and True exactly
    when the step that just ran landed the apply.
    """
    model = _models(tmp_path)[0]
    learner = _learner_type(tmp_path, name="accumulated", parameters={"DEFAULT": {"accumulate_gradients": 3}})(model)
    optimizer = learner.optimizers["optimizer"]
    before = _values(model.trainable_variables)

    assert optimizer.gradient_accumulation_steps == 3
    for _ in range(2):
        learner.training_step(**BATCH)
        assert learner.has_updated is False
        assert _moved(before, _values(model.trainable_variables)) == 0.0
        assert int(keras.ops.convert_to_numpy(optimizer.iterations)) == 0

    learner.training_step(**BATCH)

    assert learner.has_updated is True
    assert _moved(before, _values(model.trainable_variables)) > 0.0
    assert (learner.steps, learner.updates) == (3, 1)
    assert int(keras.ops.convert_to_numpy(optimizer.iterations)) == 1


def test_the_trainer_update_counter_counts_real_optimizer_applies(tmp_path: Path) -> None:
    """Driven by the trainer, a window of two moves the variables -- and the counter -- every second step.

    `BaseInfo.update` feeds every `on_update` consumer, so it has to count optimizer applies, not
    steps: 2 over an epoch of 4 steps, as the torch and flax learners report.
    """
    model = _models(tmp_path)[0]
    learner = _learner_type(tmp_path, name="gated", parameters={"DEFAULT": {"accumulate_gradients": 2}})(model)
    recorder = _MovementRecorder(model.trainable_variables)
    trainer = KerasTrainer(
        learner=learner,
        tracker=KerasTracker.from_criteria(["loss"]),
        data=SimpleDataProvider(training_dataset=[BATCH] * 4),
        callbacks=[recorder],
    )

    trainer.fit(epochs=1)

    assert recorder.moved == [False, True, False, True]
    assert trainer.update == 2


def test_two_accumulation_windows_in_one_learner_are_rejected_at_construction(tmp_path: Path) -> None:
    """`update` answers for the whole learner, so its optimizers must agree on one window.

    The first optimizer's counter is the learner's clock; a second segment on another window would
    be mis-gated silently, so the generated `__init__` refuses instead, naming both values
    (a ValueError, since generated scripts import no builder errors).
    """
    raw = load_any(SEGMENTS_YAML)
    raw["LEARNERS"][0]["OPTIMIZER"][2]["_call_"]["gradient_accumulation_steps"] = 2
    raw["LEARNERS"][1]["OPTIMIZER"][2]["_call_"]["gradient_accumulation_steps"] = 3
    KerasLearnerBuilder(raw=raw, current_path=str(SEGMENTS_YAML))()(tmp_path / "windows.py")
    models = _models(tmp_path, 3)

    with pytest.raises(ValueError, match=r"\[2, 3\]"):
        _load(tmp_path / "windows.py", "windows_learner").Learner(*models)


def test_the_optimizer_pattern_carries_the_clipping_that_replaces_clip(tmp_path: Path) -> None:
    """A Keras optimizer clips its own gradients, which is why the learner schema rejects `CLIP`.

    The rejection only helps if the substitute it names actually arrives: the OPTIMIZER pattern is
    emitted as written, so a builder that reformatted its keyword arguments would drop the clipping
    silently and the guidance would send readers to a dead end.
    """
    raw = load_any(LEARNER_YAML)
    raw["LEARNERS"][0]["OPTIMIZER"] = [
        "_obj_",
        {"_addr_": "keras.optimizers.SGD"},
        {"_call_": {"learning_rate": 0.1, "global_clipnorm": 1.0}},
    ]
    KerasLearnerBuilder(raw=raw, current_path=str(LEARNER_YAML))()(tmp_path / "clipped.py")
    model = _models(tmp_path)[0]

    learner = _load(tmp_path / "clipped.py", "clipped_learner").Learner(model)

    assert learner.optimizers["optimizer"].global_clipnorm == pytest.approx(1.0)


def test_float16_mixed_precision_wraps_every_optimizer_and_still_trains(tmp_path: Path) -> None:
    """A float16 policy needs the loss scaled, which is the `LossScaleOptimizer` `prepare` wraps in.

    The wrapper replaces the optimizer object, so a learner that reported the one it constructed
    would hand the trainer -- and later the checkpoints -- an optimizer that never applied anything.
    The global policy is left alone on purpose: setting it is the training CLI's job, before the
    models are built, and the wrapping must not depend on it.
    """
    raw = {**load_any(LEARNER_YAML), "MIXED_PRECISION": True, "MIXED_PRECISION_TYPE": "float16"}
    KerasLearnerBuilder(raw=raw, current_path=str(LEARNER_YAML))()(tmp_path / "scaled.py")
    model = _models(tmp_path)[0]
    learner = _load(tmp_path / "scaled.py", "scaled_learner").Learner(model)

    assert isinstance(learner.optimizers["optimizer"], keras.optimizers.LossScaleOptimizer)
    # The rate is the inner optimizer's, which the wrapper delegates to; a NaN here would log NaN.
    assert learner.learning_rates == {"optimizer": pytest.approx(0.1)}

    losses = [float(keras.ops.convert_to_numpy(learner.training_step(**BATCH)["loss"])) for _ in range(3)]

    assert losses[-1] < losses[0]


def test_float16_skip_steps_are_reported_truthfully_by_has_updated(tmp_path: Path) -> None:
    """`has_updated` is detection, not prediction: a loss-scale skip must read back as False.

    Under a float16 policy the `LossScaleOptimizer` drops the apply when the scaled gradients
    overflow, and the inner optimizer's counter freezes. A pre-step prediction could not foresee
    the overflow but the post-step counter read asks
    after the answer exists: `steps` still counts every batch, `updates` counts
    only the applies that landed, and `has_updated` must agree, step by step, with whether the
    variables actually moved. The huge initial scale guarantees the very first steps skip.
    """
    policy = keras.mixed_precision.global_policy()
    keras.mixed_precision.set_global_policy("mixed_float16")
    try:
        model = _models(tmp_path)[0]
        raw = {
            **load_any(LEARNER_YAML),
            "MIXED_PRECISION": {"initial_scale": 2.0**40},
            "MIXED_PRECISION_TYPE": "float16",
        }
        KerasLearnerBuilder(raw=raw, current_path=str(LEARNER_YAML))()(tmp_path / "skipping.py")
        learner = _load(tmp_path / "skipping.py", "skipping_learner").Learner(model)

        flags, moves = [], []
        for _ in range(40):
            before = _values(model.trainable_variables)
            learner.training_step(**BATCH)
            flags.append(learner.has_updated)
            moves.append(_moved(before, _values(model.trainable_variables)) > 0.0)
    finally:
        keras.mixed_precision.set_global_policy(policy)

    assert flags[0] is False
    assert True in flags
    assert flags == moves
    assert learner.steps == 40
    assert learner.updates == sum(moves)


def test_a_wrapped_optimizer_still_counts_on_its_accumulation_window(tmp_path: Path) -> None:
    """Loss scaling and accumulation compose, and the clock stays the wrapped inner optimizer's.

    `prepare` replaces the optimizer with a `LossScaleOptimizer`, so the counter the learner reads
    has to be the wrapped one's: the wrapper's own call count would report an update on every step,
    and the raw call count three times too many. The scale is small enough that nothing overflows,
    which leaves the accumulation window as the only thing that can gate an update -- and the flags
    are compared with the variables actually moving, the same agreement a loss-scale skip has to
    keep.
    """
    policy = keras.mixed_precision.global_policy()
    keras.mixed_precision.set_global_policy("mixed_float16")
    try:
        model = _models(tmp_path)[0]
        raw = {**load_any(LEARNER_YAML), "MIXED_PRECISION": {"initial_scale": 128.0}, "MIXED_PRECISION_TYPE": "float16"}
        KerasLearnerBuilder(raw=raw, current_path=str(LEARNER_YAML))(
            parameters={"DEFAULT": {"accumulate_gradients": 3}}
        )(tmp_path / "scaled_window.py")
        learner = _load(tmp_path / "scaled_window.py", "scaled_window_learner").Learner(model)

        flags, moves, counts = [], [], []
        for _ in range(6):
            before = _values(model.trainable_variables)
            learner.training_step(**BATCH)
            flags.append(learner.has_updated)
            moves.append(_moved(before, _values(model.trainable_variables)) > 0.0)
            counts.append(learner.updates)
    finally:
        keras.mixed_precision.set_global_policy(policy)

    assert isinstance(learner.optimizers["optimizer"], keras.optimizers.LossScaleOptimizer)
    assert flags == [False, False, True, False, False, True]
    assert flags == moves
    assert counts == [0, 0, 1, 1, 1, 2]
    assert learner.steps == 6


def test_inference_step_reports_the_criteria_and_mutates_nothing(tmp_path: Path) -> None:
    """Evaluation must be repeatable and must not train.

    Neither the model variables nor the optimizer's own state may move: an inference step that
    stepped the optimizer would leave the weights alone on this fixture and only surface later, as a
    schedule that drifted for no reason.
    """
    model = _models(tmp_path)[0]
    learner = _learner_type(tmp_path)(model)
    optimizer = learner.optimizers["optimizer"]
    before, optimizer_before = _values(model.trainable_variables), _values(optimizer.variables)

    first = learner.inference_step(**BATCH)
    second = learner.inference_step(**BATCH)

    assert sorted(first) == ["loss"]
    assert float(keras.ops.convert_to_numpy(first["loss"])) == float(keras.ops.convert_to_numpy(second["loss"]))
    assert _moved(before, _values(model.trainable_variables)) == 0.0
    assert _moved(optimizer_before, _values(optimizer.variables)) == 0.0

    learner.training_step(**BATCH)

    # ... and a training step does move both, so the comparisons above can fail.
    assert _moved(before, _values(model.trainable_variables)) > 0.0
    assert _moved(optimizer_before, _values(optimizer.variables)) > 0.0


def test_inference_step_evaluates_the_average_the_optimizer_keeps(tmp_path: Path) -> None:
    """With `use_ema` on, evaluation has to read the average, and the step has to see the swap.

    Keras blends the average into the optimizer and only writes it into the weights when training
    ends, so an inference step left alone measures the trained model where the run asked for the
    averaged one it means to ship -- a gap that never surfaces as an error, only as validation
    numbers belonging to the wrong weights. The step is warmed before the weights and the average
    diverge, so a step holding its variables from its first run -- which is what compiling one does
    unless they are threaded through it -- would answer with what it started from rather than with
    what the swap put underneath it.
    """
    model = _models(tmp_path)[0]
    learner = _averaged(tmp_path, "averaged")(model)
    learner.inference_step(**BATCH)
    for _ in range(3):
        learner.training_step(**BATCH)
    weights, averages = _values(model.trainable_variables), _averages(learner)

    loss = float(keras.ops.convert_to_numpy(learner.inference_step(**BATCH)["loss"]))

    assert _moved(weights, averages) > 0.0
    assert loss == pytest.approx(_squared_error(averages), rel=1e-5)
    assert loss != pytest.approx(_squared_error(weights), rel=1e-5)
    # The swap is a loan: training continues from the weights it paused on, to the bit, or every
    # evaluation quietly perturbs the run it is only supposed to measure.
    assert _moved(weights, _values(model.trainable_variables)) == 0.0
    assert _moved(averages, _averages(learner)) == 0.0


def test_a_failing_inference_flow_still_puts_the_trained_weights_back(tmp_path: Path) -> None:
    """The average is swapped in under a `try`/`finally`, so a raising flow cannot strand it.

    An out-of-memory evaluation is a recoverable event for a trainer -- it can log it and go on --
    but a model left holding its own average would train from there, and the failure would be
    remembered as a loss curve that jumped for no reason.
    """
    model = _models(tmp_path)[0]
    learner = _averaged(tmp_path, "raising")(model)
    for _ in range(3):
        learner.training_step(**BATCH)
    weights, averages = _values(model.trainable_variables), _averages(learner)

    seen: list[list[np.ndarray]] = []

    def explode(**batch: Any) -> dict[str, Any]:
        """Fail the way an evaluation batch that does not fit does, once the average is in place."""
        seen.append(_values(model.trainable_variables))
        raise RuntimeError("out of memory")

    learner._inference_step = explode
    with pytest.raises(RuntimeError, match="out of memory"):
        learner.inference_step(**BATCH)

    assert _moved(seen[0], averages) == 0.0
    assert _moved(weights, _values(model.trainable_variables)) == 0.0
    assert _moved(averages, _averages(learner)) == 0.0


def test_a_loss_scaled_learner_evaluates_the_inner_optimizers_average(tmp_path: Path) -> None:
    """`use_ema` lives on the inner optimizer, so the swap has to reach through the wrapper.

    `keras.optimizers.LossScaleOptimizer` refuses `use_ema` outright and keeps no average of its
    own, so a swap reading the optimizer the learner reports would find nothing to swap and
    evaluate the raw weights -- the very failure this exists to remove, reappearing only under a
    float16 policy, where it would be least likely to be noticed.
    """
    model = _models(tmp_path)[0]
    learner = _averaged(
        tmp_path, "scaled_average", MIXED_PRECISION={"initial_scale": 128.0}, MIXED_PRECISION_TYPE="float16"
    )(model)
    for _ in range(3):
        learner.training_step(**BATCH)
    weights, averages = _values(model.trainable_variables), _averages(learner)

    loss = float(keras.ops.convert_to_numpy(learner.inference_step(**BATCH)["loss"]))

    assert isinstance(learner.optimizers["optimizer"], keras.optimizers.LossScaleOptimizer)
    assert _moved(weights, averages) > 0.0
    assert loss == pytest.approx(_squared_error(averages), rel=1e-5)
    assert _moved(weights, _values(model.trainable_variables)) == 0.0
    assert _moved(averages, _averages(learner)) == 0.0


def test_inference_before_the_first_update_reads_the_weights_it_was_given(tmp_path: Path) -> None:
    """A validation pass before any training must measure the model, not an average that has none.

    `Trainer.evaluate()` on a fresh learner is an ordinary thing to run -- a baseline, a smoke test,
    a resume that evaluates first -- and Keras zero-initializes the average, so a swap that did not
    check would hand the flow an all-zero model and report a number belonging to nothing.
    """
    model = _models(tmp_path)[0]
    learner = _averaged(tmp_path, "unstarted")(model)
    weights = _values(model.trainable_variables)

    loss = float(keras.ops.convert_to_numpy(learner.inference_step(**BATCH)["loss"]))

    assert loss == pytest.approx(_squared_error(weights), rel=1e-5)
    assert _moved(weights, _values(model.trainable_variables)) == 0.0


def test_inference_step_sees_what_the_last_training_step_wrote(tmp_path: Path) -> None:
    """The steps share the models, so validation reads the weights the last update produced.

    An inference step that captured its variables once -- which is what compiling one does unless
    they are threaded through it -- would keep reporting the criteria of the weights it first ran
    on, a validation curve that never moves.
    """
    model = _models(tmp_path)[0]
    learner = _learner_type(tmp_path)(model)

    before = float(keras.ops.convert_to_numpy(learner.inference_step(**BATCH)["loss"]))
    for _ in range(3):
        learner.training_step(**BATCH)
    after = float(keras.ops.convert_to_numpy(learner.inference_step(**BATCH)["loss"]))

    assert after < before


def test_validation_holds_the_average_across_batches_and_restores_after_failure(tmp_path: Path) -> None:
    """Callbacks see the same average as each validation step, even when evaluation is interrupted."""
    model = _models(tmp_path)[0]
    learner = _averaged(tmp_path, "stage")(model)
    for _ in range(3):
        learner.training_step(**BATCH)
    weights, averages = _values(model.trainable_variables), _averages(learner)

    def batches() -> Any:
        for _ in range(2):
            assert _moved(averages, _values(model.trainable_variables)) == 0.0
            yield BATCH
        raise RuntimeError("dataset interrupted")

    trainer = KerasTrainer(
        learner=learner, tracker=KerasTracker.from_criteria(["loss"]), data=SimpleDataProvider(training_dataset=[BATCH])
    )
    with pytest.raises(RuntimeError, match="dataset interrupted"):
        trainer.evaluate(batches())
    assert _moved(weights, _values(model.trainable_variables)) == 0.0
    assert _moved(averages, _averages(learner)) == 0.0


@pytest.mark.parametrize("poisoned", [0, 2])
def test_only_the_first_optimizer_controls_the_clock_when_one_segment_skips(tmp_path: Path, poisoned: int) -> None:
    """A nonfinite gradient in one segment leaves the other optimizer free to apply."""
    raw = {**load_any(SEGMENTS_YAML), "MIXED_PRECISION": {"initial_scale": 1.0}, "MIXED_PRECISION_TYPE": "float16"}
    KerasLearnerBuilder(raw=raw, current_path=str(SEGMENTS_YAML))()(tmp_path / "scaled.py")
    models = _models(tmp_path, 3)
    weight = models[poisoned].trainable_variables[0]
    weight.assign(np.full(weight.shape, np.nan, dtype="float32"))
    learner = _load(tmp_path / "scaled.py", "scaled").Learner(*models)
    learner.training_step(**BATCH)
    counts = [int(keras.ops.convert_to_numpy(o.inner_optimizer.iterations)) for o in learner.optimizers.values()]
    assert counts == ([0, 1] if poisoned == 0 else [1, 0])
    assert learner.updates == counts[0]
    assert learner.has_updated == bool(counts[0])


def test_checkpoint_weights_match_ema_and_resume_continues_raw_updates(tmp_path: Path) -> None:
    """An exported average and an exact next training step must use the same epoch snapshot."""

    class Recorder(NullLogger):
        def publish_checkpoint(self, directory: Path, reference: str) -> None:
            copytree(directory, tmp_path / "saved")

    keras.backend.clear_session()
    learner_type = _averaged(tmp_path, "checkpoint")
    model = _models(tmp_path)[0]
    learner = learner_type(model)
    strategy = KerasDistributedStrategy()
    logger = Recorder()
    trainer = KerasTrainer(
        learner=learner,
        tracker=KerasTracker.from_criteria(["loss"]),
        data=SimpleDataProvider(training_dataset=[BATCH] * 3),
        callbacks=[KerasTrainingStateSaver(logger=logger, strategy=strategy)],
    )
    trainer.fit(epochs=1)
    expected = _averages(learner)
    learner.training_step(**BATCH)
    keras.backend.clear_session()
    fresh = _models(tmp_path)[0]
    resumed = learner_type(fresh)
    weights = KerasStateBackend().load(tmp_path / "saved" / "weights.npz")
    strategy.load_state_dict(resumed.models, {}, None, weights)
    assert _moved(expected, _values(fresh.trainable_variables)) == 0.0
    restore_training_state(
        resume=str(tmp_path / "saved"),
        strategy=strategy,
        models=resumed.models,
        learner=resumed,
        start_epoch=1,
        logger=logger,
    )
    resumed.training_step(**BATCH)
    assert _moved(_values(model.trainable_variables), _values(fresh.trainable_variables)) == 0.0
    assert _moved(_averages(learner), _averages(resumed)) == 0.0


def test_the_best_validation_score_belongs_to_the_weights_the_checkpoint_ships(tmp_path: Path) -> None:
    """The validated weights are the saved ones, and the resume data keeps the weights training stepped.

    An averaging run ships the optimizer's average as its inference weights, so the validation number
    that decides whether an epoch is the best has to be measured on that average: a validation stage
    whose every step swapped once more would score the raw weights and rank checkpoints by a number
    belonging to weights nobody saved. The raw weights still travel in the resume data, or the next
    run would continue from the average instead of from where the optimizer left off.

    Two epochs, because each validation stage has to swap the average in again: a stage that took the
    first one's swap for its own would score the raw weights from the second epoch on.
    """

    class Recorder(NullLogger):
        def publish_checkpoint(self, directory: Path, reference: str) -> None:
            copytree(directory, tmp_path / "saved", dirs_exist_ok=True)

    keras.backend.clear_session()
    learner_type = _averaged(tmp_path, "validated")
    model = _models(tmp_path)[0]
    learner = learner_type(model)
    strategy = KerasDistributedStrategy()
    logger = Recorder()
    best = KerasBestCriterion(target="val_loss", save=True)
    KerasTrainer(
        learner=learner,
        tracker=KerasTracker.from_criteria(["loss"]),
        data=SimpleDataProvider(training_dataset=[BATCH] * 3, validation_dataset=[BATCH]),
        callbacks=[best, KerasTrainingStateSaver(logger=logger, strategy=strategy, bests=[best])],
    ).fit(epochs=2)
    keras.backend.clear_session()
    shipped = _models(tmp_path)[0]
    resumed = learner_type(shipped)
    strategy.load_state_dict(resumed.models, {}, None, KerasStateBackend().load(tmp_path / "saved" / "weights.npz"))

    assert best.value == pytest.approx(_squared_error(_values(shipped.trainable_variables)), rel=1e-5)
    assert best.value != pytest.approx(_squared_error(_values(model.trainable_variables)), rel=1e-5)
    restore_training_state(
        resume=str(tmp_path / "saved"),
        strategy=strategy,
        models=resumed.models,
        learner=resumed,
        start_epoch=1,
        logger=logger,
    )
    assert _moved(_values(model.trainable_variables), _values(shipped.trainable_variables)) == 0.0
