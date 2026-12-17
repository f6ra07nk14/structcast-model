"""Runtime tests for the batch entries no input declares, which a generated Keras learner hands its flows.

A learner FLOW reads such an entry with `kwargs.get`. The learner is exec'd from a file and driven with a
real Keras model on whichever backend `KERAS_BACKEND` selects, through the backend's compiled step too:
which `kwargs` a flow reads -- the step's or the construction's -- is only decided once the code runs.

The entries serve the flows' own reads, a loss weight for one: the models the training CLI builds are
`keras.Model(inputs, outputs)` graphs of the declared inputs, which take nothing else.
"""

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import keras
from structcast_model.builders.keras import KerasLearnerBuilder
from structcast_model.keras.adapters import select_backend_adapter
from structcast_model.utils.base import load_any
from tests import FIXTURES_DIR

LEARNER_YAML = FIXTURES_DIR / "cfg" / "keras" / "LinearLearner.yaml"

X = np.asarray([[1.0, 0.5, -0.5, 2.0], [0.0, 1.0, 1.0, -1.0]], dtype="float32")
Y = np.asarray([[1.0, -1.0], [0.5, 0.25]], dtype="float32")
BATCH = {"x": X, "y": Y}


def _raw() -> dict[str, Any]:
    """The linear learner whose FLOWs scale the loss by a `scale` they read off `kwargs`."""
    raw = load_any(LEARNER_YAML)
    segment = raw["LEARNERS"][0]
    scale = ["eval: kwargs.get('scale', 1.0)", "scale", None]
    scaled = ["eval: keras.ops.mean(errors) * scale", "loss", None]
    segment["FLOW"] = [scale, *segment["FLOW"][:-1], scaled]
    segment["INFERENCE_FLOW"] = [scale, *segment["INFERENCE_FLOW"][:-1], scaled]
    return raw


def _evaluation_only_raw() -> dict[str, Any]:
    """The linear learner whose INFERENCE_FLOW alone scales the loss, by a `temp` it reads off `kwargs`."""
    raw = load_any(LEARNER_YAML)
    segment = raw["LEARNERS"][0]
    temp = ["eval: kwargs.get('temp', 1.0)", "temp", None]
    segment["INFERENCE_FLOW"] = [
        temp,
        *segment["INFERENCE_FLOW"][:-1],
        ["eval: keras.ops.mean(errors) * temp", "loss", None],
    ]
    return raw


def _learner(tmp_path: Path, name: str = "learner", raw: dict[str, Any] | None = None, **construction: Any) -> Any:
    """Generate the learner and build it over a seeded, built one-layer model."""
    KerasLearnerBuilder(raw=_raw() if raw is None else raw, current_path=str(LEARNER_YAML))()(
        path := tmp_path / f"{name}.py"
    )
    spec = spec_from_file_location(f"generated_{name}", path)
    assert spec is not None
    assert spec.loader is not None
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    keras.utils.set_random_seed(0)
    model = keras.Sequential([keras.layers.Dense(2)])
    model(X)
    return module.Learner(model, **construction)


def _loss(model: Any, scale: float = 1.0) -> float:
    """The scaled squared error the fixture computes, done by hand on the model's current weights."""
    errors = keras.losses.mean_squared_error(Y, model(X))
    return float(keras.ops.convert_to_numpy(keras.ops.mean(errors))) * scale


def test_a_flow_reads_the_step_kwargs(tmp_path: Path) -> None:
    """`kwargs.get` in a FLOW returns what the step was called with, in training and in inference.

    No step runs between the comparisons, so each reported loss must equal the hand-computed one.
    """
    learner = _learner(tmp_path)
    plain = _loss(learner.model)
    assert _loss(learner.model, 2.0) != pytest.approx(plain)

    assert float(learner.inference_step(**BATCH)["loss"]) == pytest.approx(plain)
    assert float(learner.inference_step(**BATCH, scale=2.0)["loss"]) == pytest.approx(_loss(learner.model, 2.0))
    expected = _loss(learner.model, 2.0)  # before the step: the step updates the weights it reads
    assert float(learner.training_step(**BATCH, scale=2.0)["loss"]) == pytest.approx(expected)


def test_the_keywords_given_at_construction_never_reach_a_flow(tmp_path: Path) -> None:
    """A flow reading `kwargs` used to close over the keywords `__init__` was given, and see those.

    Built with a `scale` of its own, the learner must still report the plain loss until a step supplies
    one: the construction keywords are accepted and kept out of every flow.
    """
    learner = _learner(tmp_path, scale=100.0)
    plain = _loss(learner.model)
    assert float(learner.inference_step(**BATCH)["loss"]) == pytest.approx(plain)
    assert float(learner.training_step(**BATCH)["loss"]) == pytest.approx(plain)


@pytest.mark.skipif(keras.backend.backend() == "torch", reason="The torch backend builds no compiled step.")
def test_compiled_steps_take_the_kwargs_with_and_without_them(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The backend's compiled steps trace with the entry and without it, and train like the eager learner.

    The key set is part of the traced signature, so a step with the entry and one without are two traces
    of the same function: a batch that sometimes omits an entry retraces instead of failing.
    """
    eager = _learner(tmp_path, "eager")
    monkeypatch.setattr(select_backend_adapter(), "compile_kw", {})
    compiled = _learner(tmp_path, "compiled")
    scaled = {**BATCH, "scale": np.float32(2.0)}
    assert float(compiled.training_step(**scaled)["loss"]) == pytest.approx(_loss(eager.model, 2.0))
    eager.training_step(**scaled)
    for batch in (BATCH, scaled):
        assert float(compiled.training_step(**batch)["loss"]) == pytest.approx(
            float(eager.training_step(**batch)["loss"])
        )
        assert float(compiled.inference_step(**batch)["loss"]) == pytest.approx(
            float(eager.inference_step(**batch)["loss"])
        )


@pytest.mark.parametrize("compiled", [False, True], ids=["eager", "compiled"])
def test_an_entry_no_flow_reads_never_reaches_the_step(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, compiled: bool
) -> None:
    """A file name, a scalar or a `None` in the batch is not the step's business unless a flow reads it.

    The backend's step traces every argument it is given, and a mirrored strategy shards each like the
    batch: a string entry crashed a jax-compiled step the moment it travelled, though it had been ignored
    before. Only the entries a flow names are handed on, so these must change nothing -- while the entry
    the flow does read, sent alongside them, still takes effect.
    """
    if compiled and keras.backend.backend() == "torch":
        pytest.skip("The torch backend builds no compiled step.")
    if compiled:
        monkeypatch.setattr(select_backend_adapter(), "compile_kw", {})
    learner = _learner(tmp_path)
    unread = {"path": "a.png", "weight": 1.5, "nothing": None}
    plain = _loss(learner.model)
    assert float(learner.inference_step(**BATCH, **unread)["loss"]) == pytest.approx(plain)
    assert float(learner.inference_step(**BATCH, **unread, scale=2.0)["loss"]) == pytest.approx(
        _loss(learner.model, 2.0)
    )
    expected = _loss(learner.model, 2.0)  # before the step: the step updates the weights it reads
    assert float(learner.training_step(**BATCH, **unread, scale=2.0)["loss"]) == pytest.approx(expected)


@pytest.mark.parametrize("compiled", [False, True], ids=["eager", "compiled"])
def test_an_entry_only_evaluation_reads_is_not_the_training_steps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, compiled: bool
) -> None:
    """The training step is handed the entries the training flows read, the inference step those of its flow.

    One batch can serve both, so an entry read only by the inference flow must not be traced -- or sharded
    -- by the training step: with the two steps asked the union, a string `temp` reaches the training step
    and a jax-compiled one refuses it. The inference flow still gets its own.
    """
    if compiled and keras.backend.backend() == "torch":
        pytest.skip("The torch backend builds no compiled step.")
    if compiled:
        monkeypatch.setattr(select_backend_adapter(), "compile_kw", {})
    learner = _learner(tmp_path, raw=_evaluation_only_raw())
    plain = _loss(learner.model)
    assert float(learner.inference_step(**BATCH, temp=2.0)["loss"]) == pytest.approx(_loss(learner.model, 2.0))
    assert float(learner.training_step(**BATCH, temp="a.png")["loss"]) == pytest.approx(plain)
