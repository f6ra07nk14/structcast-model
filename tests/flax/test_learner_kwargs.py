"""Runtime tests for the batch entries no input declares, which a generated Flax learner hands its flows.

A learner FLOW reads such an entry with `kwargs.get` and forwards it to a model the way it forwards any
input: in an `INPUTS` entry of the model call. The learner is exec'd from a file and driven with a real
`flax.nnx` module, compiled the way the CLI compiles it: which `kwargs` a differentiated flow reads -- the
step's or the construction's -- and whether a jitted step follows, is only decided once the code runs.
"""

from importlib.util import module_from_spec, spec_from_file_location
from inspect import Parameter, signature
from pathlib import Path
from typing import Any

import jax.numpy as jnp
import pytest

from flax import nnx
from structcast_model.builders.flax import FlaxLearnerBuilder
from structcast_model.utils.base import load_any
from tests import FIXTURES_DIR

LEARNER_YAML = FIXTURES_DIR / "cfg" / "flax" / "LinearLearner.yaml"

X = jnp.asarray([[1.0, 0.5, -0.5, 2.0], [0.0, 1.0, 1.0, -1.0]])
Y = jnp.asarray([[1.0, -1.0], [0.5, 0.25]])
CARRY = jnp.asarray([[0.5, -0.25], [1.0, 2.0]])
"""Optional inputs no learner INPUT names: they can only travel as keyword arguments of the step."""


class _Carry(nnx.Module):
    """A model adding an optional `carry` it reads off `**kwargs`, the way a generated model does."""

    def __init__(self, rngs: nnx.Rngs) -> None:
        self.fc = nnx.Linear(4, 2, rngs=rngs)

    def __call__(self, x: jnp.ndarray, **kwargs: Any) -> jnp.ndarray:
        """Apply the layer, plus the carry when the caller supplied one."""
        out = self.fc(x)
        carry = kwargs.get("carry")
        return out if carry is None else out + carry


def _raw() -> dict[str, Any]:
    """The linear learner whose FLOWs read `scale` and hand `carry` to the model, both off `kwargs`."""
    raw = load_any(LEARNER_YAML)
    segment = raw["LEARNERS"][0]
    scale = ["eval: kwargs.get('scale', 1.0)", "scale", None]
    model = {"INPUTS": {"x": "x", "carry": "eval: kwargs.get('carry')"}, "OUTPUTS": "prediction", "NAME": "model"}
    scaled = ["eval: errors.mean() * scale", "loss", None]
    segment["FLOW"] = [scale, model, segment["FLOW"][1], scaled]
    segment["INFERENCE_FLOW"] = [scale, model, segment["INFERENCE_FLOW"][1], scaled]
    return raw


def _learner(tmp_path: Path, name: str = "learner", **construction: Any) -> Any:
    """Generate the learner and build it over a seeded `_Carry` model."""
    FlaxLearnerBuilder(raw=_raw(), current_path=str(LEARNER_YAML))()(path := tmp_path / f"{name}.py")
    spec = spec_from_file_location(f"generated_{name}", path)
    assert spec is not None
    assert spec.loader is not None
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Learner(_Carry(nnx.Rngs(0)), **construction)


def _loss(model: Any, carry: jnp.ndarray | None = None, scale: float = 1.0) -> float:
    """The scaled squared error the fixture computes, done by hand on the model's current weights."""
    return float(jnp.mean((model(X, carry=carry) - Y) ** 2)) * scale


def _compiled(learner: Any) -> Any:
    """Compile both steps the way `scm flax train` does, donating the training step's state."""
    for name, function in learner.flow_functions.items():
        donated = tuple(
            p.name for p in signature(function).parameters.values() if p.kind is Parameter.POSITIONAL_OR_KEYWORD
        )
        setattr(
            learner, name, nnx.jit(function, donate_argnames=donated) if name == "_training_step" else nnx.jit(function)
        )
    return learner


def test_a_flow_reads_the_step_kwargs_and_hands_them_to_its_model(tmp_path: Path) -> None:
    """`kwargs.get` in a FLOW returns what the step was called with, and the model call gets what the FLOW passes.

    The training flow is differentiated, so it is the one that has to be handed the step's entries. The loss
    is scaled by an entry read in the flow itself and shifted by one the flow passes to the model, so a step
    that dropped either would report the plain loss. No step runs between the comparisons, so each reported
    loss must equal the hand-computed one.
    """
    learner = _learner(tmp_path)
    plain = _loss(learner.model)
    assert _loss(learner.model, CARRY, 2.0) != pytest.approx(plain)

    assert float(learner.inference_step(x=X, y=Y)["loss"]) == pytest.approx(plain)
    assert float(learner.inference_step(x=X, y=Y, carry=None)["loss"]) == pytest.approx(plain)
    assert float(learner.inference_step(x=X, y=Y, carry=CARRY, scale=2.0)["loss"]) == pytest.approx(
        _loss(learner.model, CARRY, 2.0)
    )
    expected = _loss(learner.model, CARRY, 2.0)  # before the step: the step updates the weights it reads
    assert float(learner.training_step(x=X, y=Y, carry=CARRY, scale=2.0)["loss"]) == pytest.approx(expected)


def test_the_keywords_given_at_construction_never_reach_a_flow(tmp_path: Path) -> None:
    """A training flow reading `kwargs` used to close over the keywords `__init__` was given, and see those.

    Built with a `scale` and a `carry` of its own, the learner must still report the plain loss until a
    step supplies them: the construction keywords are accepted and kept out of every flow.
    """
    learner = _learner(tmp_path, scale=100.0, carry=CARRY)
    plain = _loss(learner.model)
    assert float(learner.inference_step(x=X, y=Y)["loss"]) == pytest.approx(plain)
    assert float(learner.training_step(x=X, y=Y)["loss"]) == pytest.approx(plain)


def test_jitted_steps_take_the_kwargs_with_and_without_them(tmp_path: Path) -> None:
    """`nnx.jit` traces the steps with the entries, without them and set to `None`, and trains like the eager learner.

    The differentiated flow receives the entries as one dict argument, which `nnx.value_and_grad` carries as
    a pytree: an absent entry is a different tree, so the step retraces instead of failing.
    """
    eager, jitted = _learner(tmp_path, "eager"), _compiled(_learner(tmp_path, "jitted"))
    carried = {"x": X, "y": Y, "carry": CARRY, "scale": jnp.asarray(2.0)}
    assert float(jitted.training_step(**carried)["loss"]) == pytest.approx(_loss(eager.model, CARRY, 2.0))
    eager.training_step(**carried)
    for batch in ({"x": X, "y": Y}, {"x": X, "y": Y, "carry": None}, carried):
        assert float(jitted.training_step(**batch)["loss"]) == pytest.approx(
            float(eager.training_step(**batch)["loss"])
        )
        assert float(jitted.inference_step(**batch)["loss"]) == pytest.approx(
            float(eager.inference_step(**batch)["loss"])
        )
    assert jnp.allclose(jitted.model.fc.kernel[...], eager.model.fc.kernel[...])
