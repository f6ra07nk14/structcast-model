"""Runtime tests for the batch entries no input declares, which a generated torch learner hands its flows.

A learner FLOW reads such an entry with `kwargs.get` and forwards it to a model the way it forwards any
input: in an `INPUTS` entry of the model call. The learner is generated from the linear fixture and driven
with a real `torch.nn.Module`: which `kwargs` a flow reads -- the step's or the construction's -- and
whether a compiled flow follows, is only decided once the emitted code runs.
"""

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from typing import Any

import pytest

from structcast_model.builders.torch import TorchLearnerBuilder
from structcast_model.utils.base import load_any
from tests import FIXTURES_DIR
import torch

LEARNER_YAML = FIXTURES_DIR / "cfg" / "torch" / "LinearLearner.yaml"

BATCH = {
    "x": torch.tensor([[1.0, 0.5, -0.5, 2.0], [0.0, 1.0, 1.0, -1.0]]),
    "y": torch.tensor([[1.0, -1.0], [0.5, 0.25]]),
}
CARRY = torch.tensor([[0.5, -0.25], [1.0, 2.0]])
SCALE = torch.tensor(2.0)
"""Optional inputs no learner INPUT names: they can only travel as keyword arguments of the step."""


class _Carry(torch.nn.Module):
    """A model adding an optional `carry` it reads off `**kwargs`, the way a generated model does."""

    def __init__(self) -> None:
        super().__init__()
        self.fc = torch.nn.Linear(4, 2)

    def forward(self, x: torch.Tensor, **kwargs: Any) -> torch.Tensor:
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
    scaled = ["eval: raw * scale", "loss", None]
    segment["FLOW"][1]["OUTPUTS"] = "raw"
    segment["FLOW"] = [scale, model, segment["FLOW"][1], scaled]
    segment["INFERENCE_FLOW"] = [scale, model, [{"input": "prediction", "target": "y"}, "raw", "mse"], scaled]
    return raw


def _learner(tmp_path: Path, name: str = "learner", **construction: Any) -> Any:
    """Generate the learner and build it over a seeded `_Carry` model."""
    TorchLearnerBuilder(raw=_raw(), current_path=str(LEARNER_YAML))()(path := tmp_path / f"{name}.py")
    spec = spec_from_file_location(f"generated_{name}", path)
    assert spec is not None
    assert spec.loader is not None
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    torch.manual_seed(0)
    return module.Learner(_Carry(), **construction)


def _loss(model: torch.nn.Module, carry: torch.Tensor | None = None, scale: float = 1.0) -> float:
    """The scaled squared error the fixture computes, done by hand on the model's current weights."""
    with torch.no_grad():
        return float(torch.nn.functional.mse_loss(model(BATCH["x"], carry=carry), BATCH["y"])) * scale


def test_a_flow_reads_the_step_kwargs_and_hands_them_to_its_model(tmp_path: Path) -> None:
    """`kwargs.get` in a FLOW returns what the step was called with, and the model call gets what the FLOW passes.

    The loss is scaled by an entry read in the flow itself and shifted by one the flow passes to the model,
    so a step that dropped either would report the plain loss. No step runs between the comparisons, so
    each reported loss must equal the hand-computed one.
    """
    learner = _learner(tmp_path)
    plain = _loss(learner.model)
    assert _loss(learner.model, CARRY, 2.0) != pytest.approx(plain)

    assert float(learner.inference_step(**BATCH)["loss"]) == pytest.approx(plain)
    assert float(learner.inference_step(**BATCH, carry=None)["loss"]) == pytest.approx(plain)
    assert float(learner.inference_step(**BATCH, carry=CARRY, scale=2.0)["loss"]) == pytest.approx(
        _loss(learner.model, CARRY, 2.0)
    )
    expected = _loss(learner.model, CARRY, 2.0)  # before the step: the step updates the weights it reads
    assert float(learner.training_step(**BATCH, carry=CARRY, scale=2.0)["loss"]) == pytest.approx(expected)


def test_the_keywords_given_at_construction_never_reach_a_flow(tmp_path: Path) -> None:
    """A flow reading `kwargs` used to close over the keywords `__init__` was given, and see those.

    Built with a `scale` and a `carry` of its own, the learner must still report the plain loss until a
    step supplies them: the construction keywords are accepted and kept out of every flow.
    """
    learner = _learner(tmp_path, scale=100.0, carry=CARRY)
    plain = _loss(learner.model)
    assert float(learner.inference_step(**BATCH)["loss"]) == pytest.approx(plain)
    assert float(learner.training_step(**BATCH)["loss"]) == pytest.approx(plain)


def test_compiled_flows_take_the_kwargs_with_and_without_them(tmp_path: Path) -> None:
    """`torch.compile(fullgraph=True)` takes both flow functions with the entries, without them and set to `None`.

    The key set is part of a compiled graph's guards, so a step with the entries and one without are two
    graphs of the same function: a batch that sometimes omits an entry recompiles instead of failing. The
    compiled learner must train and evaluate like the eager one through all of them.
    """
    eager, compiled = _learner(tmp_path, "eager"), _learner(tmp_path, "compiled")
    for name in compiled.flow_functions:
        setattr(compiled, name, torch.compile(compiled.flow_functions[name], fullgraph=True, backend="aot_eager"))
    carried = {**BATCH, "carry": CARRY, "scale": SCALE}
    assert float(compiled.training_step(**carried)["loss"]) == pytest.approx(_loss(eager.model, CARRY, 2.0))
    eager.training_step(**carried)
    for batch in (BATCH, {**BATCH, "carry": None}, carried):
        assert float(compiled.training_step(**batch)["loss"]) == pytest.approx(
            float(eager.training_step(**batch)["loss"])
        )
        assert float(compiled.inference_step(**batch)["loss"]) == pytest.approx(
            float(eager.inference_step(**batch)["loss"])
        )
    assert torch.allclose(compiled.model.fc.weight, eager.model.fc.weight)
