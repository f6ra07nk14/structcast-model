"""Runtime tests for the accumulation gate of a generated torch learner.

With `ACCUMULATE_GRADIENTS: N` the optimizer must apply on calls N, 2N, 3N, ..., each time over exactly the
N micro-batches since the last apply. The gate decides five things at once -- the optimizer step, the
`zero_grad()` after it, the reported `has_updated` and `updates`, the EMA update, and the flag the DDP / FSDP2
sync gate is armed with -- and a gate one call early or late moves all five together, so each is observed
here on the emitted code as it runs.
"""

from copy import deepcopy
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from structcast_model.builders.torch import TorchLearnerBuilder
from structcast_model.utils.base import load_any
from tests import FIXTURES_DIR
import torch

LEARNER_YAML = FIXTURES_DIR / "cfg" / "torch" / "LinearLearner.yaml"
WINDOWS = [2, 3, 4]


def _batches(count: int) -> list[dict[str, torch.Tensor]]:
    """Distinct seeded micro-batches, so a window that mixes in the wrong one cannot match the reference."""
    generator = torch.Generator().manual_seed(0)
    return [
        {"x": torch.randn(3, 4, generator=generator), "y": torch.randn(3, 2, generator=generator)} for _ in range(count)
    ]


class _Gate:
    """A learner under observation: what each call did to the optimizer, the average and the sync gate."""

    def __init__(self, tmp_path: Path, window: int, monkeypatch: pytest.MonkeyPatch) -> None:
        raw = {**load_any(LEARNER_YAML), "EMA": {"model": True}}
        TorchLearnerBuilder(raw=raw, current_path=str(LEARNER_YAML))(
            parameters={"DEFAULT": {"accumulate_gradients": window}}
        )(path := tmp_path / "learner.py")
        spec = spec_from_file_location("generated_gate_learner", path)
        assert spec is not None
        assert spec.loader is not None
        module: ModuleType = module_from_spec(spec)
        spec.loader.exec_module(module)
        self.armed: list[bool] = []
        self.steps = 0
        self.zeroed = 0
        # The flow functions read `sync_gate` as a global of the generated module, at call time.
        monkeypatch.setattr(module, "sync_gate", lambda _model, armed: self.armed.append(bool(armed)))
        torch.manual_seed(0)
        self.learner = module.Learner(torch.nn.Linear(4, 2))
        self.optimizer = self.learner.optimizers["optimizer"]
        monkeypatch.setattr(self.optimizer, "step", self._counting("steps", self.optimizer.step))
        monkeypatch.setattr(self.optimizer, "zero_grad", self._counting("zeroed", self.optimizer.zero_grad))

    def _counting(self, name: str, function: Any) -> Any:
        """Wrap *function* so every call is counted under the attribute *name* before it runs."""

        def wrapper(*args: Any, **kwargs: Any) -> Any:
            setattr(self, name, getattr(self, name) + 1)
            return function(*args, **kwargs)

        return wrapper

    @property
    def weights(self) -> torch.Tensor:
        """The model's weight, copied out of the live parameter."""
        return self.learner.model.weight.detach().clone()

    def call(self, batch: dict[str, torch.Tensor]) -> dict[str, Any]:
        """Run one training call and report everything the gate decided for it."""
        before = (self.steps, self.zeroed, len(self.armed))
        self.learner.training_step(**batch)
        return {
            "applied": self.learner.has_updated,
            "updates": self.learner.updates,
            "steps": self.learner.steps,
            "optimizer_steps": self.steps - before[0],
            "zero_grads": self.zeroed - before[1],
            "ema_updates": int(self.learner.ema_model.n_averaged),
            "armed": self.armed[before[2] :],
        }


@pytest.mark.parametrize("window", WINDOWS)
def test_everything_the_gate_decides_happens_on_calls_n_and_2n(
    tmp_path: Path, window: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The optimizer step, `zero_grad`, `has_updated`, `updates`, the EMA update and the sync flag all land on call `N`.

    On 6.1.0 the gate read `(steps + 1) % N` after the increment, so the apply landed on call `N - 1` and
    every later one `N` calls on: the first window held one micro-batch too few, and a DDP all-reduce and an
    EMA blend followed the wrong call.
    """
    gate = _Gate(tmp_path, window, monkeypatch)
    for call, batch in enumerate(_batches(2 * window), start=1):
        applied = call % window == 0
        assert gate.call(batch) == {
            "applied": applied,
            "updates": call // window,
            "steps": call,
            "optimizer_steps": int(applied),
            "zero_grads": int(applied),
            "ema_updates": call // window,
            "armed": [applied],
        }, f"call {call} of window {window}"


@pytest.mark.parametrize("window", WINDOWS)
def test_the_applied_gradient_is_the_mean_of_exactly_the_window(
    tmp_path: Path, window: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each apply moves the weights by the mean gradient of the `N` micro-batches since the last apply, not before.

    The reference is computed on a copy of the model at the window's start, one micro-batch at a time. A gate
    that fires a call early sums `N - 1` micro-batches (divided by `N`) and leaves the last one for the next
    window, so neither the first apply nor any later one equals the reference.
    """
    gate = _Gate(tmp_path, window, monkeypatch)
    lr = gate.optimizer.param_groups[0]["lr"]
    batches = _batches(2 * window)
    for start in (0, window):
        reference = deepcopy(gate.learner.model)
        mean = [torch.zeros_like(p) for p in reference.parameters()]
        for batch in batches[start : start + window]:
            reference.zero_grad()
            torch.nn.functional.mse_loss(reference(batch["x"]), batch["y"]).backward()
            mean = [m + p.grad / window for m, p in zip(mean, reference.parameters(), strict=True)]
        window_start = gate.weights
        for batch in batches[start : start + window - 1]:
            gate.call(batch)
            assert torch.equal(gate.weights, window_start)
        gate.call(batches[start + window - 1])
        expected = [p.detach() - lr * m for p, m in zip(reference.parameters(), mean, strict=True)]
        assert torch.allclose(gate.learner.model.weight, expected[0], atol=1e-6)
        assert torch.allclose(gate.learner.model.bias, expected[1], atol=1e-6)


@pytest.mark.parametrize("window", WINDOWS)
def test_a_resume_through_restore_counters_keeps_the_phase_of_the_window(
    tmp_path: Path, window: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A learner restored at any step goes on closing its window on the call that makes `steps` a multiple of `N`.

    The gate reads only the restored `steps`, so a checkpoint taken mid-window resumes mid-window: the
    apply, `zero_grad`, the sync flag and the EMA update (counted from the restore, as the average itself
    is not restored) land where the uninterrupted run would have put them.
    """
    batches = _batches(window)
    for restored in range(2 * window):
        (directory := tmp_path / f"restored-{restored}").mkdir()
        gate = _Gate(directory, window, monkeypatch)
        gate.learner.restore_counters(restored, restored // window)
        averaged = 0
        for call, batch in enumerate(batches, start=1):
            total = restored + call
            applied = total % window == 0
            result = gate.call(batch)
            averaged += int(applied)
            assert (result["applied"], result["steps"], result["updates"]) == (applied, total, total // window)
            assert result["ema_updates"] == averaged
            assert (result["optimizer_steps"], result["zero_grads"], result["armed"]) == (
                int(applied),
                int(applied),
                [applied],
            )
