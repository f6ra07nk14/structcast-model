"""Tests for gradient clipping; the cases with several meshes need ranks and live in ``test_trainer_distributed.py``."""

import subprocess
import sys

import pytest

from structcast_model.torch.layers.clipping import clip_gradients
import torch


def _model_with_gradients() -> torch.nn.Module:
    """A seeded model after one backward, so two of them hold the same gradients; one bias is frozen and has none."""
    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Linear(4, 8), torch.nn.ReLU(), torch.nn.Linear(8, 4))
    model.get_parameter("2.bias").requires_grad_(False)
    model(torch.linspace(-1.0, 1.0, 8).reshape(2, 4)).sum().backward()
    return model


@pytest.mark.parametrize(("mode", "norm_type"), [("norm", 2.0), ("norm", float("inf")), ("value", 2.0)])
def test_clipping_gradients_of_one_kind_is_torchs_own_clipping(
    mode: str, norm_type: float, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The learner templates clip through this under every strategy, and most runs have one kind of gradient.

    There the result must be torch's to the last bit, or a single-device run would change its numbers for a
    case only tensor parallelism has. It must also come without the helper that combines norms, which the
    oldest supported torch lacks: needing it here would break clipping for every run on that version.
    """
    monkeypatch.delattr(torch.nn.utils, "get_total_norm", raising=False)
    model, reference = _model_with_gradients(), _model_with_gradients()

    clip_gradients(model.parameters(), 0.1, mode=mode, norm_type=norm_type)
    if mode == "norm":
        assert torch.nn.utils.clip_grad_norm_(reference.parameters(), 0.1, norm_type) > 1.0  # clipping is active
    else:
        torch.nn.utils.clip_grad_value_(reference.parameters(), 0.1)

    clipped, expected = ([p.grad for p in m.parameters() if p.grad is not None] for m in (model, reference))
    assert len(clipped) == 3
    assert all(torch.equal(a, b) for a, b in zip(clipped, expected, strict=True))


def test_clipping_refuses_a_mode_it_does_not_have() -> None:
    """A binding moved over from timm may ask for ``agc``; training on unclipped would hide that it is not here."""
    with pytest.raises(ValueError, match="'agc'.*norm, value"):
        clip_gradients([], 1.0, mode="agc")


def test_importing_the_layers_does_not_load_dtensor() -> None:
    """A generated model imports this package for its layers; only a run that clips has a use for ``DTensor``."""
    script = (
        "import sys; import structcast_model.torch.layers; raise SystemExit('torch.distributed.tensor' in sys.modules)"
    )
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr
