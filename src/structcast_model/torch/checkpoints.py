"""Torch checkpoint serialization, restoration and inference export."""

from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING

import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint import format_utils

from structcast_model.base_trainer import BaseTrainer, Learner
import torch

if TYPE_CHECKING:
    from structcast_model.torch.distributed import DistributedStrategy


def _inference_models(models: Mapping[str, torch.nn.Module]) -> dict[str, torch.nn.Module]:
    """Store averaged weights under the same keys as an unwrapped inference model."""
    return {
        name: model.module if isinstance(model, torch.optim.swa_utils.AveragedModel) else model
        for name, model in models.items()
    }


def save_checkpoint(
    path: Path,
    info: BaseTrainer[torch.nn.Module],
    strategy: "DistributedStrategy",
    *,
    sharded: bool,
) -> None:
    """Write the current inference weights and matching training state to a shared directory."""
    learner = info.learner
    # DCP initializes empty Adam state with a synthetic step. Preserve bias correction before the first update.
    models = dict(info.models)
    pending = bool(info.step and not getattr(learner, "has_updated", True))
    cold = {
        n: opt.state_dict()
        for n, opt in learner.optimizers.items()
        if pending and not info.update and not getattr(opt, "state", None)
    }
    optimizers = {n: opt for n, opt in learner.optimizers.items() if n not in cold}
    states = strategy.state_dict(_inference_models(models), optimizers, learner.optimizer_models, sharded=sharded)
    states["uninitialized"] = cold
    weights = states.pop("models")
    states["n_averaged"] = {
        name: int(m.n_averaged) for name, m in models.items() if isinstance(m, torch.optim.swa_utils.AveragedModel)
    }
    states["grad_scalers"] = {n: s.state_dict() for n, s in getattr(learner, "grad_scalers", {}).items()}
    states["meta"] = {"epoch": info.epoch, "step": info.step, "update": info.update}
    if sharded:
        dcp.save(weights, checkpoint_id=path / "weights")
        dcp.save(states.pop("optimizers"), checkpoint_id=path / "resume")
        strategy.primary(lambda: torch.save(states, path / "resume" / "trainer.pt"))
    else:
        strategy.primary(lambda: torch.save(weights, path / "weights.pt"))
        strategy.primary(lambda: torch.save(states, path / "resume.pt"))


def load_checkpoint(
    path: Path,
    sharded: bool,
    strategy: "DistributedStrategy",
    models: Mapping[str, torch.nn.Module],
    learner: Learner[torch.nn.Module],
) -> dict[str, int]:
    """Read full files by memory mapping them on each rank, or load DCP into the current layout."""
    weights = _inference_models(models)
    source = path / "resume" / "trainer.pt" if sharded else path / "resume.pt"
    state = torch.load(source, map_location="cpu", weights_only=True, mmap=True)
    # DCP skips optimizer initialization when parameters already have gradients.
    for model in weights.values():
        model.zero_grad(set_to_none=True)
    cold = state.get("uninitialized", {})
    optimizers = {n: opt for n, opt in learner.optimizers.items() if n not in cold}
    if sharded:
        target = strategy.state_dict(weights, optimizers, learner.optimizer_models, sharded=True)
        dcp.load(target["models"], checkpoint_id=path / "weights")
        dcp.load(target["optimizers"], checkpoint_id=path / "resume")
        state.update(models=target["models"], optimizers=target["optimizers"])
    else:
        state["models"] = torch.load(path / "weights.pt", mmap=True, map_location="cpu", weights_only=True)
    strategy.load_state_dict(weights, optimizers, learner.optimizer_models, state, shared=True, sharded=sharded)
    for name, saved in cold.items():
        learner.optimizers[name].load_state_dict(saved)
    for name, model in models.items():
        if isinstance(model, torch.optim.swa_utils.AveragedModel):
            model.n_averaged.fill_(state["n_averaged"][name])
    for scaler_name, scaler in getattr(learner, "grad_scalers", {}).items():
        if state.get("grad_scalers", {}).get(scaler_name):
            scaler.load_state_dict(state["grad_scalers"][scaler_name])
    meta: dict[str, int] = state["meta"]
    return meta


def export_weights(path: Path, destination: Path) -> None:
    """Assemble the inference shards of a DCP checkpoint into a single Torch archive."""
    format_utils.dcp_to_torch_save(path / "weights", destination)
