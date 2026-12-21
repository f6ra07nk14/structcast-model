"""Torch checkpoint serialization, restoration and inference export."""

from collections.abc import Iterator, Mapping
from logging import getLogger
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint import format_utils
from torch.distributed.fsdp import FSDPModule
from torch.distributed.tensor import DTensor

from structcast_model.base_trainer import BaseTrainer, Learner
import torch

if TYPE_CHECKING:
    from structcast_model.torch.distributed import DistributedStrategy

_logger = getLogger(__name__)


def _inference_models(models: Mapping[str, torch.nn.Module]) -> dict[str, torch.nn.Module]:
    """Store averaged weights under the same keys as an unwrapped inference model."""
    return {
        name: model.module if isinstance(model, torch.optim.swa_utils.AveragedModel) else model
        for name, model in models.items()
    }


def _gradient_parameters(models: Mapping[str, torch.nn.Module]) -> Iterator[tuple[str, torch.Tensor]]:
    """Expose deferred gradients one FSDP group at a time, visiting inner groups first."""
    for name, model in models.items():
        if isinstance(model, torch.optim.swa_utils.AveragedModel):
            continue
        seen: set[str] = set()
        for prefix, group in reversed(list(model.named_modules())):
            if prefix and not isinstance(group, FSDPModule):
                continue
            if isinstance(group, FSDPModule):
                group.unshard()
            try:
                for key, param in group.named_parameters(prefix=prefix):
                    if key not in seen:
                        seen.add(key)
                        yield f"{name}.{key}", param
            finally:
                if isinstance(group, FSDPModule):
                    group.reshard()


def _gradient_layout(strategy: "DistributedStrategy") -> tuple[str, int, int]:
    """Pending gradients are local to the data slice and tensor partition of each rank."""
    world = torch.distributed.get_world_size() if torch.distributed.is_initialized() else 1
    return type(strategy).__name__, world, strategy.data_world_size


def _gradient_io(path: Path, gradients: dict[str, Any] | None = None) -> dict[str, Any]:
    """Read or write the local rank's gradients and report I/O failures before the next collective."""
    distributed = torch.distributed.is_initialized()
    rank = torch.distributed.get_rank() if distributed else 0
    file = path / f"gradients-{rank}.pt"
    error = None
    try:
        if gradients is None:
            gradients = torch.load(file, map_location="cpu", weights_only=True)
        else:
            torch.save(gradients, file)
    except Exception as exc:
        if not distributed:
            raise
        error = f"Pending gradients for rank {rank}: {exc}"
    if distributed:
        errors: list[str | None] = [None] * torch.distributed.get_world_size()
        torch.distributed.all_gather_object(errors, error)
        if any(errors):
            raise RuntimeError("; ".join(e for e in errors if e))
    return gradients or {}


def _save_gradients(
    path: Path, strategy: "DistributedStrategy", models: Mapping[str, torch.nn.Module], state: dict[str, Any]
) -> None:
    """Save each rank's deferred gradients without reducing them or changing the next backward."""
    state["gradient_layout"] = _gradient_layout(strategy)
    policy = getattr(strategy, "mp_policy", None) or {}
    reduction = getattr(torch, policy["reduce_dtype"]) if policy.get("reduce_dtype") else None
    gradients = {}
    for key, param in _gradient_parameters(models):
        grad = param.grad
        if grad is not None:
            tensor = grad.to_local() if isinstance(grad, DTensor) else grad
            gradients[key] = (tensor.cpu(), str(getattr(grad, "placements", None)))
        elif reduction and reduction != param.dtype:
            state["hidden_gradients"] = True
    if state.get("hidden_gradients"):
        _logger.warning("FSDP reduction dtype can hide pending gradients. This checkpoint cannot resume.")
    _gradient_io(path, gradients)


def _restore_gradients(gradients: dict[str, Any], models: Mapping[str, torch.nn.Module]) -> None:
    """Reattach unsynchronized gradients before the next accumulation microbatch."""
    for key, param in _gradient_parameters(models):
        if key not in gradients:
            continue
        gradient, placement = gradients.pop(key)
        if placement != str(getattr(param, "placements", None)):
            raise ValueError(f"Pending gradient layout changed for {key}.")
        gradient = gradient.to(param.device)
        if isinstance(param, DTensor):
            gradient = DTensor.from_local(
                gradient, param.device_mesh, param.placements, shape=param.shape, stride=param.stride()
            )
        param.grad = gradient
    if gradients:
        raise ValueError(f"Missing parameters for pending gradients: {list(gradients)}")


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
    if pending:
        _save_gradients(path, strategy, models, states)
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
    if state.get("hidden_gradients"):
        raise ValueError("This checkpoint lacks pending FSDP gradients. Resume at an update boundary.")
    if "gradient_layout" in state and state["gradient_layout"] != _gradient_layout(strategy):
        raise ValueError("Pending gradients require the original distributed layout.")
    gradients = _gradient_io(path) if "gradient_layout" in state else None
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
    if gradients is not None:
        _restore_gradients(gradients, models)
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
