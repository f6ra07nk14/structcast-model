"""Multi-rank gloo tests for the cross-rank semantics no single-process test can observe.

Each test spawns 2 CPU worker processes, or 4 for a ``(2, 2)`` mesh, has them write their observations into ``tmp_path``
and asserts on the collected files, so the assertions cover what actually crossed the ranks:
deferred gradient all-reduce, rank-0 authority, tracker averaging, checkpoint broadcast,
``found_inf`` propagation through the DTensor dispatcher, and what a tensor-parallel split computes.
"""

from collections import OrderedDict
from collections.abc import Callable
from datetime import timedelta
from functools import partial
import gc
from importlib.util import module_from_spec, spec_from_file_location
import pathlib
from shutil import copytree
import traceback
from types import SimpleNamespace
from typing import Any

from examples.torch.optimizers import OptimizerWithNativeScheduler
import pytest
import torch.multiprocessing as mp
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

from structcast_model import checkpoints
from structcast_model.base_trainer import SimpleDataProvider
from structcast_model.builders.torch import TorchBuilder
from structcast_model.loggers.base import NullLogger
from structcast_model.torch.distributed import (
    DistributedDataParallelStrategy,
    FullyShardedDataParallelStrategy,
    FullyShardedTensorParallelStrategy,
    SingleDeviceStrategy,
    TensorParallelStrategy,
    sync_gate,
)
from structcast_model.torch.layers import clip_gradients
from structcast_model.torch.trainer import TorchTracker, TorchTrainer, TrainingStateSaver, restore_training_state
from structcast_model.utils.base import load_any
from tests import TEST_DIR
import torch
import torch.distributed as dist

CFG_DIR = TEST_DIR.parent / "cfg" / "torch"
WORLD_SIZE = 2


def _init(rank: int, world_size: int, init_file: str) -> None:
    """Join the gloo group backing one spawned test."""
    dist.init_process_group(
        backend="gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=60),
    )


def _report(result_dir: str, rank: int, payload: dict[str, Any]) -> None:
    """Hand one rank's observations back to the parent process."""
    torch.save(payload, str(pathlib.Path(result_dir) / f"rank{rank}.pt"))


def _spawn(
    worker: Callable[..., None],
    tmp_path: pathlib.Path,
    world_size: int = WORLD_SIZE,
) -> list[dict[str, Any]]:
    """Run *worker* on *world_size* gloo ranks and return their reported payloads, rank-ordered."""
    args = (world_size, str(tmp_path / "dist_init"), str(tmp_path))
    # torch's DTensor caches and default arguments keep the group, and with it the gloo threads, past its destroy. A
    # thread that waits for the GIL while the interpreter shuts down aborts the rank; a forkserver child exits without
    # that shutdown.
    mp.start_processes(worker, args=args, nprocs=world_size, start_method="forkserver")
    return [torch.load(str(tmp_path / f"rank{r}.pt"), weights_only=False) for r in range(world_size)]


# ---------------------------------------------------------------------------
# sync_gate accumulation semantics
# ---------------------------------------------------------------------------


def _sync_gate_worker(rank: int, world_size: int, init_file: str, result_dir: str) -> None:
    """Run one unarmed and one armed micro-step, reporting the gradient after each."""
    _init(rank, world_size, init_file)
    try:
        model = torch.nn.Linear(2, 1, bias=False)
        with torch.no_grad():
            model.weight.zero_()
        ddp = torch.nn.parallel.DistributedDataParallel(model, device_ids=None)
        x = torch.tensor([[1.0, 0.0]]) if rank == 0 else torch.tensor([[0.0, 1.0]])
        target = torch.tensor([[1.0]]) if rank == 0 else torch.tensor([[2.0]])

        sync_gate(ddp, False)
        out = ddp(x)
        ((out - target) ** 2).sum().backward()
        assert model.weight.grad is not None, "the unarmed backward must still accumulate a local gradient"
        unarmed = model.weight.grad.detach().clone()

        sync_gate(ddp, True)
        out = ddp(x)
        ((out - target) ** 2).sum().backward()
        assert model.weight.grad is not None
        armed = model.weight.grad.detach().clone()

        _report(result_dir, rank, {"unarmed": unarmed, "armed": armed})
        # gloo joins its threads with the last reference to the group: a DDP wrapper outliving it can hang the exit.
        del ddp, out
        gc.collect()
    except Exception:
        traceback.print_exc()
        raise
    finally:
        dist.destroy_process_group()


def test_sync_gate_defers_ddp_all_reduce_until_armed(tmp_path: pathlib.Path) -> None:
    """The unarmed gate must keep gradients local; the armed backward averages what accumulated."""
    rank0, rank1 = _spawn(_sync_gate_worker, tmp_path)

    assert torch.equal(rank0["unarmed"], torch.tensor([[-2.0, 0.0]]))
    assert torch.equal(rank1["unarmed"], torch.tensor([[0.0, -4.0]]))
    assert not torch.equal(rank0["unarmed"], rank1["unarmed"])

    # Accumulated per-rank gradients are [-4, 0] and [0, -8]; the armed backward all-reduces the AVG.
    expected = torch.tensor([[-2.0, -4.0]])
    assert torch.equal(rank0["armed"], expected)
    assert torch.equal(rank1["armed"], expected)


def _fsdp2_sync_gate_worker(rank: int, world_size: int, init_file: str, result_dir: str) -> None:
    """Run one unarmed and one armed micro-step under fully_shard, reporting the gradient state."""
    _init(rank, world_size, init_file)
    try:
        torch.manual_seed(0)
        model = torch.nn.Linear(2, 1, bias=False)
        with torch.no_grad():
            model.weight.zero_()
        strategy = FullyShardedDataParallelStrategy(device="cpu")
        wrapped = strategy.wrap(OrderedDict(model=model))["model"]
        x = torch.tensor([[1.0, 0.0]]) if rank == 0 else torch.tensor([[0.0, 1.0]])
        target = torch.tensor([[1.0]]) if rank == 0 else torch.tensor([[2.0]])

        sync_gate(wrapped, False)
        out = wrapped(x)
        ((out - target) ** 2).sum().backward()
        # With sync deferred, no reduce-scatter ran, so the sharded parameter has no gradient yet;
        # the accumulating gradients live on the unsharded parameters until the armed backward.
        unarmed_grad_missing = wrapped.weight.grad is None

        sync_gate(wrapped, True)
        out = wrapped(x)
        ((out - target) ** 2).sum().backward()
        grad = wrapped.get_parameter("weight").grad
        assert grad is not None, "the armed backward must reduce-scatter a gradient onto the sharded parameter"
        armed = (
            grad.full_tensor().detach().clone()
            if isinstance(grad, torch.distributed.tensor.DTensor)
            else grad.detach().clone()
        )

        _report(result_dir, rank, {"unarmed_grad_missing": unarmed_grad_missing, "armed": armed})
    except Exception:
        traceback.print_exc()
        raise
    finally:
        dist.destroy_process_group()


def test_sync_gate_defers_fsdp2_reduce_scatter_until_armed(tmp_path: pathlib.Path) -> None:
    """The gate's flag must survive past the forward: FSDP2 reads it at backward time.

    A forward-scoped restore would re-enable reduce-scatter before any backward ran, making the
    unarmed backward reduce immediately (a sharded gradient would appear after micro-step one) —
    the bug this test pins.
    """
    pytest.importorskip("torch.distributed.fsdp")
    rank0, rank1 = _spawn(_fsdp2_sync_gate_worker, tmp_path)

    assert rank0["unarmed_grad_missing"] is True
    assert rank1["unarmed_grad_missing"] is True

    # Accumulated per-rank gradients are [-4, 0] and [0, -8]; the armed backward reduces the AVG.
    expected = torch.tensor([[-2.0, -4.0]])
    assert torch.equal(rank0["armed"], expected)
    assert torch.equal(rank1["armed"], expected)


# ---------------------------------------------------------------------------
# sync_initial_weights
# ---------------------------------------------------------------------------

_PATTERN = torch.tensor([[1.0, 2.0], [3.0, 4.0]])


def _sync_initial_weights_worker(rank: int, world_size: int, init_file: str, result_dir: str) -> None:
    """Start from divergent weights and report what ``sync_initial_weights`` left behind."""
    _init(rank, world_size, init_file)
    try:
        model = torch.nn.Linear(2, 2, bias=False)
        with torch.no_grad():
            model.weight.copy_(_PATTERN if rank == 0 else torch.full((2, 2), 123.0))
        DistributedDataParallelStrategy(device="cpu").sync_initial_weights({"model": model})
        _report(result_dir, rank, {"weight": model.weight.detach().clone()})
    except Exception:
        traceback.print_exc()
        raise
    finally:
        dist.destroy_process_group()


def test_sync_initial_weights_makes_rank0_authoritative(tmp_path: pathlib.Path) -> None:
    """Rank 0's initializer decides the starting weights; every other rank's are overwritten."""
    rank0, rank1 = _spawn(_sync_initial_weights_worker, tmp_path)

    assert torch.equal(rank0["weight"], _PATTERN)
    assert torch.equal(rank1["weight"], _PATTERN)


# ---------------------------------------------------------------------------
# TorchTracker
# ---------------------------------------------------------------------------


def _tracker_worker(rank: int, world_size: int, init_file: str, result_dir: str) -> None:
    """Feed one rank-specific loss value into a distributed tracker and report the average."""
    _init(rank, world_size, init_file)
    try:
        tracker = TorchTracker.from_criteria(["loss"], distributed=True)
        _report(result_dir, rank, tracker(loss=torch.tensor(float(rank))))
    except Exception:
        traceback.print_exc()
        raise
    finally:
        dist.destroy_process_group()


def test_torch_tracker_all_reduce_averages_across_ranks(tmp_path: pathlib.Path) -> None:
    """A distributed tracker must report the cross-rank mean, not the rank-local value."""
    rank0, rank1 = _spawn(_tracker_worker, tmp_path)

    assert rank0 == {"loss": 0.5}
    assert rank1 == {"loss": 0.5}


# ---------------------------------------------------------------------------
# Checkpoint round trips
# ---------------------------------------------------------------------------


def _train_one_step(model: torch.nn.Module, optimizer: torch.optim.Optimizer) -> None:
    """Run one forward/backward/step on data identical across ranks."""
    x = torch.ones(3, 4)
    loss = ((model(x) - torch.zeros(3, 2)) ** 2).sum()
    loss.backward()
    optimizer.step()


def _full_weight(model: torch.nn.Module) -> torch.Tensor:
    """Return the (possibly sharded) linear weight as a plain full tensor."""
    weight = model.get_parameter("weight" if hasattr(model, "weight") else "module.weight")
    full = weight.full_tensor() if isinstance(weight, torch.distributed.tensor.DTensor) else weight
    return full.detach().clone()


def _round_trip_worker(rank: int, world_size: int, init_file: str, result_dir: str, strategy: Any) -> None:
    """Save a trained state on rank 0 only, then load it back into freshly initialized models."""
    _init(rank, world_size, init_file)
    try:
        torch.manual_seed(0)
        models = strategy.wrap(OrderedDict(model=torch.nn.Linear(4, 2)))
        optimizer = torch.optim.SGD(models["model"].parameters(), lr=0.1, momentum=0.9)
        _train_one_step(models["model"], optimizer)
        saved = strategy.state_dict(models, {"opt": optimizer}, {"opt": ["model"]})
        trained = _full_weight(models["model"])

        torch.manual_seed(7 + rank)
        fresh = strategy.wrap(OrderedDict(model=torch.nn.Linear(4, 2)))
        fresh_optimizer = torch.optim.SGD(fresh["model"].parameters(), lr=0.1, momentum=0.9)
        before_load = _full_weight(fresh["model"])
        strategy.load_state_dict(fresh, {"opt": fresh_optimizer}, {"opt": ["model"]}, saved if rank == 0 else None)

        _report(
            result_dir,
            rank,
            {
                "model_state_empty": saved["models"]["model"] == {},
                "trained": trained,
                "before_load": before_load,
                "restored": _full_weight(fresh["model"]),
            },
        )
        # gloo joins its threads with the last reference to the group: a DDP wrapper outliving it can hang the exit.
        del models, fresh
        gc.collect()
    except Exception:
        traceback.print_exc()
        raise
    finally:
        dist.destroy_process_group()


def _ddp_round_trip_worker(rank: int, world_size: int, init_file: str, result_dir: str) -> None:
    """Round-trip a DDP-wrapped model's checkpoint."""
    _round_trip_worker(rank, world_size, init_file, result_dir, DistributedDataParallelStrategy(device="cpu"))


def _fsdp2_round_trip_worker(rank: int, world_size: int, init_file: str, result_dir: str) -> None:
    """Round-trip a ``fully_shard``ed model's checkpoint."""
    _round_trip_worker(rank, world_size, init_file, result_dir, FullyShardedDataParallelStrategy(device="cpu"))


def _assert_round_trip(rank0: dict[str, Any], rank1: dict[str, Any]) -> None:
    """Assert rank 0 owns the saved tensors and both ranks end up holding them again."""
    assert rank0["model_state_empty"] is False
    assert rank1["model_state_empty"] is True
    assert not torch.equal(rank0["trained"], rank0["before_load"])
    assert torch.equal(rank0["restored"], rank0["trained"])
    assert torch.equal(rank1["restored"], rank0["trained"])


def test_ddp_strategy_state_round_trips_across_two_ranks(tmp_path: pathlib.Path) -> None:
    """DDP checkpoints are rank-0-only on save and must be broadcast back to every rank on load."""
    _assert_round_trip(*_spawn(_ddp_round_trip_worker, tmp_path))


def test_fsdp2_strategy_trains_and_round_trips_across_two_ranks(tmp_path: pathlib.Path) -> None:
    """Sharded parameters must be gathered into a full rank-0 checkpoint and re-sharded on load.

    Runs without hiding CUDA: the strategy builds its mesh from its own `device` field, so a
    CUDA-enabled build training on CPU must not follow the accelerator (regression test).
    """
    pytest.importorskip("torch.distributed.fsdp")
    _assert_round_trip(*_spawn(_fsdp2_round_trip_worker, tmp_path))


class _BlockModel(torch.nn.Module):
    """A two-block model, the shape ``shard_modules`` splits into per-block groups."""

    def __init__(self) -> None:
        super().__init__()
        self.block0 = torch.nn.Linear(4, 4)
        self.block1 = torch.nn.Linear(4, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run both blocks in sequence."""
        return self.block1(self.block0(x))


def _per_block_round_trip_worker(rank: int, world_size: int, init_file: str, result_dir: str) -> None:
    """Round-trip a per-block sharded model: every group must gather into one rank-0 checkpoint."""
    _init(rank, world_size, init_file)
    try:
        torch.manual_seed(0)
        strategy = FullyShardedDataParallelStrategy(device="cpu", shard_modules=["block?"])
        models = strategy.wrap(OrderedDict(model=_BlockModel()))
        optimizer = torch.optim.SGD(models["model"].parameters(), lr=0.1, momentum=0.9)
        _train_one_step(models["model"], optimizer)
        saved = strategy.state_dict(models, {"opt": optimizer}, {"opt": ["model"]})
        trained = _full_weight(models["model"].get_submodule("block1"))

        torch.manual_seed(7 + rank)
        fresh = strategy.wrap(OrderedDict(model=_BlockModel()))
        fresh_optimizer = torch.optim.SGD(fresh["model"].parameters(), lr=0.1, momentum=0.9)
        before_load = _full_weight(fresh["model"].get_submodule("block1"))
        strategy.load_state_dict(fresh, {"opt": fresh_optimizer}, {"opt": ["model"]}, saved if rank == 0 else None)

        _report(
            result_dir,
            rank,
            {
                "model_state_empty": saved["models"]["model"] == {},
                "keys": sorted(saved["models"]["model"]),
                "trained": trained,
                "before_load": before_load,
                "restored": _full_weight(fresh["model"].get_submodule("block1")),
            },
        )
    except Exception:
        traceback.print_exc()
        raise
    finally:
        dist.destroy_process_group()


def test_fsdp2_per_block_sharding_round_trips_across_two_ranks(tmp_path: pathlib.Path) -> None:
    """Per-block groups must not change the checkpoint: same keys, gathered on rank 0, re-sharded on load."""
    pytest.importorskip("torch.distributed.fsdp")
    rank0, rank1 = _spawn(_per_block_round_trip_worker, tmp_path)

    assert rank0["keys"] == ["block0.bias", "block0.weight", "block1.bias", "block1.weight"]
    _assert_round_trip(rank0, rank1)


# ---------------------------------------------------------------------------
# Tensor parallelism
# ---------------------------------------------------------------------------


class _MLPModel(torch.nn.Module):
    """A column-parallel layer feeding a row-parallel one: the pair a plan is written in."""

    def __init__(self) -> None:
        super().__init__()
        self.up = torch.nn.Linear(4, 8)
        self.down = torch.nn.Linear(8, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run the pair."""
        return self.down(torch.relu(self.up(x)))


_PLAN = [("up", "column"), ("down", "row")]
_TP_INPUT = torch.linspace(-1.0, 1.0, 12).reshape(3, 4)
"""The batch every rank of a tensor-parallel group must see: one model, one batch."""

_TP_TARGET = torch.linspace(1.0, -1.0, 12).reshape(3, 4)


def _single_process_step() -> tuple[float, dict[str, torch.Tensor]]:
    """Run the same model, batch and step on one process, as the yardstick the ranks must match."""
    torch.manual_seed(0)
    model = _MLPModel()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    loss = ((model(_TP_INPUT) - _TP_TARGET) ** 2).sum()
    loss.backward()
    optimizer.step()
    return float(loss.detach()), {name: p.detach().clone() for name, p in model.named_parameters()}


def _full(parameter: torch.Tensor) -> torch.Tensor:
    """Gather a (possibly sharded) parameter into a plain tensor; collective, so every rank calls it."""
    if isinstance(parameter, torch.distributed.tensor.DTensor):
        parameter = parameter.full_tensor()
    return parameter.detach().clone()


def _tensor_parallel_step(strategy: Any, rank: int, result_dir: str) -> None:
    """Train one step under *strategy* and report the loss and the gathered parameters."""
    # Both ranks build from the same seed, which is what sync_initial_weights does in a real run.
    torch.manual_seed(0)
    model = strategy.wrap(OrderedDict(model=_MLPModel()))["model"]
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    loss = ((model(_TP_INPUT) - _TP_TARGET) ** 2).sum()
    loss.backward()
    optimizer.step()
    _report(
        result_dir,
        rank,
        {
            "loss": float(loss.detach()),
            "data": (strategy.data_rank, strategy.data_world_size),
            # One entry per mesh axis: the combination places on the data axis and the model axis at
            # once, so the tensor-parallel placement is the last one either way.
            "placements": {name: [repr(x) for x in p.placements] for name, p in model.named_parameters()},
            "parameters": {name: _full(p) for name, p in model.named_parameters()},
        },
    )


def _tensor_parallel_worker(rank: int, world_size: int, init_file: str, result_dir: str) -> None:
    """Split a two-layer MLP over both ranks and train one step on the identical batch."""
    _init(rank, world_size, init_file)
    try:
        _tensor_parallel_step(TensorParallelStrategy(device="cpu", parallel_modules=_PLAN), rank, result_dir)
    except Exception:
        traceback.print_exc()
        raise
    finally:
        dist.destroy_process_group()


def _fsdp2_tensor_parallel_worker(rank: int, world_size: int, init_file: str, result_dir: str) -> None:
    """The same step with ``fully_shard`` on the data axis of a (1, 2) mesh."""
    _init(rank, world_size, init_file)
    try:
        _tensor_parallel_step(
            FullyShardedTensorParallelStrategy(device="cpu", tensor_parallel_size=2, parallel_modules=_PLAN),
            rank,
            result_dir,
        )
    except Exception:
        traceback.print_exc()
        raise
    finally:
        dist.destroy_process_group()


def _assert_matches_one_process(results: list[dict[str, Any]]) -> None:
    """Assert every rank trained the model one process would have, and holds the same weights."""
    loss, expected = _single_process_step()
    for result in results:
        assert result["loss"] == pytest.approx(loss, rel=1e-5)
        for name, value in expected.items():
            # Loose: the split reduces the products in a different order, and a step's worth of that
            # difference is what a tensor-parallel run is allowed to cost.
            assert torch.allclose(result["parameters"][name], value, atol=1e-6), name


def test_tensor_parallel_trains_the_model_one_process_would_have(tmp_path: pathlib.Path) -> None:
    """A split model must compute what the whole one does, or the whole strategy is a silent defect.

    The placements are asserted beside the numbers because replicating everything would pass the
    numeric comparison too: what makes it tensor parallelism is that each rank holds half of each
    weight, and that the row-parallel bias is *not* split -- a split one is added once per shard and
    counted twice by the all-reduce that follows.
    """
    results = _spawn(_tensor_parallel_worker, tmp_path)

    for result in results:
        assert result["data"] == (0, 1)
        assert result["placements"]["up.weight"] == ["Shard(dim=0)"]
        assert result["placements"]["down.weight"] == ["Shard(dim=1)"]
        assert result["placements"]["down.bias"] == ["Replicate()"]
    _assert_matches_one_process(results)


def test_fsdp2_tensor_parallel_trains_the_model_one_process_would_have(tmp_path: pathlib.Path) -> None:
    """The two wrappers must compose: parallelize first, ``fully_shard`` the result on the data axis.

    Two CPU ranks only reach a ``(1, 2)`` mesh, so this pins the composition -- the mesh, the order,
    and one training step through both -- and not a data axis wider than one.
    """
    pytest.importorskip("torch.distributed.fsdp")
    results = _spawn(_fsdp2_tensor_parallel_worker, tmp_path)

    for result in results:
        assert result["data"] == (0, 1)
        assert result["placements"]["up.weight"][-1] == "Shard(dim=0)"
        assert result["placements"]["down.weight"][-1] == "Shard(dim=1)"
    _assert_matches_one_process(results)


_TOKENS = torch.arange(0, 126, 7).reshape(2, 9) % 65
"""Two sequences of eight tokens and their successors, within the vocabulary of the generated model."""


def _language_model(directory: str) -> torch.nn.Module:
    """Build the model generated into *directory*, with the same weights in every process."""
    spec = spec_from_file_location("small_language_model", pathlib.Path(directory) / "model.py")
    assert spec is not None
    assert spec.loader is not None
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    torch.manual_seed(0)
    return module.Model()


def _language_model_step(model: torch.nn.Module) -> float:
    """Train one step of next-token prediction and return its loss."""
    optimizer = torch.optim.SGD(model.parameters(), lr=1.0)
    loss = torch.nn.functional.cross_entropy(model(_TOKENS[:, :-1]).flatten(0, 1), _TOKENS[:, 1:].flatten())
    loss.backward()
    optimizer.step()
    return float(loss.detach())


def _language_model_worker(rank: int, world_size: int, init_file: str, result_dir: str) -> None:
    """Split the generated language model over both ranks, with and without FSDP2, and train each one step."""
    _init(rank, world_size, init_file)
    try:
        plan = load_any(str(pathlib.Path(result_dir) / "tp.yaml"))[2]["_bind_"]["parallel_modules"]
        strategies: dict[str, Any] = {
            "tp": TensorParallelStrategy(device="cpu", parallel_modules=plan),
            "fsdp2_tp": FullyShardedTensorParallelStrategy(device="cpu", tensor_parallel_size=2, parallel_modules=plan),
        }
        results = {}
        for name, strategy in strategies.items():
            model = strategy.wrap(OrderedDict(model=_language_model(result_dir)))["model"]
            loss = _language_model_step(model)
            qkv = model.get_parameter("backbone.block0.causal_self_attention.qkv_proj.weight")
            results[name] = {
                "loss": loss,
                "local_qkv": tuple(qkv.to_local().shape),
                "parameters": {n: _full(p) for n, p in model.named_parameters()},
            }
        _report(result_dir, rank, results)
    except Exception:
        traceback.print_exc()
        raise
    finally:
        dist.destroy_process_group()


def test_the_shipped_language_model_trains_split_as_it_would_on_one_process(tmp_path: pathlib.Path) -> None:
    """The rotary embedding and the attention kernel of the generated model must work on each rank's own heads.

    A `DTensor` reaching the rotation is refused there, and a rank holding anything but whole heads
    would train another model without an error. The plan is the one `cfg/torch/strategies/tp.yaml`
    keeps commented for this model: uncommenting it into a file that loads is what keeps it honest.
    """
    pytest.importorskip("torch.distributed.fsdp")
    dim = 32
    TorchBuilder.from_path(CFG_DIR / "models" / "SmallLanguageModel.yaml")(
        parameters={"tiny": {"dim": dim, "heads": 4, "depth": 2}}
    )(tmp_path / "model.py")
    lines = (CFG_DIR / "strategies" / "tp.yaml").read_text().splitlines()
    plan = [line.replace('# - ["backbone', '- ["backbone') for line in lines if ".self_attention." not in line]
    (tmp_path / "tp.yaml").write_text("\n".join(plan))
    reference = _language_model(str(tmp_path))
    initial = {name: p.detach().clone() for name, p in reference.named_parameters()}
    loss = _language_model_step(reference)

    for result in _spawn(_language_model_worker, tmp_path):
        for split in (result["tp"], result["fsdp2_tp"]):
            assert split["local_qkv"] == (3 * dim // WORLD_SIZE, dim)
            assert split["loss"] == pytest.approx(loss, rel=1e-5)
            assert split["parameters"].keys() == initial.keys()
            for name, value in reference.named_parameters():
                assert not torch.allclose(value, initial[name], atol=1e-5), name
                assert torch.allclose(split["parameters"][name], value, atol=1e-6), name


def _data_coordinates_worker(rank: int, world_size: int, init_file: str, result_dir: str) -> None:
    """Report what each strategy calls this rank's data slice, without wrapping anything."""
    _init(rank, world_size, init_file)
    try:
        strategies: dict[str, Any] = {
            "single": SingleDeviceStrategy(device="cpu"),
            "ddp": DistributedDataParallelStrategy(device="cpu"),
            "fsdp2": FullyShardedDataParallelStrategy(device="cpu"),
            "tp": TensorParallelStrategy(device="cpu", parallel_modules=_PLAN),
            "fsdp2_tp": FullyShardedTensorParallelStrategy(
                device="cpu", tensor_parallel_size=2, parallel_modules=_PLAN
            ),
        }
        _report(result_dir, rank, {n: (s.data_rank, s.data_world_size) for n, s in strategies.items()})
    except Exception:
        traceback.print_exc()
        raise
    finally:
        dist.destroy_process_group()


def test_data_coordinates_follow_the_mesh_not_the_global_rank(tmp_path: pathlib.Path) -> None:
    """The CLI seeds from these and publishes them to the loader, so each strategy must report its own.

    Under the replicating strategies a rank is its own data slice; under the tensor-parallel ones the
    two ranks share one model and therefore one slice, which is exactly what the global rank cannot
    express.
    """
    pytest.importorskip("torch.distributed.fsdp")
    rank0, rank1 = _spawn(_data_coordinates_worker, tmp_path)

    assert rank0 == {"single": (0, 1), "ddp": (0, 2), "fsdp2": (0, 2), "tp": (0, 1), "fsdp2_tp": (0, 1)}
    assert rank1 == {"single": (0, 1), "ddp": (1, 2), "fsdp2": (1, 2), "tp": (0, 1), "fsdp2_tp": (0, 1)}


# ---------------------------------------------------------------------------
# Gradient clipping under tensor parallelism
# ---------------------------------------------------------------------------

_CLIP_PLAN = [("0.up", "column"), ("0.down", "row")]
"""Names the pair and leaves the layer after it out: what a plan leaves out is what makes the gradients differ in
kind, and a model converted whole would clip fine without any grouping."""

_CLIP_INPUT = torch.linspace(-1.0, 1.0, 16).reshape(4, 4)
"""A batch two data slices split evenly, so the mean of their gradients is the full batch's gradient."""

_CLIP_VALUE = 0.05
_CLIP_CASES = [("norm", 2.0), ("norm", float("inf")), ("value", 2.0)]


def _clip_model() -> torch.nn.Module:
    """Build the pair and the layer after it from one seed, the same on every rank and in the reference."""
    torch.manual_seed(0)
    return torch.nn.Sequential(_MLPModel(), torch.nn.Linear(4, 4))


def _clip_backward(model: torch.nn.Module, x: torch.Tensor) -> None:
    """Leave the gradients of a loss that averages over the batch."""
    ((model(x) - 1.0) ** 2).sum(dim=1).mean().backward()


def _clip_worker(rank: int, world_size: int, init_file: str, result_dir: str, *, build: Callable[..., Any]) -> None:
    """Clip this rank's gradients once per case and report them gathered, with the number of meshes they span."""
    _init(rank, world_size, init_file)
    try:
        strategy = build(device="cpu", parallel_modules=_CLIP_PLAN)
        clipped = []
        for mode, norm_type in _CLIP_CASES:
            model = strategy.wrap(OrderedDict(model=_clip_model()))["model"]
            _clip_backward(model, _CLIP_INPUT[strategy.data_rank :: strategy.data_world_size])
            clip_gradients(model.parameters(), _CLIP_VALUE, mode=mode, norm_type=norm_type)
            clipped.append({name: _full(p.grad) for name, p in model.named_parameters()})
        meshes = {getattr(p.grad, "device_mesh", None) for p in model.parameters()}
        _report(result_dir, rank, {"meshes": len(meshes), "clipped": clipped})
    except Exception:
        traceback.print_exc()
        raise
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize(
    ("build", "world_size"),
    [
        (TensorParallelStrategy, 2),
        (partial(FullyShardedTensorParallelStrategy, tensor_parallel_size=2), 2),
        (partial(FullyShardedTensorParallelStrategy, tensor_parallel_size=2), 4),
    ],
    ids=["tp-2", "fsdp2-tp-1x2", "fsdp2-tp-2x2"],
)
def test_clipping_under_tensor_parallelism_matches_one_process(
    build: Callable[..., Any], world_size: int, tmp_path: pathlib.Path
) -> None:
    """The bound a run asks for is on the whole model's gradient, however many meshes hold it.

    torch refuses such a mix, and the obvious way around it -- clipping each mesh by its own norm -- raises
    nothing and trains a different model. So the gradients are compared with torch's clipping of the full batch
    on one process, on every rank: a coefficient that differed between ranks would show in the gathered ones.
    """
    pytest.importorskip("torch.distributed.fsdp")
    results = _spawn(partial(_clip_worker, build=build), tmp_path, world_size)

    assert all(result["meshes"] > 1 for result in results)  # one mesh alone would not exercise the combination
    for case, (mode, norm_type) in enumerate(_CLIP_CASES):
        reference = _clip_model()
        _clip_backward(reference, _CLIP_INPUT)
        # The largest element bounds every p-norm from below, so clipping is active in all of the cases.
        assert max(p.grad.abs().max() for p in reference.parameters() if p.grad is not None) > 10 * _CLIP_VALUE
        if mode == "norm":
            torch.nn.utils.clip_grad_norm_(reference.parameters(), _CLIP_VALUE, norm_type)
        else:
            torch.nn.utils.clip_grad_value_(reference.parameters(), _CLIP_VALUE)
        expected = {name: p.grad for name, p in reference.named_parameters()}
        for result in results:
            torch.testing.assert_close(result["clipped"][case], expected, rtol=0, atol=1e-6)


# ---------------------------------------------------------------------------
# fp16 gradient scaler under FSDP2
# ---------------------------------------------------------------------------


def _grad_scaler_worker(rank: int, world_size: int, init_file: str, result_dir: str) -> None:
    """Poison only rank 1's gradient shard and report whether this rank's step was skipped."""
    _init(rank, world_size, init_file)
    try:
        torch.manual_seed(0)
        models = FullyShardedDataParallelStrategy(device="cpu").wrap(OrderedDict(model=torch.nn.Linear(4, 2)))
        model = models["model"]
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        scaler = torch.amp.GradScaler(device="cpu", init_scale=2.0**8)

        before = _full_weight(model)
        scaler.scale(((model(torch.ones(3, 4)) - torch.zeros(3, 2)) ** 2).sum()).backward()
        if rank == 1:
            grad = model.get_parameter("weight").grad
            assert isinstance(grad, torch.distributed.tensor.DTensor), "fully_shard must keep the gradient sharded"
            local_grad = grad.to_local()
            assert local_grad.numel() > 0, "rank 1 holds no shard of the weight to poison"
            local_grad.mul_(float("inf"))

        scale_before = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()

        _report(
            result_dir,
            rank,
            {
                "step_skipped": torch.equal(_full_weight(model), before),
                "scale_before": scale_before,
                "scale_after": scaler.get_scale(),
            },
        )
    except Exception:
        traceback.print_exc()
        raise
    finally:
        dist.destroy_process_group()


def test_fsdp2_fp16_grad_scaler_synchronizes_found_inf(tmp_path: pathlib.Path) -> None:
    """An inf on one rank's shard must skip the step and halve the scale on *every* rank."""
    pytest.importorskip("torch.distributed.fsdp")
    for rank_result in _spawn(_grad_scaler_worker, tmp_path):
        assert rank_result["step_skipped"] is True
        assert rank_result["scale_before"] == 2.0**8
        assert rank_result["scale_after"] == 2.0**7


def _sharded_averages_worker(rank: int, world_size: int, init_file: str, result_dir: str) -> None:
    """Compare two-rank averages with dense PyTorch, including integral BatchNorm counters."""
    _init(rank, world_size, init_file)

    def initialize(module: torch.nn.Module) -> bool:
        if isinstance(module, torch.nn.Linear):
            torch.nn.init.constant_(module.weight, 0.25)
            torch.nn.init.zeros_(module.bias)
            return True
        return False

    def build() -> torch.nn.Module:
        return torch.nn.Sequential(
            torch.nn.Linear(4, 8), torch.nn.ReLU(), torch.nn.Linear(8, 2), torch.nn.BatchNorm1d(2)
        )

    try:
        with torch.device("meta"):
            unseeded = build()
        with pytest.raises(ValueError, match="deterministic initializer"):
            FullyShardedDataParallelStrategy(device="cpu").prepare({"model": unseeded}, {})

        def random_override(module: torch.nn.Module) -> bool:
            if isinstance(module, torch.nn.Linear):
                generator = torch.Generator().manual_seed(23)
                assert isinstance(module.weight, torch.distributed.tensor.DTensor)
                torch.nn.init.uniform_(module.weight.to_local(), generator=generator)
                torch.nn.init.zeros_(module.bias)
                return True
            return False

        with torch.device("meta"):
            random_model = build()
        with pytest.raises(ValueError, match="deterministic initializer"):
            FullyShardedDataParallelStrategy(device="cpu", initializers={"model": random_override}).prepare(
                {"model": random_model}, {}
            )
        initializers = {"model": initialize}
        strategies = (
            FullyShardedDataParallelStrategy(
                device="cpu", initializers=initializers, shard_modules=["0"], reshard_after_forward=False
            ),
            TensorParallelStrategy(
                device="cpu", initializers=initializers, parallel_modules=[("0", "column"), ("2", "row")]
            ),
        )
        for strategy in strategies:
            for buffers in (False, True):
                options = {"multi_avg_fn": torch.optim.swa_utils.get_ema_multi_avg_fn(0.9), "use_buffers": buffers}
                with torch.device("meta"):
                    model = build()
                    shadow = torch.optim.swa_utils.AveragedModel(model, **options).eval().requires_grad_(False)
                model = strategy.prepare({"model": model}, {"model": shadow})["model"]
                reference = build()
                for layer in reference.modules():
                    initialize(layer)
                dense = torch.optim.swa_utils.AveragedModel(reference, **options).eval()
                x = torch.ones(4, 4)
                with torch.no_grad():
                    for _ in range(3):
                        for live, average in ((model, shadow), (reference, dense)):
                            for parameter in live.parameters():
                                parameter.add_(0.1)
                            live.get_buffer("3.num_batches_tracked").add_(1)
                            average.update_parameters(live)
                        torch.testing.assert_close(shadow(x), dense(x))
                        count = "module.3.num_batches_tracked"
                        assert shadow.get_buffer(count).item() == dense.get_buffer(count).item()
                        assert isinstance(shadow.get_parameter("module.0.weight"), torch.distributed.tensor.DTensor)
        _report(result_dir, rank, {"updates": shadow.n_averaged.item()})
    finally:
        dist.destroy_process_group()


def test_sharded_averages_follow_native_buffer_policy_after_inference(tmp_path: pathlib.Path) -> None:
    """Repeated inference must use new shards, even if the training root stays gathered after a forward."""
    assert _spawn(_sharded_averages_worker, tmp_path) == [{"updates": 3}] * WORLD_SIZE


def _fill(module: torch.nn.Module) -> bool:
    """Initialize deterministically: random draws on a CPU model axis are refused."""
    for tensor in (*module.parameters(recurse=False), *module.buffers(recurse=False)):
        torch.nn.init.constant_(tensor, 0.25)
    return True


def _prepared(strategy: Any, build: Callable[[], torch.nn.Module]) -> tuple[Any, AveragedModel, Any]:
    """Build a model and its average where *strategy* wants them, as the command does, and prepare both."""
    strategy.initializers = {"model": _fill}
    with torch.device(strategy.initialization_device):
        module = build()
        # Prepare initializes an eager model on rank 0 alone, but the dense reference runs on every rank.
        for layer in module.modules():
            _fill(layer)
        average = AveragedModel(module, multi_avg_fn=get_ema_multi_avg_fn(0.5)).requires_grad_(False)
    model = strategy.prepare({"model": module}, {"model": average})["model"]
    return model, average, torch.optim.SGD(model.parameters(), lr=0.1)


def _assert_same_state(sharded: torch.nn.Module, dense: torch.nn.Module) -> None:
    """Compare every parameter and buffer name, shared ones included; collective."""
    expected = dense.state_dict()
    actual = {name: _full(tensor) for name, tensor in sharded.state_dict().items()}
    torch.testing.assert_close(actual, expected, rtol=0, atol=1e-6)


class _TiedModel(_MLPModel):
    """An output layer sharing the embedding's weight and buffer, around the parallelized pair."""

    def __init__(self) -> None:
        super().__init__()
        self.embedding = torch.nn.Linear(4, 4, bias=False)
        self.head = torch.nn.Linear(4, 4, bias=False)
        self.head.weight = self.embedding.weight
        self.embedding.register_buffer("scale", torch.ones(1))
        self.head.register_buffer("scale", self.embedding.get_buffer("scale"))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Write the shared buffer through one owner and read it through the other."""
        self.embedding.get_buffer("scale").add_(0.5)
        return self.head(super().forward(self.embedding(x))) * self.head.get_buffer("scale")


def _tied_state_worker(rank: int, world_size: int, init_file: str, result_dir: str) -> None:
    """Train a tied model materialized from meta beside a dense one, under every sharded strategy."""
    _init(rank, world_size, init_file)
    try:
        for strategy in (
            TensorParallelStrategy(device="cpu", parallel_modules=_PLAN),
            FullyShardedDataParallelStrategy(device="cpu"),
            FullyShardedTensorParallelStrategy(device="cpu", tensor_parallel_size=2, parallel_modules=_PLAN),
        ):
            runs = [_prepared(s, _TiedModel) for s in (strategy, SingleDeviceStrategy(device="cpu"))]
            for _ in range(2):
                for model, average, optimizer in runs:
                    ((model(_TP_INPUT) - _TP_TARGET) ** 2).mean().backward()
                    optimizer.step()
                    optimizer.zero_grad()
                    average.update_parameters(model)
            (model, average, _), (dense, dense_average, _) = runs
            for module in (model, average.module):
                assert module.get_parameter("head.weight") is module.get_parameter("embedding.weight")
                assert module.get_buffer("head.scale") is module.get_buffer("embedding.scale")
            _assert_same_state(model, dense)
            _assert_same_state(average, dense_average)
        _report(result_dir, rank, {"complete": True})
    except Exception:
        traceback.print_exc()
        raise
    finally:
        dist.destroy_process_group()


def test_state_tied_inside_a_model_stays_tied_when_materialized_from_meta(tmp_path: pathlib.Path) -> None:
    """A tie is the architecture: untied, each copy trains on a part of the gradient and no error says so.

    The average has to keep it as well, since it is what gets validated and exported.
    """
    assert _spawn(_tied_state_worker, tmp_path) == [{"complete": True}] * WORLD_SIZE


def _gathered_average_worker(rank: int, world_size: int, init_file: str, result_dir: str) -> None:
    """Update averages while the live model is gathered, accumulating, and waiting for a backward."""
    _init(rank, world_size, init_file)

    def loss(model: torch.nn.Module) -> torch.Tensor:
        return ((model(_TP_INPUT) - _TP_TARGET) ** 2).mean() / 2

    try:
        common: dict[str, Any] = {"device": "cpu", "reshard_after_forward": False}
        for strategy in (
            FullyShardedDataParallelStrategy(**common),
            FullyShardedDataParallelStrategy(**common, shard_modules=["up"]),
            FullyShardedTensorParallelStrategy(**common, tensor_parallel_size=2, parallel_modules=_PLAN),
        ):
            runs = [_prepared(s, _MLPModel) for s in (strategy, SingleDeviceStrategy(device="cpu"))]
            for _ in range(3):
                for model, average, optimizer in runs:
                    # An unsynchronized micro-step keeps its gradient on the gathered parameters.
                    sync_gate(model, False)
                    loss(model).backward()
                    with torch.no_grad():
                        model(_TP_INPUT)
                    average.update_parameters(model)
                    sync_gate(model, True)
                    pending = loss(model)
                    average.update_parameters(model)
                    pending.backward()
                    optimizer.step()
                    optimizer.zero_grad()
                    # A later optimizer segment runs the model frozen, so no backward reshards it.
                    model.requires_grad_(False)
                    model(_TP_INPUT)
                    average.update_parameters(model)
                    model.requires_grad_(True)
            (model, average, _), (dense, dense_average, _) = runs
            _assert_same_state(average, dense_average)
            _assert_same_state(model, dense)
        _report(result_dir, rank, {"updates": int(average.n_averaged)})
    except Exception:
        traceback.print_exc()
        raise
    finally:
        dist.destroy_process_group()


def test_averages_follow_a_model_its_last_forward_left_gathered(tmp_path: pathlib.Path) -> None:
    """``reshard_after_forward=False`` must not decide which training flows an average can follow.

    A segment re-running the averaged model without training it leaves gathered parameters behind.
    Resharding them for the average must cost the run neither a gradient still accumulating nor a
    backward still pending, so the live model is compared with the dense one as well.
    """
    assert _spawn(_gathered_average_worker, tmp_path) == [{"updates": 9}] * WORLD_SIZE


def _checkpoint_learner(
    strategy: FullyShardedDataParallelStrategy | DistributedDataParallelStrategy, *, resume: bool
) -> Any:
    """Use a real scheduler wrapper and an independently sharded shadow model."""
    strategy.resume = resume
    with torch.device(strategy.initialization_device if resume else "cpu"):
        module = torch.nn.Linear(4, 2)
        ema = AveragedModel(module, multi_avg_fn=get_ema_multi_avg_fn(0.9)).requires_grad_(False)
    models = strategy.prepare({"model": module}, {"model": ema})
    opt = OptimizerWithNativeScheduler(
        list(models["model"].named_parameters()),
        {"opt": "torch.optim.AdamW", "lr": 0.1},
        {"name": "StepLR", "step_size": 1},
    )
    models["ema_model"] = ema
    learner = SimpleNamespace(
        models=models,
        optimizers={"opt": opt},
        optimizer_models={"opt": ["model"]},
        steps=5,
        updates=2,
        has_updated=False,
    )
    learner.restore_counters = lambda steps, updates: setattr(learner, "counters", (steps, updates))
    return learner


def _refuse_partial_checkpoints(
    rank: int, partial: pathlib.Path, complete: pathlib.Path, strategy: Any, learner: Any, logger: NullLogger
) -> None:
    """Fail every rank on rank 0's validation, before any of them loads or publishes a partial checkpoint."""
    if rank == 0:
        copytree(complete, partial)
        (partial / "resume.pt").unlink()
    with pytest.raises(RuntimeError, match="Invalid resume location"):
        restore_training_state(
            resume=str(partial), strategy=strategy, models=learner.models, learner=learner, start_epoch=1, logger=logger
        )
    # A save that left its resume data out must not reach the logger.
    with (
        pytest.raises(RuntimeError, match="Incomplete pt checkpoint"),
        checkpoints.saving(logger, (), storage="pt", strategy=strategy) as path,
    ):
        strategy.primary(lambda: torch.save({}, path / "weights.pt"))


def _checkpoint_publication_worker(rank: int, world_size: int, init_file: str, result_dir: str) -> None:
    """Exercise the collective saver, the shared restore path and a failed primary write."""

    class Recorder(NullLogger):
        def publish_checkpoint(self, directory: pathlib.Path, reference: str) -> None:
            assert rank == 0
            copytree(directory, checkpoint)

        def download_checkpoint(self, reference: str, directory: pathlib.Path) -> pathlib.Path:
            assert rank == 0
            if reference == "missing":
                raise FileNotFoundError("missing checkpoint")
            return copytree(checkpoint, directory / "local")

    def step(learner: Any) -> None:
        model = learner.models["model"]
        opt = learner.optimizers["opt"]
        sync_gate(model, True)
        _train_one_step(model, opt)
        opt.zero_grad()
        opt.scheduler.step()
        learner.models["ema_model"].update_parameters(model)

    _init(rank, world_size, init_file)
    try:
        logger = Recorder()
        fsdp = FullyShardedDataParallelStrategy(device="cpu")
        ddp = DistributedDataParallelStrategy(device="cpu")
        for strategy, dcp in ((fsdp, None), (fsdp, False), (ddp, None)):
            checkpoint = pathlib.Path(result_dir) / f"{type(strategy).__name__}-{dcp}"
            torch.manual_seed(42)
            live = _checkpoint_learner(strategy, resume=False)
            step(live)
            step(live)
            sync_gate(live.models["model"], False)
            live.models["model"](torch.ones(3, 4) * (rank + 1)).sum().backward()
            info = TorchTrainer(
                device="cpu",
                learner=live,
                tracker=TorchTracker.from_criteria(["loss"]),
                data=SimpleDataProvider(training_dataset=[]),
            )
            info.epoch = 1
            saver = TrainingStateSaver(logger=logger, strategy=strategy, dcp=dcp)
            saver.on_epoch_end(info)
            assert (checkpoint / "weights").is_dir() == (strategy is fsdp and dcp is None)
            assert not list(checkpoint.glob("gradients-*.pt"))
            fresh = _checkpoint_learner(strategy, resume=True)
            assert (
                restore_training_state(
                    resume="remote",
                    strategy=strategy,
                    models=fresh.models,
                    learner=fresh,
                    start_epoch=1,
                    logger=logger,
                )
                == 2
            )
            assert fresh.counters == (5, 2)
            assert int(fresh.models["ema_model"].n_averaged) == 2
            # The reference takes three complete updates without the discarded rank-local backward.
            torch.manual_seed(42)
            reference = _checkpoint_learner(strategy, resume=False)
            for _ in range(3):
                step(reference)
            step(fresh)
            torch.testing.assert_close(
                strategy.state_dict(reference.models), strategy.state_dict(fresh.models), rtol=0, atol=0
            )
            assert fresh.optimizers["opt"].scheduler.state_dict() == reference.optimizers["opt"].scheduler.state_dict()
        with pytest.raises(RuntimeError, match="FileExistsError"):
            saver.on_epoch_end(info)
        with pytest.raises(RuntimeError, match="missing checkpoint"):
            restore_training_state(
                resume="missing", strategy=strategy, models=fresh.models, learner=fresh, start_epoch=1, logger=logger
            )
        _refuse_partial_checkpoints(rank, pathlib.Path(result_dir) / "partial", checkpoint, strategy, fresh, logger)
        with pytest.raises(ValueError, match="no state for model"):
            strategy.load_state_dict(live.models, {}, None, {"models": {}} if rank == 0 else None)
        _report(result_dir, rank, {"complete": True})
    finally:
        dist.destroy_process_group()


def test_checkpoint_publication_and_next_update_across_ranks(tmp_path: pathlib.Path) -> None:
    """Both layouts resume with fresh gradients, and rank 0's I/O or validation failure reaches both ranks.

    A peer that missed the failure would enter the next collective alone and hang. The gloo group timeout
    in `_init` bounds that hang so the test fails instead of stalling.
    """
    assert all(result["complete"] for result in _spawn(_checkpoint_publication_worker, tmp_path))
