"""The code of REFERENCE.md's section on extending a tensor-parallel split, run as a reader would run it.

Every block is taken out of the document by the file name in its first line and written to a temporary
package, so what is tested is the text itself. The tests supply only what the document leaves to the
reader: the models and the generated learner. Most mistakes the section warns about change the numbers
without an error, which is why each documented fix is compared with one device.
"""

from collections import OrderedDict
from collections.abc import Callable
from contextlib import nullcontext, redirect_stdout
from copy import deepcopy
from datetime import timedelta
from functools import partial
from importlib import import_module
import io
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import traceback
from typing import Any

import pytest
from structcast.core.instantiator import instantiate
from structcast.utils.base import load_yaml
from torch.distributed.tensor import DTensor, Shard
import torch.multiprocessing as mp
from typer.testing import CliRunner

from structcast_model import torch as scm_torch
from structcast_model.builders.torch import TorchLearnerBuilder
from structcast_model.commands.main import app
from structcast_model.utils.base import load_any
from tests import FIXTURES_DIR, TEST_DIR
import torch
import torch.distributed as dist

LEARNER_YAML = FIXTURES_DIR / "cfg" / "torch" / "LinearLearner.yaml"
TITLE = "Extending a tensor-parallel split (Torch)"
SNIPPETS = {
    "mypkg/styles.py",
    "mypkg/ops.py",
    "mypkg/training.py",
    "tp.yaml",
    "tp_replicated.yaml",
    "tp_template.yaml",
    "check_split.py",
}
"""The files the section shows. A block renamed, added or removed there has to be decided on here."""


class Attention(torch.nn.Module):
    """Separate projections, and a head count read from an attribute: what the section is about."""

    def __init__(self, num_heads: int = 4) -> None:
        """Build the projections at their full width."""
        super().__init__()
        self.num_heads, self.head_dim = num_heads, 8
        self.q, self.k, self.v = (torch.nn.Linear(32, num_heads * self.head_dim) for _ in range(3))
        self.o = torch.nn.Linear(num_heads * self.head_dim, 32)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Attend causally over ``[batch, seq, hidden]``."""
        b, s, _ = x.shape
        q, k, v = (p(x).view(b, s, self.num_heads, self.head_dim).transpose(1, 2) for p in (self.q, self.k, self.v))
        out = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.o(out.transpose(1, 2).reshape(b, s, -1))


class Model(torch.nn.Module):
    """The model the documented plans name: ``blocks.<i>.attn.{q,k,v,o}``."""

    def __init__(self, num_heads: int = 4) -> None:
        """Stack two blocks, so that one style instance serves more than one module."""
        super().__init__()
        self.blocks = torch.nn.ModuleList(torch.nn.Sequential(OrderedDict(attn=Attention(num_heads))) for _ in range(2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run the blocks with a residual connection."""
        for block in self.blocks:
            x = x + block(x)
        return x


class OpModel(torch.nn.Module):
    """An op between two layers of a split pair."""

    def __init__(self, op: Callable[[torch.Tensor], torch.Tensor]) -> None:
        """Build the pair around *op*."""
        super().__init__()
        self.op = op
        self.up, self.down = torch.nn.Linear(32, 64), torch.nn.Linear(64, 32)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Call the op on what ``up`` returns: a DTensor under ``column_heads``."""
        return self.down(self.op(self.up(x)))


def _section() -> str:
    """Return the text of the section."""
    return (TEST_DIR.parent / "REFERENCE.md").read_text(encoding="utf-8").split(f"\n## {TITLE}\n")[1].split("\n## ")[0]


def _quoted(start: str) -> str:
    """Return, as a pattern, the error message starting with *start* that the section shows the reader."""
    found = re.search(rf"`(?:\w+: )?({start}[^`]*)`", _section())
    assert found is not None, f"the section quotes no error starting with {start!r}"
    return re.escape(found[1])


@pytest.fixture
def package(tmp_path: Path) -> Path:
    """Write the blocks of the section to their files, beside a model and a generated learner with an EMA."""
    bodies = re.findall(r"^```\w+\n(.*?)^```$", _section(), re.M | re.S)
    blocks = {body.split()[1].rstrip(","): body for body in bodies}
    assert blocks.keys() == SNIPPETS
    (tmp_path / "mypkg").mkdir()
    for name, body in blocks.items():
        (tmp_path / name).write_text(body, encoding="utf-8")
    (tmp_path / "mypkg" / "models.py").write_text(f"from {__name__} import Model\n", encoding="utf-8")
    raw = {**load_any(LEARNER_YAML), "EMA": {"model": True}}
    TorchLearnerBuilder(raw=raw, current_path=str(LEARNER_YAML))()(tmp_path / "mypkg" / "learner.py")
    return tmp_path


def _worker(rank: int, world_size: int, package: Path, case: Callable[[Path], None]) -> None:
    """Run *case* on one gloo rank, with the package importable and the same random stream on every rank."""
    sys.path.insert(0, str(package))
    store = f"file://{package / 'dist_init'}"
    dist.init_process_group("gloo", init_method=store, rank=rank, world_size=world_size, timeout=timedelta(seconds=60))
    try:
        torch.manual_seed(0)
        case(package)
    except Exception:
        traceback.print_exc()
        raise
    finally:
        dist.destroy_process_group()


def _run(case: Callable[[Path], None], package: Path, world_size: int = 2) -> None:
    """Run *case* on *world_size* ranks, each in a process of its own: a sharding rule is global to one."""
    # torch's DTensor caches and default arguments keep the group, and with it the gloo threads, past its destroy. A
    # thread that waits for the GIL while the interpreter shuts down aborts the rank; a forkserver child exits without
    # that shutdown.
    mp.start_processes(_worker, args=(world_size, package, case), nprocs=world_size, start_method="forkserver")


def _plans_case(package: Path, shape_error: str) -> None:
    """Split the model with the documented plans, then without the style, then with an odd head count."""
    compare = import_module("check_split").compare
    model, x = Model(), torch.randn(2, 6, 32)
    for plan in ("tp.yaml", "tp_replicated.yaml"):
        strategy = instantiate(load_yaml(package / plan))(device="cpu")
        split = compare(strategy, deepcopy(model), deepcopy(model), x)
        assert all(isinstance(p, DTensor) for p in split.parameters()), plan
        assert split.get_parameter("blocks.0.attn.q.weight").placements == (Shard(0),), plan
        reference = deepcopy(model)
        reference.get_parameter("blocks.0.attn.o.weight").register_hook(lambda grad: grad * 2)
        with pytest.raises(AssertionError):  # the comparison must see a gradient, not only the output
            compare(strategy, deepcopy(model), reference, x)

    strategy = instantiate(load_yaml(package / "tp.yaml"))(device="cpu")
    strategy.parallel_modules = [entry for entry in strategy.parallel_modules if isinstance(entry[1], str)]
    with pytest.raises(RuntimeError, match=shape_error):
        strategy.wrap({"model": deepcopy(model)})["model"](x)

    style = import_module("mypkg.styles").DivideHeads(["head_dim", "num_heads"])  # only the second is odd
    odd = Model(num_heads=3)
    with pytest.raises(ValueError, match="num_heads=3 is not divisible by 2"):
        scm_torch.TensorParallelStrategy(device="cpu", parallel_modules=[("blocks.*.attn", style)]).wrap(
            OrderedDict(model=odd)
        )
    assert {(m.head_dim, m.num_heads) for m in odd.modules() if isinstance(m, Attention)} == {(8, 3)}


def test_the_documented_plans_match_one_device(package: Path) -> None:
    """Both plans must compute what the whole model does; without the style the quoted error appears.

    A head count the ranks cannot share is refused before any attribute changes, or a caller that
    catches the error keeps a model whose attributes no longer agree with each other.
    """
    _run(partial(_plans_case, shape_error=_quoted("shape")), package)


def _custom_op_case(package: Path, error: type[Exception] | None, message: str) -> None:
    """Train through the op on a DTensor, or meet the error a missing registration raises.

    The reference doubles with plain torch: with the op on both sides, a wrong backward would match itself.
    """
    compare = import_module("check_split").compare
    plan = [("up", "column_heads"), ("down", "row")]
    strategy = scm_torch.TensorParallelStrategy(device="cpu", parallel_modules=plan)
    model, reference = OpModel(import_module("mypkg.ops").double), OpModel(lambda x: x * 2)
    reference.load_state_dict(model.state_dict())
    with nullcontext() if error is None else pytest.raises(error, match=message):
        compare(strategy, model, reference, torch.randn(2, 6, 32))


@pytest.mark.parametrize(
    ("dropped", "error", "quoted"),
    [
        pytest.param(None, None, None, id="as-documented"),
        pytest.param(r"@register_sharding\(.*", NotImplementedError, "Operator", id="no-rule"),
        pytest.param(r"double\.register_autograd\([^\n]*\n", RuntimeError, "no autograd", id="no-autograd"),
    ],
)
def test_the_documented_op_needs_its_rule_and_its_backward(
    package: Path, dropped: str | None, error: type[Exception] | None, quoted: str | None
) -> None:
    """The op must train like on one device, and each registration must be the one its error asks for."""
    if dropped is not None:
        source, count = re.subn(dropped, "", (package / "mypkg" / "ops.py").read_text(), flags=re.S)
        assert count == 1
        (package / "mypkg" / "ops.py").write_text(source)
    _run(partial(_custom_op_case, error=error, message=_quoted(quoted) if quoted else ""), package)


def _fill(module: torch.nn.Module) -> bool:
    """Initialize without random numbers, which a CPU mesh cannot draw; True claims the module's own state."""
    direct = list(module.parameters(recurse=False))
    for parameter in direct:
        parameter.data.fill_(0.1)
    return bool(direct)


def _wrap_override_case(package: Path, base: str, options: dict[str, Any], forwarded: dict[str, Any]) -> None:
    """Build the learner through the documented factory and strategy, and compare what they saw with what is there."""
    training, parent = import_module("mypkg.training"), getattr(scm_torch, base)
    assert issubclass(training.LoggedTP, parent)
    plan = instantiate(load_yaml(package / "tp.yaml"))(device="cpu").parallel_modules
    strategy = training.LoggedTP(device="cpu", parallel_modules=plan, initializers={"model": _fill}, **options)
    with torch.device("meta"):
        model = Model()
    received: dict[str, Any] = {}
    wrap = parent.wrap

    def record(self: Any, models: Any, **kwargs: Any) -> Any:
        received.update(kwargs)
        return wrap(self, models, **kwargs)

    with redirect_stdout(io.StringIO()) as printed, pytest.MonkeyPatch.context() as patch:
        patch.setattr(parent, "wrap", record)
        learner = training.build_learner(strategy, model=model)
    assert received == forwarded
    assert strategy.data_world_size == dist.get_world_size() // 2

    reference, x = Model(), torch.randn(2, 6, 32)
    for module in reference.modules():
        _fill(module)
    for name, split in (("model", learner.models["model"]), ("ema_model", learner.models["ema_model"].module)):
        placements = {path: p.placements for path, p in split.named_parameters()}
        assert f"{name} {placements}" in printed.getvalue().splitlines()
        assert [m.num_heads for m in split.modules() if isinstance(m, Attention)] == [2, 2], name
        with torch.no_grad():
            torch.testing.assert_close(split(x), reference(x))


@pytest.mark.parametrize(
    ("base", "world_size", "options", "forwarded"),
    [
        ("TensorParallelStrategy", 2, {}, {}),
        (
            "FullyShardedTensorParallelStrategy",
            4,
            {"tensor_parallel_size": 2},
            {"shadows": frozenset({"ema_model"})},
        ),
    ],
)
def test_the_documented_wrap_override_sees_the_split_models(
    package: Path, base: str, world_size: int, options: dict[str, Any], forwarded: dict[str, Any]
) -> None:
    """The override must see every model already split, EMA shadows included, under both strategies.

    The style is one object for the live model and its shadow, so each head count must be divided once:
    twice, or not at all, is a model that fails or computes something else on its first forward.
    """
    training = package / "mypkg" / "training.py"
    training.write_text(training.read_text().replace("TensorParallelStrategy", base))
    case = partial(_wrap_override_case, base=base, options=options, forwarded=forwarded)
    _run(case, package, world_size)


def test_the_documented_template_renders_to_a_strategy(
    package: Path, monkeypatch: pytest.MonkeyPatch, cli_runner: CliRunner
) -> None:
    """The command must reach the plan: `--strategy` never renders a template, so an unrendered one is no plan."""
    monkeypatch.chdir(package)
    command = shlex.split((package / "tp_template.yaml").read_text().splitlines()[0].split("render with: scm ")[1])

    result = cli_runner.invoke(app, command)

    assert result.exit_code == 0, result.output
    strategy = instantiate(load_yaml(package / command[-1]))(device="cpu")
    assert isinstance(strategy, scm_torch.TensorParallelStrategy)
    assert [style for _, style in strategy.parallel_modules] == ["column_heads"] * 3 + ["row"]


def test_the_documented_check_runs_and_notices_swapped_heads(package: Path) -> None:
    """The script must pass as it stands, its negative control included, and print the documented placements."""
    command = shlex.split((package / "check_split.py").read_text().splitlines()[0].split("run with: torchrun ")[1])

    result = subprocess.run(
        [sys.executable, "-m", "torch.distributed.run", *command],
        cwd=package,
        env={**os.environ, "PYTHONPATH": f"{TEST_DIR.parent}{os.pathsep}{os.environ.get('PYTHONPATH', '')}"},
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    for parameter, placement in (
        ("q.weight", "Shard(dim=0)"),
        ("q.bias", "Shard(dim=0)"),
        ("o.weight", "Shard(dim=1)"),
        ("o.bias", "Replicate()"),
    ):
        assert f"blocks.0.attn.{parameter} ({placement},)" in result.stdout, parameter
