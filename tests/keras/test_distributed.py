"""Tests for the Keras distributed strategy.

Two kinds of test live here. The validation matrix runs in process, against whichever backend the
session resolved Keras on -- a rejected cell is rejected by that backend, so each one is asserted in
the lane that can reach it, and the three lanes of the verification matrix cover all of them.

Everything else needs devices or ranks a process cannot gain after Keras started: JAX fixes its
device count from `XLA_FLAGS` at import, TensorFlow refuses a logical-device configuration once its
runtime is initialized, and torch ranks are separate processes. Those tests therefore run a script
in a subprocess that sets its own `KERAS_BACKEND` before importing anything, the way
`tests/flax/test_distributed.py` re-runs its work for a device count -- which also makes them
independent of the lane they are collected in.
"""

from __future__ import annotations

from collections import OrderedDict
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

import numpy as np
import pytest

import keras
from structcast_model.builders.keras import KerasBuilder, KerasLearnerBuilder
from structcast_model.keras.adapters import select_backend_adapter
from structcast_model.keras.distributed import REJECTED, KerasDistributedStrategy
from tests import FIXTURES_DIR

CFG_DIR = FIXTURES_DIR / "cfg" / "keras"
BACKEND = keras.backend.backend()
TIMEOUT = 600
"""Seconds a subprocess script may take; importing a framework and tracing a step is a few of them."""

JAX_DEVICES = {"backend": "jax", "XLA_FLAGS": "--xla_force_host_platform_device_count=8"}
"""How a JAX subprocess is started: eight CPU devices, fixed before JAX is imported."""


@pytest.fixture(scope="module")
def generated(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Build the linear model and learner fixtures once, for the subprocess scripts to load."""
    directory = tmp_path_factory.mktemp("generated")
    KerasBuilder.from_path(CFG_DIR / "Linear.yaml")()(directory / "model.py")
    KerasLearnerBuilder.from_path(CFG_DIR / "LinearLearner.yaml")()(directory / "learner.py")
    return directory


def _run(source: str, tmp_path: Path, *args: str, backend: str, **environment: str) -> dict[str, Any]:
    """Run *source* in a subprocess pinned to *backend* and parse the JSON it prints last."""
    script = tmp_path / f"{backend}_script.py"
    script.write_text(source)
    result = subprocess.run(
        [sys.executable, str(script), *args],
        capture_output=True,
        text=True,
        timeout=TIMEOUT,
        check=False,
        # The lane's own backend must not leak in: the script picks the one it is testing.
        env={**os.environ, "KERAS_BACKEND": backend, **environment},
    )
    assert result.returncode == 0, result.stderr
    return dict(json.loads(result.stdout.splitlines()[-1]))


# ---------------------------------------------------------------------------
# Validation: what a strategy refuses before a model exists
# ---------------------------------------------------------------------------


def test_single_device_consumes_the_whole_dataset() -> None:
    """Loader partitioning and seeding must address the only data replica."""
    strategy = KerasDistributedStrategy()
    assert (strategy.data_rank, strategy.data_world_size) == (0, 1)


def test_an_unknown_preset_is_refused() -> None:
    """A typo'd preset must fail at configuration time, not silently train on one device."""
    with pytest.raises(ValueError, match="Unknown preset"):
        KerasDistributedStrategy(preset="zero2")  # type: ignore[arg-type]  # the point is the runtime guard


def test_an_unknown_tactic_is_refused() -> None:
    """A custom rule table naming a tactic that does not exist must fail before any model is built."""
    with pytest.raises(ValueError, match="Unknown sharding tactic"):
        KerasDistributedStrategy(preset="fsdp", rules=[(".*", "zero1")])


def test_rules_given_to_a_preset_that_replicates_are_refused() -> None:
    """Only fsdp and tp split anything, so rules handed to another preset would be silently ignored."""
    with pytest.raises(ValueError, match="Sharding rules only decide"):
        KerasDistributedStrategy(preset="dp", rules=[(".*", "fsdp")])


def test_the_tp_preset_without_rules_is_refused() -> None:
    """It has no table of its own, so an accepted run would replicate everything and report success.

    Which layers pair up into a column/row split is the model's own shape, and unlike the Flax twin a
    Keras variable carries no annotation of its own to fall back on. Refused on every backend, before
    the (preset, backend) matrix speaks, because a missing plan is a mistake everywhere.
    """
    with pytest.raises(ValueError, match="has no table of its own"):
        KerasDistributedStrategy(preset="tp")


def test_a_model_axis_tactic_is_refused_on_a_preset_without_one() -> None:
    """`column` and `row` name a mesh axis only the tp preset builds, on every backend."""
    with pytest.raises(ValueError, match='splits a variable along the "model" axis'):
        KerasDistributedStrategy(preset="fsdp", rules=[(".*", "row")])


@pytest.mark.skipif(BACKEND == "jax", reason="fsdp is supported on the jax backend, and asserted below.")
def test_fsdp_is_refused_on_a_backend_that_cannot_shard() -> None:
    """The two rejected cells fail silently otherwise, so each is refused with its own reason.

    TensorFlow would replicate every variable through a `keras.distribution` prototype that does
    nothing, and torch FSDP2 would leave the Keras variables pointing at the parameters it replaced:
    both train on and report success, which is why the preset is refused rather than approximated.
    A refusal is only useful if it says which of the two it is and what to run instead, so the
    reason is asserted by its substance rather than against the constant it was raised from.
    """
    with pytest.raises(ValueError, match="is not available") as error:
        KerasDistributedStrategy(preset="fsdp")

    message = str(error.value)
    assert message == REJECTED[("fsdp", BACKEND)]
    if BACKEND == "tensorflow":
        assert "distribute_value" in message
    else:
        assert "keras-team/keras#23418" in message
        assert "caches" in message
    assert 'Use the "dp" preset' in message


@pytest.mark.skipif(BACKEND != "jax", reason="fsdp is only available on the jax backend.")
def test_fsdp_is_accepted_on_the_jax_backend() -> None:
    """The one supported cell of the sharding column must construct, or the matrix says nothing."""
    assert KerasDistributedStrategy(preset="fsdp").preset == "fsdp"


@pytest.mark.skipif(BACKEND == "jax", reason="tp is supported on the jax backend, and asserted below.")
def test_tp_is_refused_on_a_backend_that_cannot_split_a_layer() -> None:
    """Both rejected cells train replicated variables and report success, so each is refused by name.

    TensorFlow would route the split through a `keras.distribution` prototype that does nothing, and
    torch has no `keras.distribution` implementation at all -- neither raises on its own, which is
    what makes a refusal at construction the only place the run can still be stopped.
    """
    with pytest.raises(ValueError, match="is not available") as error:
        KerasDistributedStrategy(preset="tp", rules=[(".*", "column")])

    message = str(error.value)
    assert message == REJECTED[("tp", BACKEND)]
    assert 'Use the "dp" preset' in message


@pytest.mark.skipif(BACKEND != "jax", reason="tp is only available on the jax backend.")
def test_tp_is_accepted_with_rules_on_the_jax_backend() -> None:
    """The guard that keeps rules out of the replicating presets must let the tp ones through."""
    assert KerasDistributedStrategy(preset="tp", rules=[(".*kernel", "column")]).preset == "tp"


@pytest.mark.skipif(BACKEND != "torch", reason="Only the torch backend takes its ranks from the launcher.")
def test_a_device_count_is_refused_on_torch() -> None:
    """Torch ranks come from torchrun, so a count bound here would be quietly ignored."""
    with pytest.raises(ValueError, match="takes its number of ranks from the launcher"):
        KerasDistributedStrategy(preset="dp", devices=2)


@pytest.mark.skipif(BACKEND == "torch", reason="The torch backend refuses a device count outright.")
def test_a_device_count_outside_the_available_range_is_refused() -> None:
    """A negative count silently drops devices from the tail, so the run would span fewer than asked.

    The count the message names has to be the machine's own, or it sends the reader after a limit
    nothing here has: a range computed from the already-truncated list reports `1 and 0` for the
    count below, on a session that does have a device.
    """
    available = len(keras.distribution.list_devices())

    with pytest.raises(ValueError, match=f"Keras exposes {available}: the count must be between 1 and {available}"):
        KerasDistributedStrategy(preset="dp", devices=-1)


# ---------------------------------------------------------------------------
# The single preset, which every backend runs
# ---------------------------------------------------------------------------


def test_the_single_preset_touches_nothing() -> None:
    """Single-device training must stay the plain path: nothing activated, nothing wrapped or placed."""
    strategy = KerasDistributedStrategy()
    models: OrderedDict[str, Any] = OrderedDict(model=object())
    batch = {"x": [[1.0, 2.0]], "y": [[3.0]]}

    with strategy.activate():
        pass

    assert strategy.wrap(models) is models
    assert strategy.shard_batch(batch) == batch
    assert strategy.replicas == 1
    assert strategy.is_main


def test_compile_refuses_arguments_it_cannot_honor() -> None:
    """The backend adapter owns step compilation, so arguments handed here would be dropped."""
    strategy = KerasDistributedStrategy()
    step = object()

    assert strategy.compile(step, None) is step
    with pytest.raises(ValueError, match="compiled by the backend adapter"):
        strategy.compile(step, {"jit_compile": True})


def test_load_state_dict_refuses_a_missing_state() -> None:
    """A resume without a state must stop the run, not start it from freshly initialized weights."""
    with pytest.raises(ValueError, match="required to resume"):
        KerasDistributedStrategy().load_state_dict({}, {}, None, None)


# ---------------------------------------------------------------------------
# JAX: keras.distribution, in subprocesses owning their device count
# ---------------------------------------------------------------------------


JAX_SCRIPT = """
import json, sys
from importlib.util import module_from_spec, spec_from_file_location
import numpy as np
import keras
from structcast_model.keras.distributed import KerasDistributedStrategy
from structcast_model.keras.trainer import initial_model

def load(path, name):
    spec = spec_from_file_location(name, path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

directory, preset, devices = sys.argv[1], sys.argv[2], int(sys.argv[3]) or None
rules = json.loads(sys.argv[4]) if len(sys.argv) > 4 else None
strategy = KerasDistributedStrategy(preset=preset, devices=devices, rules=rules)
# Before the model: a JAX variable reads the active distribution while it is created.
with strategy.activate():
    keras.utils.set_random_seed(0)
    model = initial_model(load(directory + "/model.py", "generated_model").Model(), {"x": (4,)})
    learner = load(directory + "/learner.py", "generated_learner").Learner(model=model)
strategy.wrap_steps(learner)

rows = [[1.0, 0.5, -0.5, 2.0], [0.0, 1.0, 1.0, -1.0], [2.0, 0.0, 1.0, 0.5], [-1.0, 1.0, 0.0, 1.0]]
x = np.asarray(rows * 2, "float32")
y = np.asarray([[1.0, -1.0], [0.5, 0.25], [0.0, 1.0], [-0.5, 0.5]] * 2, "float32")
# Read where the strategy placed them, before a step recomputes them.
# The "single" preset activates no distribution, so its arrays report a plain device sharding.
variables = {v.path: str(getattr(v.value.sharding, "spec", "single")) for v in model.variables}
losses = [learner.training_step(x=x, y=y)["loss"] for _ in range(3)]
batch = strategy.shard_batch({"x": x, "y": y})
if preset in ("fsdp", "tp"):
    from pathlib import Path
    from tempfile import TemporaryDirectory
    from structcast_model.loggers.state_backends import save_checkpoint, load_checkpoint, orbax_weights_to_numpy
    with TemporaryDirectory() as temp:
        state = strategy.state_dict(learner.models, learner.optimizers, native=True)
        before = model.variables[0].value
        save_checkpoint(Path(temp), state, orbax=True)
        exported = orbax_weights_to_numpy(Path(temp) / "weights" / "models")["model"]
        for part in model.variables[0].path.split("/"):
            exported = exported[part]
        assert isinstance(exported, np.ndarray)
        np.testing.assert_array_equal(exported, before)
        model.variables[0].assign(np.zeros(before.shape, "float32"))
        restored = load_checkpoint(Path(temp), state, orbax=True)
        strategy.load_state_dict(learner.models, learner.optimizers, None, restored)
        assert model.variables[0].value.sharding == before.sharding
        np.testing.assert_array_equal(model.variables[0].value, before)
print(json.dumps({
    "replicas": strategy.replicas,
    "variables": variables,
    # The "single" preset hands the batch back untouched, hence the numpy fallback.
    "batch": {k: str(getattr(getattr(v, "sharding", None), "spec", "single")) for k, v in batch.items()},
    # Floats, not tensors: what a step reports is what the tracker averages and the loggers write.
    "losses": [float(keras.ops.convert_to_numpy(loss)) for loss in losses],
    "kernel": np.asarray(keras.ops.convert_to_numpy(model.variables[0].value)).tolist(),
}))
"""


@pytest.fixture(scope="module")
def jax_reference(tmp_path_factory: pytest.TempPathFactory, generated: Path) -> dict[str, Any]:
    """Run the same three steps on one JAX device, as the yardstick every preset must match."""
    return _run(JAX_SCRIPT, tmp_path_factory.mktemp("jax_reference"), str(generated), "single", "0", **JAX_DEVICES)


@pytest.mark.parametrize("preset", ["dp", "fsdp"])
def test_a_jax_preset_trains_to_the_losses_of_one_device(
    preset: str, tmp_path: Path, generated: Path, jax_reference: dict[str, Any]
) -> None:
    """A run must not depend on how many devices it was given, or a sharded run cannot be trusted.

    The reported criteria are the yardstick twice over: they must be plain floats -- the tracker
    averages floats -- and they must be the *global* values. A step whose reductions stopped at the
    slice its device holds would report a quarter of the batch and log it as the epoch's loss.
    """
    result = _run(JAX_SCRIPT, tmp_path, str(generated), preset, "4", **JAX_DEVICES)

    assert result["replicas"] == 4
    assert result["batch"] == {"x": "P('batch', None)", "y": "P('batch', None)"}
    assert result["losses"] == pytest.approx(jax_reference["losses"], rel=1e-6)
    assert np.allclose(result["kernel"], jax_reference["kernel"], rtol=1e-6)


def test_the_jax_dp_preset_replicates_every_variable(tmp_path: Path, generated: Path) -> None:
    """Data parallelism is exactly that: whole variables everywhere, one slice of the batch each."""
    result = _run(JAX_SCRIPT, tmp_path, str(generated), "dp", "4", **JAX_DEVICES)

    assert set(result["variables"].values()) == {"P(None, None)", "P(None,)"}


def test_the_jax_fsdp_preset_shards_the_leading_dimension_of_what_it_can_divide(
    tmp_path: Path, generated: Path
) -> None:
    """Sharding is what the preset exists for, and only the kernel is a candidate.

    The 4x2 kernel's leading dimension divides by two devices, so it is split; the bias has one
    dimension, which is the batch axis' own, and stays whole on every device.
    """
    result = _run(JAX_SCRIPT, tmp_path, str(generated), "fsdp", "2", **JAX_DEVICES)

    assert result["replicas"] == 2
    assert sorted(result["variables"].values()) == ["P('batch', None)", "P(None,)"]


def test_the_jax_tp_preset_splits_a_column_parallel_layer_and_its_bias(
    tmp_path: Path, generated: Path, jax_reference: dict[str, Any]
) -> None:
    """A column-parallel split takes the bias with it: it belongs to the output dimension.

    The batch axis of the `tp` mesh is one device wide, so every device runs the whole batch through
    its own slice of the layer -- `replicas` is 1 and the batch is placed whole. The losses are the
    yardstick: a split that changed them would be a wrong answer, not a faster one.
    """
    rules = json.dumps([["kernel", "column"], ["bias", "column"]])

    result = _run(JAX_SCRIPT, tmp_path, str(generated), "tp", "2", rules, **JAX_DEVICES)

    assert result["replicas"] == 1
    assert sorted(result["variables"].values()) == ["P('model',)", "P(None, 'model')"]
    assert result["losses"] == pytest.approx(jax_reference["losses"], rel=1e-6)
    assert np.allclose(result["kernel"], jax_reference["kernel"], rtol=1e-6)


def test_the_jax_tp_preset_leaves_a_row_parallel_bias_whole(
    tmp_path: Path, generated: Path, jax_reference: dict[str, Any]
) -> None:
    """The one tensor-parallel mistake that reports a plausible loss instead of an error.

    A row-parallel layer reduces partial products across the model axis, so a bias split along it --
    or added once per shard -- is counted as many times as the axis is wide. The rule table asks for
    `row` on both variables here and the tactic must still leave the bias replicated.
    """
    rules = json.dumps([["kernel", "row"], ["bias", "row"]])

    result = _run(JAX_SCRIPT, tmp_path, str(generated), "tp", "2", rules, **JAX_DEVICES)

    assert sorted(result["variables"].values()) == ["P('model', None)", "P(None,)"]
    assert result["losses"] == pytest.approx(jax_reference["losses"], rel=1e-6)


UNMATCHED_RULES_SCRIPT = """
import json
import keras
from structcast_model.keras.distributed import KerasDistributedStrategy

strategy = KerasDistributedStrategy(preset="tp", devices=2,
                                    rules=[["kernel", "column"], ["kernle", "row"]])
with strategy.activate():
    model = keras.Sequential([keras.Input(shape=(4,)), keras.layers.Dense(4)])
try:
    strategy.wrap({"model": model})
    print(json.dumps({"error": ""}))
except ValueError as error:
    print(json.dumps({"error": str(error)}))
"""


def test_a_rule_matching_no_variable_is_refused(tmp_path: Path) -> None:
    """A typo'd rule leaves its variables replicated and says nothing, so wrap refuses the table.

    Wrap is the first moment the table can be checked at all -- the variables only exist once the
    models are built -- and it is still before the first step. The message has to name the pattern:
    a table of a dozen rules gives no other way to find the one that never fired.
    """
    result = _run(UNMATCHED_RULES_SCRIPT, tmp_path, **JAX_DEVICES)

    assert "matched no variable" in result["error"]
    assert "kernle" in result["error"]


def test_the_jax_fsdp_preset_replicates_what_the_devices_do_not_divide(tmp_path: Path, generated: Path) -> None:
    """A variable the mesh cannot split falls back to replication rather than failing the run.

    Four rows over eight devices is that case, and the alternative -- an error deep inside variable
    creation -- would make the preset unusable for any model whose shapes are not multiples of the
    device count.
    """
    result = _run(JAX_SCRIPT, tmp_path, str(generated), "fsdp", "8", **JAX_DEVICES)

    assert result["replicas"] == 8
    assert set(result["variables"].values()) == {"P(None, None)", "P(None,)"}


SHARDED_RESUME_SCRIPT = """
import json, sys
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from shutil import copytree
import numpy as np
import keras
from structcast_model.base_trainer import SimpleDataProvider
from structcast_model.keras.distributed import KerasDistributedStrategy
from structcast_model.keras.trainer import (
    KerasTracker, KerasTrainer, KerasTrainingStateSaver, initial_model, restore_training_state
)
from structcast_model.loggers.base import NullLogger

def load(path, name):
    spec = spec_from_file_location(name, path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

directory, out, preset, rules, devices = sys.argv[1], Path(sys.argv[2]), sys.argv[3], sys.argv[4], sys.argv[5]
strategy = KerasDistributedStrategy(preset=preset, devices=int(devices), rules=json.loads(rules))
with strategy.activate():
    keras.utils.set_random_seed(0)
    model = initial_model(load(directory + "/model.py", "generated_model").Model(), {"x": (4,)})
    learner = load(directory + "/learner.py", "generated_learner").Learner(model=model)
strategy.wrap_steps(learner)
kernel = model.variables[0]
layout = kernel.value.sharding

class Recorder(NullLogger):
    def publish_checkpoint(self, directory, reference):
        copytree(directory, out / "saved")

if not (out / "saved").exists():
    batch = {"x": np.ones((2, 4), "float32"), "y": np.zeros((2, 2), "float32")}
    KerasTrainer(
        learner=learner,
        tracker=KerasTracker.from_criteria(["loss"]),
        data=SimpleDataProvider(training_dataset=[batch]),
        callbacks=[KerasTrainingStateSaver(logger=Recorder(), strategy=strategy)],
    ).fit(epochs=1)
else:
    restore_training_state(
        resume=str(out / "saved"), strategy=strategy, models=learner.models, learner=learner, start_epoch=1,
        logger=NullLogger(),
    )
print(json.dumps({
    "format": json.loads((out / "saved" / "manifest.json").read_text())["format"],
    "kernel": np.asarray(keras.ops.convert_to_numpy(kernel.value)).tolist(),
    "layout": kernel.value.sharding == layout,
}))
"""


@pytest.mark.parametrize(
    ("preset", "rules"), [("fsdp", None), ("tp", [["kernel", "column"], ["bias", "column"]])], ids=["fsdp", "tp"]
)
def test_a_sharded_jax_run_checkpoints_through_orbax_and_resumes_onto_its_layout(
    preset: str, rules: list[list[str]] | None, tmp_path: Path, generated: Path
) -> None:
    """Both sharding presets keep their arrays native: an Orbax checkpoint, restored against the live layout.

    A host archive would gather every shard onto one host to write it, which is what sharding a
    model is meant to avoid, so `tp` has to take the Orbax path exactly as `fsdp` does. The resume is
    a fresh process with a single device, as a run continued on a smaller machine is: the saved
    shardings name devices it does not have, so only a restore read against the layout of the
    variables this run built puts the arrays anywhere at all. Both halves go through the saver and
    the resume the training command uses.
    """
    arguments = [str(generated), str(tmp_path / "run"), preset, json.dumps(rules)]
    (tmp_path / "run").mkdir()

    saved = _run(SHARDED_RESUME_SCRIPT, tmp_path, *arguments, "2", **JAX_DEVICES)
    resumed = _run(
        SHARDED_RESUME_SCRIPT,
        tmp_path,
        *arguments,
        "1",
        backend="jax",
        XLA_FLAGS="--xla_force_host_platform_device_count=1",
    )

    assert saved["format"] == "orbax"
    assert resumed["layout"]
    assert resumed["kernel"] == saved["kernel"]


# ---------------------------------------------------------------------------
# TensorFlow: MirroredStrategy, in a subprocess owning its logical devices
# ---------------------------------------------------------------------------


TENSORFLOW_SCRIPT = """
import json, sys
from importlib.util import module_from_spec, spec_from_file_location
import numpy as np
import tensorflow as tf

# Before anything initializes the TensorFlow runtime, which fixes the logical device list.
cpus = tf.config.list_physical_devices("CPU")
tf.config.set_logical_device_configuration(cpus[0], [tf.config.LogicalDeviceConfiguration()] * 2)

import keras
from structcast_model.keras.distributed import KerasDistributedStrategy
from structcast_model.keras.trainer import initial_model

def load(path, name):
    spec = spec_from_file_location(name, path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

directory, preset = sys.argv[1], sys.argv[2]
strategy = KerasDistributedStrategy(preset=preset)
# Before the models: MirroredStrategy mirrors only the variables created inside its scope.
with strategy.activate():
    keras.utils.set_random_seed(0)
    model = initial_model(load(directory + "/model.py", "generated_model").Model(), {"x": (4,)})
    learner = load(directory + "/learner.py", "generated_learner").Learner(model=model)
strategy.wrap_steps(learner)

# The same batch either way: whole on one device, split two rows per replica under "dp".
x = np.asarray([[1.0, 0.5, -0.5, 2.0], [0.0, 1.0, 1.0, -1.0], [2.0, 0.0, 1.0, 0.5], [-1.0, 1.0, 0.0, 1.0]], "f4")
y = np.asarray([[1.0, -1.0], [0.5, 0.25], [0.0, 1.0], [-0.5, 0.5]], "float32")
kernel = np.asarray(keras.ops.convert_to_numpy(model.variables[0].value))
bias = np.asarray(keras.ops.convert_to_numpy(model.variables[1].value))
losses, counters = [], []
for _ in range(3):
    losses.append(float(keras.ops.convert_to_numpy(learner.training_step(x=x, y=y)["loss"])))
    counters.append([learner.steps, learner.updates, learner.has_updated])
print(json.dumps({
    "replicas": strategy.replicas,
    "mirrored": type(model.variables[0].value).__name__,
    "losses": losses,
    "counters": counters,
    # The whole batch's error, computed off the initial weights without TensorFlow: the value the
    # first step has to report if the two replicas' criteria were reduced rather than picked from.
    "expected": float(np.mean((x @ kernel + bias - y) ** 2)),
    "inference": float(keras.ops.convert_to_numpy(learner.inference_step(x=x, y=y)["loss"])),
    "kernel": np.asarray(keras.ops.convert_to_numpy(model.variables[0].value)).tolist(),
}))
"""


@pytest.fixture(scope="module")
def tensorflow_reference(tmp_path_factory: pytest.TempPathFactory, generated: Path) -> dict[str, Any]:
    """Run the same three steps on one TensorFlow device, as the yardstick `dp` must match."""
    directory = tmp_path_factory.mktemp("tensorflow_reference")
    return _run(TENSORFLOW_SCRIPT, directory, str(generated), "single", backend="tensorflow")


def test_the_tensorflow_dp_preset_trains_under_mirrored_strategy(
    tmp_path: Path, generated: Path, tensorflow_reference: dict[str, Any]
) -> None:
    """Two mirrored replicas train, and what they report is one reduced number.

    `MirroredStrategy.run` hands back a per-replica value, which the tracker would turn into a
    meaningless average of one replica's slice -- or fail on outright. The first step's loss is
    therefore compared with the whole batch's error, computed from the initial weights with numpy:
    a value reduced with `ReduceOp.MEAN` matches it, a single replica's half does not.

    The remaining steps are compared with the same batch trained whole on one device, exactly as the
    JAX presets are: `dp` means the mean of the per-replica gradients on every backend, and the
    Keras TensorFlow optimizer all-reduces them with `ReduceOp.SUM` -- so without the strategy's
    scaling this run would take steps twice the size and diverge from the reference by the second.

    The counters are asserted beside them because the replicated wrapper must leave the learner's
    host bookkeeping eager: it wraps the inner flow, not the public step.
    """
    result = _run(TENSORFLOW_SCRIPT, tmp_path, str(generated), "dp", backend="tensorflow")

    assert result["replicas"] == 2
    assert result["mirrored"] == "MirroredVariable"
    assert result["losses"][0] == pytest.approx(result["expected"], rel=1e-5)
    assert result["losses"][1] < result["losses"][0]
    assert result["inference"] < result["losses"][0]
    # No accumulation window here, so every step lands an update: [steps, updates, has_updated].
    assert result["counters"] == [[1, 1, True], [2, 2, True], [3, 3, True]]
    assert result["losses"] == pytest.approx(tensorflow_reference["losses"], rel=1e-5)
    assert np.allclose(result["kernel"], tensorflow_reference["kernel"], rtol=1e-5)


@pytest.fixture(scope="module")
def loss_class(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Build the same fixtures with the loss written as a `keras.losses.Loss` instead of a function.

    That one word is the whole difference from `generated`, and it is the difference that matters
    under a `tf.distribute` strategy: only the class form goes through Keras' loss reduction, which
    is where the per-replica value is normalized by the global batch.
    """
    directory = tmp_path_factory.mktemp("loss_class")
    template = (CFG_DIR / "LinearLearner.yaml").read_text()
    learner = template.replace(
        "LAYER: [_obj_, {_addr_: keras.losses.mean_squared_error}]",
        "LAYER: [_obj_, {_addr_: keras.losses.MeanSquaredError}, _call_]",
    )
    assert learner != template, "the fixture's loss layer moved: this test no longer builds a loss class"
    (directory / "LinearLearner.yaml").write_text(learner)
    KerasBuilder.from_path(CFG_DIR / "Linear.yaml")()(directory / "model.py")
    KerasLearnerBuilder.from_path(directory / "LinearLearner.yaml")()(directory / "learner.py")
    return directory


@pytest.fixture(scope="module")
def loss_class_reference(tmp_path_factory: pytest.TempPathFactory, loss_class: Path) -> dict[str, Any]:
    """Run the loss-class learner's three steps on one TensorFlow device, as the yardstick for `dp`."""
    directory = tmp_path_factory.mktemp("loss_class_reference")
    return _run(TENSORFLOW_SCRIPT, directory, str(loss_class), "single", backend="tensorflow")


def test_a_keras_loss_class_reports_and_trains_the_same_under_dp(
    tmp_path: Path, loss_class: Path, loss_class_reference: dict[str, Any]
) -> None:
    """A `keras.losses.Loss` must mean the same number on one device and on two.

    The H200 tier-1 `dp` run of `cfg/keras/learners/ImageClassifierShowcase.yaml` reported every loss
    divided by the replica count -- 2.65 on one device, 1.31 on two, 0.66 on four, training and
    validation alike, while the accuracies beside them stayed put. A `keras.losses.Loss` reduced over
    the batch divides by the *global* batch under a `tf.distribute` strategy, so the replica's value
    is already a fraction of the whole batch's loss and averaging the replicas keeps it that way,
    while an accuracy -- a `keras.ops` expression like every other criterion -- is not scaled at all.
    A run reporting loss/N poisons every comparison against another strategy and every loss-based
    checkpoint criterion (`--lower-criterion`), which reads the very same reduced value.

    The same scaling reaches the gradients: the flow's loss is what the tape differentiates, and the
    strategy divides it by the replica count once more for the optimizer's SUM all-reduce, so a
    scaled loss also trains at a fraction of the learning rate. The kernel is therefore asserted
    beside the losses, against the same steps taken whole on one device.
    """
    result = _run(TENSORFLOW_SCRIPT, tmp_path, str(loss_class), "dp", backend="tensorflow")

    assert result["replicas"] == 2
    assert result["losses"][0] == pytest.approx(result["expected"], rel=1e-5)
    assert result["losses"] == pytest.approx(loss_class_reference["losses"], rel=1e-5)
    # The validation half of the same defect: one inference flow, one reduction, one loss layer.
    assert result["inference"] == pytest.approx(loss_class_reference["inference"], rel=1e-5)
    assert np.allclose(result["kernel"], loss_class_reference["kernel"], rtol=1e-5)


TENSORFLOW_EMA_SCRIPT = """
import json, sys
from importlib.util import module_from_spec, spec_from_file_location
import numpy as np
import tensorflow as tf

# Before anything initializes the TensorFlow runtime, which fixes the logical device list.
cpus = tf.config.list_physical_devices("CPU")
tf.config.set_logical_device_configuration(cpus[0], [tf.config.LogicalDeviceConfiguration()] * 2)

import keras
from structcast_model.keras.distributed import KerasDistributedStrategy
from structcast_model.keras.trainer import initial_model

def load(path, name):
    spec = spec_from_file_location(name, path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

def values(variables):
    return [np.asarray(keras.ops.convert_to_numpy(v.value)) for v in variables]

def error(weights):
    return float(np.mean((x @ weights[0] + weights[1] - y) ** 2))

directory = sys.argv[1]
strategy = KerasDistributedStrategy(preset="dp")
with strategy.activate():
    keras.utils.set_random_seed(0)
    model = initial_model(load(directory + "/model.py", "generated_model").Model(), {"x": (4,)})
    learner = load(directory + "/learner.py", "generated_learner").Learner(model=model)
strategy.wrap_steps(learner)

x = np.asarray([[1.0, 0.5, -0.5, 2.0], [0.0, 1.0, 1.0, -1.0], [2.0, 0.0, 1.0, 0.5], [-1.0, 1.0, 0.0, 1.0]], "f4")
y = np.asarray([[1.0, -1.0], [0.5, 0.25], [0.0, 1.0], [-0.5, 0.5]], "float32")
for _ in range(3):
    learner.training_step(x=x, y=y)
optimizer = learner.optimizers["optimizer"]
weights, averages = values(model.trainable_variables), values(optimizer._model_variables_moving_average)
loss = float(keras.ops.convert_to_numpy(learner.inference_step(x=x, y=y)["loss"]))
print(json.dumps({
    "mirrored": type(model.trainable_variables[0].value).__name__,
    "loss": loss,
    # Both computed here, without TensorFlow, off the two sets of weights the swap moves between.
    "averaged": error(averages),
    "trained": error(weights),
    "weights_moved": max(float(np.abs(a - b).max()) for a, b in zip(weights, values(model.trainable_variables))),
    "averages_moved": max(
        float(np.abs(a - b).max())
        for a, b in zip(averages, values(optimizer._model_variables_moving_average))
    ),
}))
"""


@pytest.fixture(scope="module")
def averaged(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Build the same fixtures with an optimizer that keeps an exponential moving average.

    Those two keywords are the whole difference from `generated`, and they are what puts a second
    mirrored copy of every weight beside the first -- the copy `inference_step` swaps in.
    """
    directory = tmp_path_factory.mktemp("averaged")
    template = (CFG_DIR / "LinearLearner.yaml").read_text()
    learner = template.replace(
        "          learning_rate: 0.1\n",
        "          learning_rate: 0.1\n          use_ema: true\n          ema_momentum: 0.5\n",
    )
    assert learner != template, "the fixture's optimizer moved: this test no longer declares an EMA"
    (directory / "LinearLearner.yaml").write_text(learner)
    KerasBuilder.from_path(CFG_DIR / "Linear.yaml")()(directory / "model.py")
    KerasLearnerBuilder.from_path(directory / "LinearLearner.yaml")()(directory / "learner.py")
    return directory


def test_the_averaged_inference_step_swaps_every_mirrored_replica(tmp_path: Path, averaged: Path) -> None:
    """Assigning a mirrored variable from the host reaches every replica, so the swap needs no branch.

    `keras.callbacks.SwapEMAWeights` routes its TensorFlow swap through
    `strategy.extended.update` and adds the average in and out again to spare the temporary. Neither
    is copied here: `inference_step` stays eager under a `MirroredStrategy` (only the inner flow is
    replicated), where a plain `assign` already updates both replicas, and the addition trick is not
    exact enough to hand training back the weights it paused on. The loss below is what proves the
    replicas agree -- it is reduced over both, and the second replica owns the batch rows the
    hand-computed value covers.
    """
    result = _run(TENSORFLOW_EMA_SCRIPT, tmp_path, str(averaged), backend="tensorflow")

    assert result["mirrored"] == "MirroredVariable"
    assert result["loss"] == pytest.approx(result["averaged"], rel=1e-5)
    assert result["loss"] != pytest.approx(result["trained"], rel=1e-5)
    assert result["weights_moved"] == 0.0
    assert result["averages_moved"] == 0.0


TENSORFLOW_CLI_SCRIPT = """
import json, os, sys

import numpy as np
import tensorflow as tf

# Before anything initializes the TensorFlow runtime, which fixes the logical device list. Guarded
# because the run below loads this same file back as an object pattern, which re-executes it.
try:
    cpus = tf.config.list_physical_devices("CPU")
    tf.config.set_logical_device_configuration(cpus[0], [tf.config.LogicalDeviceConfiguration()] * 2)
except RuntimeError:
    pass

from structcast_model.keras.trainer import KerasTrainer

X = np.asarray([[1.0, 0.5, -0.5, 2.0], [0.0, 1.0, 1.0, -1.0], [2.0, 0.0, 1.0, 0.5], [-1.0, 1.0, 0.0, 1.0]], "f4")
Y = np.asarray([[1.0, -1.0], [0.5, 0.25], [0.0, 1.0], [-0.5, 0.5]], "float32")

def batches():
    return [{"x": X, "y": Y}]

class Recorder(KerasTrainer):
    # Reads what the command built, from inside the loop it hands the built run to.
    def fit(self, *args, **kwargs):
        optimizer = next(iter(self.learner.optimizers.values()))
        variables = {
            "model": type(self.learner.models["model"].variables[0].value).__name__,
            "optimizer": type(optimizer.variables[0].value).__name__,
            # Reported because the configuration above is guarded: a MirroredStrategy on one device
            # still hands back MirroredVariable, so this count is the only thing saying the run
            # under test was the two-device one.
            "cpus": len(tf.config.list_logical_devices("CPU")),
        }
        with open(os.environ["PROBE_OUT"], "w") as handle:
            json.dump(variables, handle)
        return super().fit(*args, **kwargs)

if __name__ == "__main__":
    import mlflow
    from typer.testing import CliRunner
    from structcast_model.commands.cmd_keras import app

    directory, out = sys.argv[1], sys.argv[2]
    os.environ["PROBE_OUT"] = out + "/variables.json"
    mlflow.set_tracking_uri(out + "/mlruns")
    result = CliRunner().invoke(app, [
        "train",
        "model: [_obj_, {_addr_: Model, _file_: " + directory + "/model.py}, _call_]",
        "--backend", "tensorflow",
        "--shape", "x: [4]",
        "--learner", "[_obj_, {_addr_: Learner, _file_: " + directory + "/learner.py}]",
        "--training-dataset", "[_obj_, {_addr_: batches, _file_: " + __file__ + "}, _call_]",
        "--trainer", "[_obj_, {_addr_: Recorder, _file_: " + __file__ + "}]",
        "--strategy", "dp",
        "--compile", "true",
        "--epochs", "1",
        "--lower-criterion", "loss",
        "--experiment", "keras-tf-dp",
        "--ci",
    ])
    assert result.exit_code == 0, result.output + str(result.exception)
    with open(os.environ["PROBE_OUT"]) as handle:
        print(json.dumps(json.load(handle)))
"""


def test_the_training_command_builds_the_learner_under_the_mirrored_scope(tmp_path: Path, generated: Path) -> None:
    """The command's own ordering is what a run gets, and only a scope it builds inside mirrors.

    `MirroredStrategy` mirrors the variables created inside its scope and nothing else, so a command
    that built the models there but the learner afterwards would leave every optimizer variable --
    the step counter, the momenta -- unmirrored next to mirrored weights, which is only visible on
    more than one device. The whole run therefore goes through the CLI here, in the one subprocess
    that has two of them.
    """
    output = tmp_path / "run"
    output.mkdir()

    result = _run(TENSORFLOW_CLI_SCRIPT, tmp_path, str(generated), str(output), backend="tensorflow")

    assert result == {"model": "MirroredVariable", "optimizer": "MirroredVariable", "cpus": 2}


@pytest.mark.skipif(BACKEND != "tensorflow", reason="Only the tensorflow path traces the replicated call.")
def test_the_mirrored_wrapper_takes_the_runs_compile_arguments(monkeypatch: pytest.MonkeyPatch) -> None:
    """The graph this preset wraps the replicated call in is traced with the run's own options.

    The preset needs that graph whether or not `--compile` was given, so a bare `tf.function` here
    looks right and silently runs the one case the flag has no say over: a `jit_compile` or a
    `reduce_retracing` the run asked for would be honored by every step the adapter built and
    dropped by the one call that spans them. Nothing in a run's output tells the two apart, so the
    proof is an argument `tf.function` cannot take: it has to reach it and be refused. One device is
    enough, since what is asserted is the tracing, not the reduction.
    """
    monkeypatch.setattr(select_backend_adapter(), "compile_kw", {"not_a_tf_function_argument": True})

    class _Learner:
        """The smallest learner reaching the tracing: one inner flow, and the mapping naming it."""

        def _training_step(self, **batch: Any) -> dict[str, Any]:
            return batch

        @property
        def flow_functions(self) -> dict[str, Any]:
            return {"_training_step": self._training_step}

    strategy = KerasDistributedStrategy(preset="dp", devices=1)
    with strategy.activate():
        pass

    with pytest.raises(TypeError, match="not_a_tf_function_argument"):
        strategy.wrap_steps(_Learner())


@pytest.mark.skipif(BACKEND != "tensorflow", reason="Only the tensorflow path needs the inner flows.")
def test_the_mirrored_path_refuses_a_learner_exposing_no_flow_functions() -> None:
    """Wrapping the public steps instead would trace the counters, so an empty mapping is an error.

    A generated learner hands its inner flows over and keeps `training_step` eager, so the host-side
    counters keep running in Python. Wrapping a public step instead traces that
    bookkeeping into a `tf.function`, where the increments freeze at trace time and the run reports
    counts that never move -- silently. `flow_functions` is part of the `Learner` protocol for
    exactly this reason, and a mapping that is empty here is refused rather than worked around. One
    device is enough: what is asserted is the refusal, not the reduction.
    """

    class _Learner:
        """The smallest learner reaching the check: public steps, and no flows to replicate."""

        flow_functions: dict[str, Any] = {}

        def training_step(self, **batch: Any) -> dict[str, Any]:
            return batch

        def inference_step(self, **batch: Any) -> dict[str, Any]:
            return batch

    strategy = KerasDistributedStrategy(preset="dp", devices=1)
    with strategy.activate():
        pass

    with pytest.raises(ValueError, match="needs the learner's flow_functions"):
        strategy.wrap_steps(_Learner())


# ---------------------------------------------------------------------------
# torch: DistributedDataParallel, in a subprocess spawning two gloo ranks
# ---------------------------------------------------------------------------


TORCH_SCRIPT = """
import json, sys, time
from importlib.util import module_from_spec, spec_from_file_location
import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

X = np.asarray([[1.0, 0.5, -0.5, 2.0], [0.0, 1.0, 1.0, -1.0], [2.0, 0.0, 1.0, 0.5], [-1.0, 1.0, 0.0, 1.0]], "f4")
Y = np.asarray([[1.0, -1.0], [0.5, 0.25], [0.0, 1.0], [-0.5, 0.5]], "float32")

def load(path, name):
    spec = spec_from_file_location(name, path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

def kernel_of(model):
    import keras

    return np.asarray(keras.ops.convert_to_numpy(model.variables[0].value)).tolist()

def build(directory, preset, seed):
    import keras
    from structcast_model.keras.distributed import KerasDistributedStrategy
    from structcast_model.keras.trainer import initial_model

    strategy = KerasDistributedStrategy(preset=preset)
    with strategy.activate():
        # One seed per rank, not one for the run: the ranks have to be made identical by the
        # broadcast below, not by the habit of seeding them the same way.
        keras.utils.set_random_seed(seed)
        model = initial_model(load(directory + "/model.py", "generated_model").Model(), {"x": (4,)})
        # A normalization layer nobody trains, whose statistics each rank would otherwise diverge.
        norm = keras.layers.BatchNormalization()
        norm.build((None, 4))
        # A layer whose only variable is the integer RNG state of its seed generator: not a
        # statistic, and not something an all-reduce and a division could even produce.
        drop = keras.layers.Dropout(0.5)
        drop.build((None, 4))
        kernels = {"seeded_kernel": kernel_of(model)}
        strategy.sync_initial_weights({"model": model, "norm": norm})
        kernels["synced_kernel"] = kernel_of(model)
        models = strategy.wrap({"model": model})
        base = load(directory + "/learner.py", "generated_learner").Learner

        # The two loose layers are handed to the learner, since a saver reads the models off it.
        # `models` is a view the generated class assembles from its own attributes on every read,
        # so they are added by overriding it rather than by mutating what one read returned.
        class Learner(base):
            @property
            def models(self):
                return {**super().models, "norm": norm, "drop": drop}

        learner = Learner(**models)
    strategy.wrap_steps(learner)
    return strategy, model, norm, learner, kernels

# Saves a training state the way a run does: through the callback the training CLI registers.
def checkpoint(strategy, learner, x, y, out):
    from structcast_model.base_trainer import SimpleDataProvider
    from structcast_model.keras.trainer import KerasTracker, KerasTrainer, KerasTrainingStateSaver
    from structcast_model.loggers.base import NullLogger

    from pathlib import Path
    from shutil import copytree
    from structcast_model.keras.trainer import restore_training_state
    from structcast_model.loggers.state_backends import load_checkpoint
    target = Path(out) / "checkpoint"

    class Recorder(NullLogger):
        def publish_checkpoint(self, directory, reference):
            copytree(directory, target)

        def download_checkpoint(self, reference, directory):
            return copytree(target, directory / "fetched")

    # Count this rank's writes: they land in rank 0's staging directory, where a second writer races it.
    saver_globals = KerasTrainingStateSaver.on_epoch_end.__globals__
    save = saver_globals["save_checkpoint"]
    writes = []

    def counted(*args, **kwargs):
        writes.append(True)
        return save(*args, **kwargs)

    saver_globals["save_checkpoint"] = counted
    recorder = Recorder() if strategy.is_main else NullLogger()
    saver = KerasTrainingStateSaver(logger=recorder, strategy=strategy)
    saver.on_epoch_end(KerasTrainer(
        learner=learner,
        tracker=KerasTracker.from_criteria(["loss"]),
        data=SimpleDataProvider(training_dataset=[{"x": x, "y": y}]),
        callbacks=[saver],
    ))
    before = kernel_of(learner.models["model"])
    learner.models["model"].variables[0].assign(np.zeros_like(before))
    if not strategy.is_main:
        # This rank reads the shared download a second after rank 0 has, as a slower rank does: only
        # the barrier keeps rank 0 from removing the download before this rank has read it.
        share = strategy.primary

        def late(action):
            result = share(action)
            time.sleep(1)
            return result

        strategy.primary = late
    restore_training_state(
        resume="download", strategy=strategy, models=learner.models, learner=learner, start_epoch=1, logger=recorder
    )
    assert kernel_of(learner.models["model"]) == before
    return load_checkpoint(target, orbax=strategy.sharded), len(writes), kernel_of(learner.models["model"])

# Reads one variable back out of a saved state, which nests it under the segments of its path.
def saved(state, variable):
    for key in variable.path.split("/"):
        state = state[key]
    return np.asarray(state).tolist()

def report(model, norm, loss):
    import keras

    return {
        "loss": float(keras.ops.convert_to_numpy(loss)),
        "kernel": kernel_of(model),
        "moving_mean": np.asarray(keras.ops.convert_to_numpy(norm.moving_mean.value)).tolist(),
    }

def worker(rank, directory, out):
    dist.init_process_group(backend="gloo", init_method="file://" + out + "/init", rank=rank, world_size=2)
    import keras

    strategy, model, norm, learner, kernels = build(directory, "dp", rank)
    half = slice(rank * 2, rank * 2 + 2)
    # Each rank sees its own slice, as its loader would hand it: the strategy places nothing here.
    loss = learner.training_step(x=X[half], y=Y[half])["loss"]
    norm(keras.ops.convert_to_tensor(X[half]), training=True)
    before = np.asarray(keras.ops.convert_to_numpy(norm.moving_mean.value)).tolist()
    state, writes, restored = checkpoint(strategy, learner, X[half], Y[half], out)
    payload = report(model, norm, loss)
    payload.update(kernels)
    payload["moving_mean_before"] = before
    payload["saved_moving_mean"] = saved(state["models"]["norm"], norm.moving_mean)
    payload["saved_kernel"] = saved(state["models"]["model"], model.variables[0])
    payload["writes"] = writes
    payload["restored_kernel"] = restored
    torch.save(payload, out + "/rank" + str(rank) + ".pt")

if __name__ == "__main__":
    directory, out = sys.argv[1], sys.argv[2]
    import keras

    strategy, model, norm, learner, kernels = build(directory, "single", 0)
    reference = report(model, norm, learner.training_step(x=X, y=Y)["loss"])
    mp.spawn(worker, args=(directory, out), nprocs=2, join=True)
    ranks = [torch.load(out + "/rank" + str(rank) + ".pt", weights_only=False) for rank in range(2)]
    print(json.dumps({"reference": reference, "ranks": ranks}))
"""


@pytest.fixture(scope="module")
def torch_ranks(tmp_path_factory: pytest.TempPathFactory, generated: Path) -> dict[str, Any]:
    """Run the two-rank gloo probe once: spawning it is expensive and every assertion reads one run."""
    directory = tmp_path_factory.mktemp("torch_ranks")
    output = directory / "ranks"
    output.mkdir()
    return _run(TORCH_SCRIPT, directory, str(generated), str(output), backend="torch")


def test_the_torch_dp_preset_averages_the_gradients_and_the_criteria(torch_ranks: dict[str, Any]) -> None:
    """Two ranks training half a batch each must land exactly where one rank on the whole batch does.

    That is the whole contract of the preset, and it covers both halves of it: the weights after the
    step prove `DistributedDataParallel` averaged the gradients into the `.grad` the backend adapter
    reads off each Keras variable, and the reported loss proves the criteria were all-reduced --
    without which every rank would log the loss of its own slice.
    """
    result = torch_ranks
    rank0, rank1 = result["ranks"]
    assert rank0["loss"] == pytest.approx(result["reference"]["loss"], rel=1e-5)
    assert rank1["loss"] == pytest.approx(rank0["loss"], rel=1e-6)
    assert np.allclose(rank0["kernel"], result["reference"]["kernel"], rtol=1e-5)
    # Identical weights on both ranks, or the two would drift apart step after step.
    assert np.allclose(rank0["kernel"], rank1["kernel"], rtol=1e-6)


def test_the_torch_dp_preset_starts_every_rank_from_rank_zeros_weights(torch_ranks: dict[str, Any]) -> None:
    """The ranks must be made identical by the broadcast, not by the habit of seeding them the same.

    The strategy broadcasts initial weights so a run
    whose ranks initialize apart -- a seed derived from the rank, a weight file read on rank 0 only
    -- would otherwise train two different models against one averaged gradient and report neither.
    The ranks here are seeded differently on purpose, so a missing broadcast shows up immediately.
    """
    rank0, rank1 = torch_ranks["ranks"]

    assert rank0["seeded_kernel"] != rank1["seeded_kernel"]
    assert np.array_equal(rank0["synced_kernel"], rank0["seeded_kernel"])
    assert np.array_equal(rank1["synced_kernel"], rank0["seeded_kernel"])


def test_the_torch_dp_preset_reconciles_the_normalization_statistics_when_a_state_is_saved(
    torch_ranks: dict[str, Any],
) -> None:
    """Moving statistics are the one piece of state DDP does not keep in step, so the strategy does.

    A Keras normalization layer keeps them in variables, which the torch backend makes
    `torch.nn.Parameter`s with `requires_grad=False` -- not buffers -- so DDP neither broadcasts nor
    reduces them, and `SyncBatchNorm` conversion cannot see a Keras layer at all. Each rank
    therefore ends an epoch with the statistics of its own slice; they are averaged where the state
    is read, so the checkpoint and the next epoch hold the whole batch's statistics.

    The state is produced by the saver the training CLI registers, not by calling the strategy by
    hand: reconciliation that the run's own checkpoint path does not go through is reconciliation
    that never happens. The assertions pin all three halves: the ranks did diverge, they were
    reconciled in place, and what the saver wrote is the reconciled value.
    """
    rank0, rank1 = torch_ranks["ranks"]

    assert rank0["moving_mean_before"] != rank1["moving_mean_before"]
    assert rank0["moving_mean"] == pytest.approx(rank1["moving_mean"], rel=1e-6)
    expected = [(a + b) / 2 for a, b in zip(rank0["moving_mean_before"], rank1["moving_mean_before"], strict=True)]
    assert rank0["moving_mean"] == pytest.approx(expected, rel=1e-6)
    assert rank0["saved_moving_mean"] == pytest.approx(expected, rel=1e-6)


def test_the_torch_dp_preset_writes_each_checkpoint_from_rank_zero_alone(torch_ranks: dict[str, Any]) -> None:
    """Every rank holds the same state, so one writer is enough and a second one only races it.

    The ranks share rank 0's staging directory, so a peer writing as well would write the same files
    at the same time as rank 0, and the publication that follows could read a half-written archive.
    """
    rank0, rank1 = torch_ranks["ranks"]

    assert [rank0["writes"], rank1["writes"]] == [1, 0]


def test_the_torch_dp_preset_keeps_the_download_until_every_rank_has_restored(torch_ranks: dict[str, Any]) -> None:
    """One rank downloads the state and every rank reads that copy, so it must outlive the slowest reader.

    Rank 1 reads the download a second after rank 0 here. Without a barrier between the restore and
    the cleanup, rank 0 removes the download while rank 1 still has to read it, and rank 1 fails
    with a missing file -- which happens on a real run whenever one rank is slower than another.
    """
    rank0, rank1 = torch_ranks["ranks"]

    assert rank1["restored_kernel"] == rank0["restored_kernel"] == rank0["saved_kernel"]


def test_tensorflow_resume_preserves_replica_local_statistics(tmp_path: Path) -> None:
    """The primary replica supplies inference weights, while resume needs both running means."""
    result = _run(
        """
import json
from pathlib import Path
import tensorflow as tf
tf.config.set_logical_device_configuration(
    tf.config.list_physical_devices("CPU")[0], [tf.config.LogicalDeviceConfiguration()] * 2
)
import keras
from structcast_model.keras.distributed import KerasDistributedStrategy
from structcast_model.loggers.state_backends import save_checkpoint, load_checkpoint

strategy = KerasDistributedStrategy(preset="dp")
with strategy.activate():
    norm = keras.layers.BatchNormalization(momentum=0.)
    model = keras.Sequential([keras.Input((1,)), norm])

def step():
    rank = tf.distribute.get_replica_context().replica_id_in_sync_group
    return model(tf.ones((2, 1)) * tf.cast(rank + 1, tf.float32), training=True)

strategy._mirrored.run(step)
state = strategy.state_dict({"model": model})
directory = Path(__file__).parent
save_checkpoint(directory, state, orbax=False)
norm.moving_mean.assign([0.])
strategy.load_state_dict({"model": model}, {}, None, load_checkpoint(directory, orbax=False))
print(json.dumps({"means": [float(v.numpy()[0]) for v in norm.moving_mean.value.values]}))
""",
        tmp_path,
        backend="tensorflow",
    )
    assert result["means"] == [1.0, 2.0]


def test_tensorflow_dp_state_is_refused_on_another_replica_count(tmp_path: Path) -> None:
    """Replica-local statistics belong to the topology that wrote them, so another one is refused.

    Two replicas whose normalization statistics diverged cannot be folded onto one replica without
    dropping one of them, and nothing in the state says which one the resumed run should keep. The
    run resuming here has its own model built the same way on one device, so every variable lines up
    and only the replica count is wrong; the refusal comes before anything is assigned.
    """
    result = _run(
        """
import json
import tensorflow as tf
tf.config.set_logical_device_configuration(
    tf.config.list_physical_devices("CPU")[0], [tf.config.LogicalDeviceConfiguration()] * 2
)
import keras
from structcast_model.keras.distributed import KerasDistributedStrategy

def build():
    return keras.Sequential([keras.Input((1,)), keras.layers.BatchNormalization(momentum=0.)])

strategy = KerasDistributedStrategy(preset="dp")
with strategy.activate():
    model = build()

def step():
    rank = tf.distribute.get_replica_context().replica_id_in_sync_group
    return model(tf.ones((2, 1)) * tf.cast(rank + 1, tf.float32), training=True)

strategy._mirrored.run(step)
state = strategy.state_dict({"model": model})
# A fresh process would number the layers from scratch, which is what lines the paths up.
keras.backend.clear_session()
single = build()
try:
    KerasDistributedStrategy().load_state_dict({"model": single}, {}, None, state)
    error = ""
except ValueError as refusal:
    error = str(refusal)
print(json.dumps({"error": error, "mean": float(single.layers[0].moving_mean.numpy()[0])}))
""",
        tmp_path,
        backend="tensorflow",
    )

    assert "requires the saved replica count" in result["error"]
    assert result["mean"] == 0.0


def test_tensorflow_replica_count_change_is_refused_without_replica_local_state(tmp_path: Path) -> None:
    """A dp replica count is part of the topology, so changing it on resume is refused.

    A Dense-only model has no replica-local entries, so its values would load on any replica count.
    The refusal must still happen: moving between dp and single changes the topology. It happens
    before anything is assigned, so the resumed kernel keeps its initial value in either direction.
    """
    result = _run(
        """
import json
import tensorflow as tf
tf.config.set_logical_device_configuration(
    tf.config.list_physical_devices("CPU")[0], [tf.config.LogicalDeviceConfiguration()] * 2
)
import keras
from structcast_model.keras.distributed import KerasDistributedStrategy

def build():
    return keras.Sequential([keras.Input((1,)), keras.layers.Dense(1, kernel_initializer="ones")])

def resume(saver, loader):
    keras.backend.clear_session()
    with saver.activate():
        model = build()
    model.layers[0].kernel.assign([[5.0]])
    state = saver.state_dict({"model": model})
    # A fresh process would number the layers from scratch, which is what lines the paths up.
    keras.backend.clear_session()
    with loader.activate():
        resumed = build()
    try:
        loader.load_state_dict({"model": resumed}, {}, None, state)
        error = ""
    except ValueError as refusal:
        error = str(refusal)
    kernel = float(resumed.layers[0].kernel.numpy()[0][0])
    return {"replica_local": "replicas" in state, "error": error, "kernel": kernel}

dp_to_single = resume(KerasDistributedStrategy(preset="dp"), KerasDistributedStrategy())
single_to_dp = resume(KerasDistributedStrategy(), KerasDistributedStrategy(preset="dp"))
print(json.dumps({"dp_to_single": dp_to_single, "single_to_dp": single_to_dp}))
""",
        tmp_path,
        backend="tensorflow",
    )

    for direction in result.values():
        assert not direction["replica_local"]
        assert "requires the saved replica count" in direction["error"]
        assert direction["kernel"] == 1.0
