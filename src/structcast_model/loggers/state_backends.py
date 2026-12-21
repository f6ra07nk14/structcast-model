"""Serialization backends the loggers write and read training states through.

A logger knows *where* a training state goes; a backend knows *what it looks like* on disk. Keeping
the two apart is what lets the same logger carry a torch checkpoint for one run and a Flax one for
the next, instead of growing a subclass per framework.
"""

from collections.abc import Mapping
import json
from pathlib import Path
import tarfile
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any

from typing_extensions import Protocol

if TYPE_CHECKING:
    import jax
    import numpy as np
    import orbax.checkpoint as ocp

    import torch
else:
    from structcast.utils.lazy_import import LazyModuleImporter

    jax = LazyModuleImporter("jax")
    np = LazyModuleImporter("numpy")
    ocp = LazyModuleImporter("orbax.checkpoint")
    torch = LazyModuleImporter("torch")

_JSON_ITEM = "__json__"
"""Archive member the Keras backend stores its non-array items in; `numpy` archives hold arrays only."""


class StateBackend(Protocol):
    """Reader and writer of one training-state file format.

    `load` returns state in **host memory** -- numpy arrays or CPU tensors, never device-resident
    state. Placing a restored state is the distributed strategy's job, because only the strategy
    knows the topology the resumed run has, and a backend that placed arrays itself would tie a
    checkpoint to the machine that wrote it.
    """

    suffix: str
    """Extension of the files this backend writes, leading dot included."""

    def save(self, states: Mapping[str, Any], directory: Path, name: str) -> Path:
        """Write *states* into *directory* as one file named after *name*, and return its path."""

    def load(self, path: Path) -> dict[str, Any]:
        """Read back a state this backend wrote, in host memory."""


class TorchStateBackend:
    """Training states as a single `torch.save` archive, the format every torch run has used."""

    suffix = ".pt"
    """Torch checkpoints are one pickle file."""

    def save(self, states: Mapping[str, Any], directory: Path, name: str) -> Path:
        """Pickle *states* into `directory/name.pt` and return that path."""
        path = directory / f"{name}{self.suffix}"
        torch.save(dict(states), path)
        return path

    def load(self, path: Path) -> dict[str, Any]:
        """Load a `torch.save` archive onto the host."""
        return torch.load(path, map_location="cpu", weights_only=True)


class FlaxStateBackend:
    """Single-file serialization for explicit logger state-dictionary calls.

    The Flax training callback writes Orbax directories directly with `save_checkpoint`.
    """

    suffix = ".tar.gz"
    """An orbax checkpoint is a directory; it travels packed."""

    def save(self, states: Mapping[str, Any], directory: Path, name: str) -> Path:
        """Write *states* as an orbax checkpoint and pack it into `directory/name.tar.gz`.

        Each top-level entry becomes one orbax item: an array tree is saved by the standard handler,
        anything JSON-serializable -- `meta`, and the `grad_scalers` a loss-scaled learner fills with
        plain numbers -- as plain JSON.
        """
        path = directory / f"{name}{self.suffix}"
        with TemporaryDirectory(ignore_cleanup_errors=True) as workspace:
            checkpoint = Path(workspace) / name
            save_orbax(checkpoint, states)
            with tarfile.open(path, "w:gz") as archive:
                for member in sorted(checkpoint.rglob("*")):
                    archive.add(member, arcname=str(member.relative_to(checkpoint)), recursive=False)
        return path

    def load(self, path: Path) -> dict[str, Any]:
        """Unpack and restore an archive written from host arrays."""
        if not hasattr(tarfile, "data_filter"):
            raise RuntimeError(
                "Reading a Flax training state needs the tarfile extraction filters added in Python 3.11.4, "
                "which this interpreter does not have. Extracting without them would let a crafted archive "
                "write outside the destination, so upgrade the interpreter instead."
            )
        with TemporaryDirectory() as workspace:
            checkpoint = Path(workspace) / "checkpoint"
            with tarfile.open(path, "r:gz") as archive:
                archive.extractall(checkpoint, filter="data")
            return load_orbax(checkpoint)


def save_orbax(path: Path, states: Mapping[str, Any]) -> None:
    """Write JAX arrays directly from their current mesh and metadata as JSON."""
    with ocp.Checkpointer(ocp.CompositeCheckpointHandler()) as checkpointer:
        items = {item: _save_item(item, value) for item, value in states.items()}
        checkpointer.save(path.resolve(), args=ocp.args.Composite(**items))


def load_orbax(path: Path, target: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Use the rebuilt model and optimizer layouts, including on a different mesh."""
    with ocp.Checkpointer(ocp.CompositeCheckpointHandler()) as checkpointer:
        if target is None:
            restored = dict(checkpointer.restore(path.resolve()))
            return {item: _sequence_keys(value) for item, value in restored.items()}
        items = {
            name: ocp.args.StandardRestore(target[name]) if name in target and target[name] else ocp.args.JsonRestore()
            for name in ("models", "optimizers", "meta", "grad_scalers")
            if (path / name).is_dir()
        }
        return dict(checkpointer.restore(path.resolve(), args=ocp.args.Composite(**items)))


def orbax_weights_to_numpy(path: Path) -> dict[str, Any]:
    """Read weights on a host that may not have the devices of the saved JAX mesh."""
    with ocp.PyTreeCheckpointer() as checkpointer:
        metadata = checkpointer.metadata(path.resolve()).item_metadata.tree
        arrays = jax.tree.map(lambda _: ocp.RestoreArgs(restore_type=np.ndarray), metadata)
        return dict(checkpointer.restore(path.resolve(), args=ocp.args.PyTreeRestore(restore_args=arrays)))


class KerasStateBackend:
    """Training states as one compressed numpy archive.

    A Keras state is path-keyed arrays on every backend -- the tree
    `keras.Model.get_state_tree(value_format="numpy_array")` describes -- so the whole payload is a
    tree of numpy arrays and needs no keras to read or write. The archive members are the paths
    joined by "/", which is the separator Keras already uses inside a variable path, so nesting the
    keys back on load reproduces the tree whichever depth it was flattened from. The items holding
    no arrays -- `meta`, and the always-empty `grad_scalers` -- travel as one JSON member.

    The state is backend-portable but a resume is not: `meta` carries the Keras backend that wrote
    it, and the Keras trainer's `restore_training_state` refuses a state from another one.
    """

    suffix = ".npz"
    """A numpy archive is one file."""

    def save(self, states: Mapping[str, Any], directory: Path, name: str) -> Path:
        """Write *states* into `directory/name.npz` and return that path."""
        path = directory / f"{name}{self.suffix}"
        arrays: dict[str, Any] = {}
        plain: dict[str, object] = {}
        for item, value in states.items():
            try:
                json.dumps(value)
            except TypeError:
                arrays.update(_flatten_arrays(value, item))
            else:
                plain[item] = value
        arrays[_JSON_ITEM] = np.array(json.dumps(plain))
        np.savez_compressed(path, **arrays)
        return path

    def load(self, path: Path) -> dict[str, Any]:
        """Read back an archive this backend wrote, as host numpy arrays nested under their paths."""
        restored: dict[str, Any] = {}
        with np.load(path) as archive:
            for key in archive.files:
                if key == _JSON_ITEM:
                    restored.update(json.loads(str(archive[key])))
                    continue
                *parents, leaf = key.split("/")
                branch = restored
                for part in parents:
                    branch = branch.setdefault(part, {})
                branch[leaf] = archive[key]
        return restored


def save_checkpoint(directory: Path, states: Mapping[str, Any], *, orbax: bool) -> None:
    """Separate the inference weights from the optimizer and other resume-only data."""
    weights = {"models": states["models"]}
    resume = {key: value for key, value in states.items() if key != "models"}
    for name, payload in (("weights", weights), ("resume", resume)):
        if orbax:
            save_orbax(directory / name, payload)
        else:
            KerasStateBackend().save(payload, directory, name)


def load_checkpoint(directory: Path, target: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Restore both halves of a checkpoint against the current JAX mesh when applicable."""
    if (directory / "weights").is_dir():
        return {**load_orbax(directory / "weights", target), **load_orbax(directory / "resume", target)}
    backend = KerasStateBackend()
    return {**backend.load(directory / "weights.npz"), **backend.load(directory / "resume.npz")}


def _flatten_arrays(value: object, prefix: str) -> "dict[str, np.ndarray]":
    """Flatten one array item into `numpy` archive members, keyed by their "/"-joined path."""
    if isinstance(value, Mapping):
        return {
            key: item for name, sub in value.items() for key, item in _flatten_arrays(sub, f"{prefix}/{name}").items()
        }
    array = np.asarray(value)
    if array.dtype.isbuiltin == 2:
        raise TypeError(
            f"training-state entry {prefix!r} holds {array.dtype.name} arrays, which a numpy archive cannot "
            "store without losing the element type. Keep the saved variables in a native numpy type "
            "(a keras mixed-precision policy keeps them float32)."
        )
    return {prefix: array}


def _save_item(item: str, value: Any) -> Any:
    """Return the orbax argument saving one top-level entry: JSON for plain data, arrays otherwise.

    An item is one or the other, never both, so a `meta` holding a numpy scalar next to its strings
    is refused here. Left to orbax it dies inside the array handler at the end of the first epoch,
    reporting the strings it cannot store rather than the entry that is actually wrong.
    """
    try:
        json.dumps(value)
    except TypeError as error:
        if (text := _text_path(value, ())) is not None:
            raise TypeError(
                f"training-state item {item!r} holds text at {'.'.join(text)!r}, so it has to be stored as "
                "JSON, but it is not JSON-serializable as a whole. Convert the offending entry to a plain "
                "value."
            ) from error
        return ocp.args.StandardSave(value)
    return ocp.args.JsonSave(value)


def _text_path(value: object, path: tuple[str, ...]) -> tuple[str, ...] | None:
    """Return the path of the first string inside *value*, or `None` when it holds none."""
    if isinstance(value, str):
        return path
    entries: list[tuple[object, object]]
    if isinstance(value, Mapping):
        entries = list(value.items())
    elif isinstance(value, (list, tuple)):
        entries = list(enumerate(value))
    else:
        return None
    for key, item in entries:
        if (found := _text_path(item, (*path, str(key)))) is not None:
            return found
    return None


def _sequence_keys(value: object) -> object:
    """Turn the digit keys orbax writes back into the integers the state was keyed by.

    Orbax stores every mapping key as a string, while an nnx pure state keys the entries of a
    sequence -- an optimizer's `opt_state` tuple -- by position, and restoring a state whose keys
    read `"0"` against a live one keyed `0` fails on the structure mismatch. The reverse mapping is
    unambiguous: every other key is a Python attribute name, which can never be all digits. It runs
    over the JSON items too, so a `meta` entry keyed by digits also comes back keyed by integers.
    """
    if not isinstance(value, dict):
        return value
    return {int(key) if key.isascii() and key.isdecimal() else key: _sequence_keys(item) for key, item in value.items()}


__all__ = [
    "FlaxStateBackend",
    "KerasStateBackend",
    "StateBackend",
    "TorchStateBackend",
    "load_checkpoint",
    "load_orbax",
    "orbax_weights_to_numpy",
    "save_checkpoint",
    "save_orbax",
]


if not TYPE_CHECKING:
    import sys

    from structcast.utils.lazy_import import LazySelectedImporter

    sys.modules[__name__] = LazySelectedImporter(__name__, globals())
