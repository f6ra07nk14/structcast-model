"""Shared Keras device and training-state helpers."""

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import numpy as np

import keras

if TYPE_CHECKING:
    import torch
else:
    from structcast.utils.lazy_import import LazyModuleImporter

    torch = LazyModuleImporter("torch")


def get_keras_device(device: str | None = None) -> str:
    """Get a list of available Keras devices."""
    if keras.backend.backend() == "torch":
        devices = [f"gpu:{index}" for index in range(torch.cuda.device_count())]
        devices.append("cpu:0")
    else:
        devices = list(keras.distribution.list_devices())
    if not devices:
        raise ValueError("No Keras devices are available.")
    if device is None:
        device = next(iter(devices))
    if device in devices:
        return device
    devices_str = ", ".join(f"{d!r}" for d in devices)
    raise ValueError(f"Specified device {device!r} is not available. Available devices: {devices_str}")


def collect_state_dict(
    models: Mapping[str, keras.Model],
    optimizers: Mapping[str, keras.optimizers.Optimizer] | None = None,
    *,
    native: bool = False,
    replica_count: int = 1,
) -> dict[str, Any]:
    """Read model and optimizer variables by Keras path, retaining native JAX arrays on request.

    Each named model and optimizer becomes a tree nesting its variables under the segments of
    `variable.path`, so a state is restored by assigning the matching paths back. It is not what
    `keras.Model.get_state_tree` returns -- that one groups by variable category first
    (`trainable_variables`, `optimizer_variables`, ...), which is the only shape
    `keras.Model.set_state_tree` accepts -- because `get_state_tree` reads the optimizer off the
    model, and a generated learner attaches none: its optimizers belong to the segments the adapter
    drives.

    This is the one place a run's state is read, so the distributed strategies rewire state
    collection here and nowhere else.

    Args:
        native: Retain the JAX arrays and their layouts for Orbax.
        replica_count: Number of TensorFlow replicas whose divergent values must survive resume.
        models (Mapping[str, keras.Model]): The models to read, by name.
        optimizers (Mapping[str, keras.optimizers.Optimizer] | None): The optimizers to read, by name.

    Returns:
        dict[str, Any]: The models and optimizers with any replica-local overrides.
    """
    state: dict[str, Any] = {"models": {}, "optimizers": {}}
    if replica_count > 1:
        state["replica_count"] = replica_count
    for kind, group in (("models", models), ("optimizers", optimizers or {})):
        for name, holder in group.items():
            state[kind][name] = {}
            for variable in holder.variables:
                value = variable.value
                raw = value.read_value() if hasattr(value, "read_value") else value
                primary = raw if native else np.asarray(keras.ops.convert_to_numpy(raw))
                path = [kind, name, *variable.path.split("/")]
                _store(state, path, primary)
                if replica_count > 1:
                    for index, replica in enumerate(getattr(value, "values", ())[1:], start=1):
                        local = replica.numpy()
                        if not np.array_equal(local, primary):
                            _store(state, ["replicas", str(index), *path], local)
    return state


def _store(tree: dict[str, Any], path: list[str], value: Any) -> None:
    """Nest one array under the segments of its variable path."""
    for part in path[:-1]:
        tree = tree.setdefault(part, {})
    tree[path[-1]] = value


def apply_state_dict(
    models: Mapping[str, keras.Model],
    optimizers: Mapping[str, keras.optimizers.Optimizer],
    states: Mapping[str, Any],
) -> None:
    """Assign a state :func:`collect_state_dict` produced back into live variables, by path.

    The inverse of the read, and the only writer: every variable of every named model and optimizer
    is looked up under the segments of its own `variable.path` and assigned the saved value. Nothing
    is created, so the optimizers must already be built -- the backend adapter builds them while the
    learner is constructed, before a resume can reach them.

    Args:
        models (Mapping[str, keras.Model]): The live models to restore into, by name.
        optimizers (Mapping[str, keras.optimizers.Optimizer]): The live optimizers to restore into, by name.
        states (Mapping[str, Any]): A payload holding the `models` and `optimizers` halves.

    Raises:
        ValueError: If the state holds no entry for a live model, optimizer or variable.
    """
    assignments = []
    for kind, live in (("model", models), ("optimizer", optimizers)):
        saved = states.get(f"{kind}s", {})
        for name, holder in live.items():
            if name not in saved:
                raise ValueError(
                    f'The training state carries no {kind} named "{name}", only {sorted(saved)}: it was saved '
                    "from a different configuration."
                )
            for variable in holder.variables:
                branch: Any = saved[name]
                for part in variable.path.split("/"):
                    if not isinstance(branch, Mapping) or part not in branch:
                        raise ValueError(
                            f'The training state holds no value for {kind} "{name}" variable "{variable.path}".'
                        )
                    branch = branch[part]
                assignments.append((variable, branch))
                replicas = getattr(variable.value, "values", ())
                for replica, values in states.get("replicas", {}).items():
                    local = values.get(f"{kind}s", {}).get(name, {})
                    for part in variable.path.split("/"):
                        if part not in local:
                            break
                        local = local[part]
                    else:
                        assignments.append((replicas[int(replica)], local))
    for target, value in assignments:
        # The backend may store another dtype than the one a variable declares (JAX keeps float64 as float32 unless
        # x64 is enabled), and the stored one is what the state was read from.
        stored = target.value if isinstance(target, keras.Variable) else target
        if tuple(target.shape) != np.shape(value) or keras.backend.standardize_dtype(stored.dtype) != str(value.dtype):
            raise ValueError(f"Checkpoint shape or dtype differs for variable {target.name!r}.")
    for target, value in assignments:
        target.assign(value)


__all__ = ["apply_state_dict", "collect_state_dict", "get_keras_device"]


if not TYPE_CHECKING:
    import sys

    from structcast.utils.lazy_import import LazySelectedImporter

    sys.modules[__name__] = LazySelectedImporter(__name__, globals())
