"""Logger recording a training run to Weights & Biases."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory
from types import TracebackType
from typing import TYPE_CHECKING, Any

from structcast.utils.base import dump_yaml
from structcast.utils.lazy_import import try_import

from structcast_model.base_trainer import BaseInfo
from structcast_model.loggers.base import Logger, _epoch_metrics, _local_training_state
from structcast_model.loggers.state_backends import StateBackend, TorchStateBackend

with try_import() as _imports:
    import wandb


def _active_run_dir() -> Path:
    """The directory of the active run, which only exists between `__enter__` and `__exit__`.

    `wandb.run` is None outside a run, so resolving it here turns a misuse of the logger into one
    clear error instead of an `AttributeError` deep inside a file write.
    """
    if wandb.run is None:
        raise RuntimeError("No active wandb run: enter the WandbLogger context first.")
    return Path(wandb.run.dir)


@dataclass(kw_only=True, slots=True)
class WandbLogger(Logger):
    """Logger recording a run to Weights & Biases, with the same interface as `MLflowLogger`."""

    experiment: str
    """The project the run is recorded under."""

    state_backend: StateBackend = field(default_factory=TorchStateBackend)
    """The format training states are written and read in; the torch one unless a run asks otherwise."""

    def __post_init__(self) -> None:
        """Fail with an explanatory error when wandb is not installed."""
        _imports.check()

    def __enter__(self) -> "WandbLogger":
        """Start a run in the project named after the experiment."""
        wandb.init(project=self.experiment)
        return self

    def __exit__(
        self, exc_type: type[BaseException] | None, exc_value: BaseException | None, traceback: TracebackType | None
    ) -> None:
        """Finish the run, marking it failed when an exception is propagating."""
        wandb.finish(exit_code=0 if exc_type is None else 1)

    def log_params(self, params: Mapping[str, object]) -> None:
        """Log the run parameters."""
        wandb.config.update(dict(params))

    def log_dict(self, data: Mapping[str, object], name: str) -> None:
        """Write a dictionary into the run directory as YAML, matching what MLflow stores."""
        dump_yaml(dict(data), _active_run_dir() / name)

    def log_artifact(self, path: str) -> None:
        """Log a local file as an artifact."""
        wandb.save(path)

    def log_metric(self, name: str, value: float, step: int) -> None:
        """Log one metric value at the given step."""
        wandb.log({name: value}, step=step)

    def log_metrics(self, metrics: Mapping[str, float], step: int) -> None:
        """Log several metric values at the given step."""
        wandb.log(dict(metrics), step=step)

    def checkpoint_reference(self, name: str) -> str:
        """Identify the first version of a unique artifact owned by this run."""
        run = wandb.run
        if run is None:
            raise RuntimeError("A checkpoint requires an active W&B run.")
        return f"wandb://{run.entity}/{run.project}/{run.id}/{name}:v0"

    def publish_checkpoint(self, directory: Path, reference: str) -> None:
        """Commit all files together as one versioned artifact."""
        run = wandb.run
        if run is None:
            raise RuntimeError("A checkpoint requires an active W&B run.")
        name = reference.rsplit("/", 1)[1].split(":", maxsplit=1)[0]
        artifact = wandb.Artifact(name, type="checkpoint", metadata={"run": run.id})
        artifact.add_dir(str(directory))
        logged = run.log_artifact(artifact)
        if not run.offline:
            logged.wait()

    def download_checkpoint(self, reference: str, directory: Path) -> Path:
        """Fetch a specific artifact version from its source project."""
        if not reference.startswith("wandb://"):
            raise ValueError(f"Expected a wandb:// reference or local path, got {reference!r}.")
        entity, project, _, version = reference.removeprefix("wandb://").split("/", 3)
        artifact = wandb.Api().artifact(f"{entity}/{project}/{version}", type="checkpoint")
        return Path(artifact.download(root=str(directory)))

    def log_state_dict(self, states: Mapping[str, Any], name: str) -> None:
        """Save a state dictionary into the run directory, in the backend's format."""
        self.state_backend.save(states, _active_run_dir(), name)

    def fetch_training_state(self, reference: str) -> dict[str, Any]:
        """Load a saved training state from a `wandb://` reference or a local path.

        Args:
            reference (str): The training state location: `wandb://<entity>/<project>/<run_id>/<file>`
                or a local path.

        Returns:
            dict[str, Any]: The loaded training state.

        Raises:
            ValueError: If the reference is neither a `wandb://` reference nor an existing local path.
        """
        if reference.startswith("wandb://"):
            entity, project, run_id, filename = reference.removeprefix("wandb://").split("/", 3)
            with TemporaryDirectory() as directory:
                wandb.Api().run(f"{entity}/{project}/{run_id}").file(filename).download(root=directory, replace=True)
                return self.state_backend.load(Path(directory) / filename)
        return _local_training_state(
            reference, 'a "wandb://<entity>/<project>/<run_id>/<file>" reference', self.state_backend
        )

    def on_epoch_end(self, info: BaseInfo) -> None:
        """Log the criteria and learning rates of the finished epoch."""
        self.log_metrics(_epoch_metrics(info), step=info.epoch)


__all__ = ["WandbLogger"]


if not TYPE_CHECKING:
    import sys

    from structcast.utils.lazy_import import LazySelectedImporter

    sys.modules[__name__] = LazySelectedImporter(__name__, globals())
