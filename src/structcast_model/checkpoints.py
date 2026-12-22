"""Single-node checkpoint publication and restore."""

from collections.abc import Callable, Iterator, Sequence
from contextlib import ExitStack, contextmanager
import json
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Protocol, TypeVar, runtime_checkable
from uuid import uuid4

from structcast_model.base_trainer import BestCriterion
from structcast_model.loggers.base import Logger

_T = TypeVar("_T")


@runtime_checkable
class CheckpointStrategy(Protocol):
    """Coordinate shared files and logger operations across processes."""

    def primary(self, action: Callable[[], _T]) -> _T:
        """Run an action once and share its result or failure."""

    def barrier(self) -> None:
        """Wait for all participating processes."""


def _primary(strategy: CheckpointStrategy | None, action: Callable[[], _T]) -> _T:
    return action() if strategy is None else strategy.primary(action)


def _layout(storage: str) -> dict[str, str]:
    suffix = {"pt": ".pt", "npz": ".npz", "dcp": "", "orbax": ""}[storage]
    return {"weights": f"weights{suffix}", "resume": f"resume{suffix}"}


@contextmanager
def saving(
    logger: Logger, bests: Sequence[BestCriterion[Any]], *, storage: str, strategy: CheckpointStrategy | None = None
) -> Iterator[Path]:
    """Stage one epoch on shared disk and publish it only after all writers finish."""

    def stage() -> tuple[Path, str]:
        directory = stack.enter_context(TemporaryDirectory(prefix="scm-"))
        return Path(directory), logger.checkpoint_reference(f"checkpoint-{uuid4().hex}")

    def publish() -> None:
        records = [
            {
                "target": b.target,
                "mode": b.mode,
                "step": b.step,
                "value": b.value if isfinite(b.value) else None,
                "reference": reference if b.save and b.improved else b.reference,
            }
            for b in bests
        ]
        layout = _layout(storage)
        if not all((directory / name).exists() for name in layout.values()):
            raise ValueError(f"Incomplete {storage} checkpoint in {directory}.")
        manifest = {"reference": reference, "format": storage, **layout, "bests": records}
        (directory / "manifest.json").write_text(json.dumps(manifest, allow_nan=False))
        logger.publish_checkpoint(directory, reference)
        stack.close()

    with ExitStack() as stack:
        directory, reference = _primary(strategy, stage)
        yield directory
        if strategy is not None:
            strategy.barrier()
        _primary(strategy, publish)
    for best in bests:
        if best.save and best.improved:
            best.reference = reference


@contextmanager
def loading(
    logger: Logger,
    reference: str,
    bests: Sequence[BestCriterion[Any]],
    *,
    formats: tuple[str, ...],
    strategy: CheckpointStrategy | None = None,
) -> Iterator[tuple[Path, str]]:
    """Download once, validate completion and restore matching criteria by name and direction."""

    def fetch() -> tuple[Path, bool, str, list[dict[str, Any]]]:
        path = Path(reference)
        remote = not path.exists()
        if remote:
            staging = stack.enter_context(TemporaryDirectory(prefix="scm-download-"))
            path = logger.download_checkpoint(reference, Path(staging))
        if not path.is_dir():
            raise ValueError(f"Expected a checkpoint directory at {path}.")
        manifest = json.loads((path / "manifest.json").read_text())
        storage = manifest.get("format")
        if storage not in formats:
            raise ValueError(f"Unexpected checkpoint format {storage!r}. Expected one of {formats}.")
        for key, name in _layout(storage).items():
            if manifest.get(key) != name or not (path / name).exists():
                raise ValueError(f"Invalid {key} location for {storage} checkpoint at {path}.")
        return path, remote, storage, manifest["bests"]

    with ExitStack() as stack:
        path, remote, storage, records = _primary(strategy, fetch)
        history = {(r["target"], r["mode"]): r for r in records}
        yield path, storage
        if remote:
            if strategy is not None:
                strategy.barrier()
            _primary(strategy, stack.close)
    for best in bests:
        if record := history.get((best.target, best.mode)):
            best.restore(record["value"], record["step"], record["reference"])
