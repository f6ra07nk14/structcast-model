"""Single-node checkpoint publication and restore."""

from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
import json
from math import isfinite
from pathlib import Path
from shutil import rmtree
from tempfile import mkdtemp
from typing import TYPE_CHECKING, Any, TypeVar
from uuid import uuid4

from structcast_model.base_trainer import BestCriterion
from structcast_model.loggers.base import Logger

if TYPE_CHECKING:
    import torch.distributed as dist
else:
    from structcast.utils.lazy_import import LazyModuleImporter

    dist = LazyModuleImporter("torch.distributed")

_T = TypeVar("_T")


def primary(distributed: bool, action: Callable[[], _T]) -> _T:
    """Share a small result or an I/O failure before peers proceed."""
    if not distributed:
        return action()
    message: list[Any] = [None, None]
    if dist.get_rank() == 0:
        try:
            message[0] = action()
        except Exception as exc:
            message[1] = f"{type(exc).__name__}: {exc}"
    dist.broadcast_object_list(message, src=0)
    if message[1] is not None:
        raise RuntimeError(message[1])
    return message[0]


def _layout(storage: str) -> dict[str, str]:
    suffix = {"pt": ".pt", "npz": ".npz", "dcp": "", "orbax": ""}[storage]
    return {"weights": f"weights{suffix}", "resume": f"resume{suffix}"}


@contextmanager
def saving(
    logger: Logger, bests: Sequence[BestCriterion[Any]], *, storage: str, distributed: bool = False
) -> Iterator[Path]:
    """Stage one epoch on shared disk and publish it only after all writers finish."""
    directory, reference = primary(
        distributed, lambda: (Path(mkdtemp(prefix="scm-")), logger.checkpoint_reference(f"checkpoint-{uuid4().hex}"))
    )
    yield directory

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
        rmtree(directory)

    if distributed:
        dist.barrier()
    primary(distributed, publish)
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
    distributed: bool = False,
) -> Iterator[tuple[Path, str]]:
    """Download once, validate completion and restore matching criteria by name and direction."""

    def fetch() -> tuple[Path, Path | None, str, list[dict[str, Any]]]:
        path = Path(reference)
        staging = None
        if not path.exists():
            staging = Path(mkdtemp(prefix="scm-download-"))
            path = logger.download_checkpoint(reference, staging)
        if not path.is_dir():
            raise ValueError(f"Expected a checkpoint directory at {path}.")
        manifest = json.loads((path / "manifest.json").read_text())
        storage = manifest.get("format")
        if storage not in formats:
            raise ValueError(f"Unexpected checkpoint format {storage!r}. Expected one of {formats}.")
        for key, name in _layout(storage).items():
            if manifest.get(key) != name or not (path / name).exists():
                raise ValueError(f"Invalid {key} location for {storage} checkpoint at {path}.")
        return path, staging, storage, manifest["bests"]

    path, staging, storage, records = primary(distributed, fetch)
    history = {(r["target"], r["mode"]): r for r in records}
    yield path, storage
    for best in bests:
        if record := history.get((best.target, best.mode)):
            best.restore(record["value"], record["step"], record["reference"])
    if staging:
        if distributed:
            dist.barrier()
        primary(distributed, lambda: rmtree(staging))
