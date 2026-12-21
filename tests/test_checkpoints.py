"""Epoch publication and history across runs."""

from collections.abc import Callable
import json
from pathlib import Path
from shutil import copytree
from typing import Any, TypeVar

import pytest

from structcast_model.base_trainer import BestCriterion
from structcast_model.checkpoints import loading, saving
from structcast_model.loggers.base import NullLogger
from tests.fakes import SteppedInfo

_T = TypeVar("_T")


class LocalRun(NullLogger):
    """Store artifacts in a run-specific local directory."""

    def __init__(self, root: Path) -> None:
        """Set the directory for this run."""
        self.root = root

    def checkpoint_reference(self, name: str) -> str:
        """Resolve a run-scoped checkpoint path."""
        return str(self.root / name)

    def publish_checkpoint(self, directory: Path, reference: str) -> None:
        """Publish the complete directory."""
        copytree(directory, reference)


def test_best_records_share_weights_and_survive_partial_replacement(tmp_path: Path) -> None:
    """Only improved metrics should move to the new run, even at the same step."""

    def monitors() -> list[BestCriterion[Any]]:
        return [
            BestCriterion(target="loss", save=True),
            BestCriterion(target="accuracy", mode="max", save=True),
            BestCriterion(target="other"),
        ]

    info = SteppedInfo(current_step=4)
    info.logs().update(loss=2.0, accuracy=0.75, other=7.0)
    first = LocalRun(tmp_path / "first")
    bests = monitors()
    for best in bests:
        best.on_epoch_end(info)
    with saving(first, bests, storage="pt") as path:
        (path / "resume.pt").touch()
        (path / "weights.pt").write_bytes(b"first")
    (checkpoint,) = first.root.iterdir()
    second = LocalRun(tmp_path / "second")
    resumed = monitors()
    with loading(second, str(checkpoint), resumed, formats=("pt",)) as (path, _):
        assert (path / "weights.pt").read_bytes() == b"first"
    assert [(b.value, b.step) for b in resumed] == [(2, 4), (0.75, 4), (7, 4)]
    assert resumed[0].reference == resumed[1].reference == str(checkpoint)
    assert resumed[2].reference is None
    info.logs().update(loss=1.5)
    for best in resumed:
        best.on_epoch_end(info)
    with saving(second, resumed, storage="pt") as path:
        (path / "resume.pt").touch()
        (path / "weights.pt").write_bytes(b"second")
    (replacement,) = second.root.iterdir()
    assert resumed[0].reference == str(replacement)
    assert resumed[1].reference == str(checkpoint)
    assert json.loads((replacement / "manifest.json").read_text())["bests"][1]["reference"] == str(checkpoint)


def test_failed_save_never_publishes_a_manifest(tmp_path: Path) -> None:
    """An interrupted write must leave the remote run untouched."""
    with pytest.raises(OSError, match="write failed"), saving(LocalRun(tmp_path), [], storage="pt") as path:
        raise OSError("write failed")
    assert not list(tmp_path.iterdir())
    assert not path.exists()


def test_reading_uses_the_published_format_even_with_stale_shards(tmp_path: Path) -> None:
    """Stale DCP files must not change how full checkpoints load."""
    logger = LocalRun(tmp_path)
    with saving(logger, [], storage="pt") as path:
        (path / "weights.pt").touch()
        (path / "resume.pt").touch()
    (checkpoint,) = tmp_path.iterdir()
    (checkpoint / "weights").mkdir()
    with loading(logger, str(checkpoint), [], formats=("pt", "dcp")) as (_, storage):
        assert storage == "pt"
    with pytest.raises(ValueError, match="format"), loading(logger, str(checkpoint), [], formats=("orbax",)):
        pytest.fail("Reject incompatible checkpoint formats before restoring state.")


def test_strategy_coordinates_publication_and_remote_cleanup(tmp_path: Path) -> None:
    """Publish after all writers finish and delete the download only after all readers finish."""
    events: list[str] = []

    class Strategy:
        def primary(self, action: Callable[[], _T]) -> _T:
            events.append("primary")
            return action()

        def barrier(self) -> None:
            events.append("barrier")

    class RemoteRun(LocalRun):
        def download_checkpoint(self, reference: str, directory: Path) -> Path:
            return copytree(self.root / reference, directory / "download")

    strategy = Strategy()
    logger = RemoteRun(tmp_path)
    with saving(logger, [], storage="pt", strategy=strategy) as path:
        events.append("write")
        (path / "resume.pt").touch()
        (path / "weights.pt").touch()
    assert events == ["primary", "write", "barrier", "primary"]
    assert not path.exists()
    (checkpoint,) = tmp_path.iterdir()
    events.clear()
    with loading(logger, checkpoint.name, [], formats=("pt",), strategy=strategy) as (download, _):
        events.append("read")
        assert download.is_dir()
    assert events == ["primary", "read", "barrier", "primary"]
    assert not download.parent.exists()
    events.clear()
    with loading(logger, str(checkpoint), [], formats=("pt",), strategy=strategy) as (local, _):
        assert local == checkpoint
    assert events == ["primary"]
    assert local.is_dir()


def test_failed_download_removes_partial_files() -> None:
    """An interrupted download must not leave shards in temporary storage."""
    staging: list[Path] = []

    class InterruptedRun(NullLogger):
        def download_checkpoint(self, reference: str, directory: Path) -> Path:
            staging.append(directory)
            (directory / "partial").touch()
            raise OSError("download interrupted")

    with pytest.raises(OSError, match="download interrupted"), loading(InterruptedRun(), "remote", [], formats=("pt",)):
        pytest.fail("An incomplete download must never reach the reader.")
    assert not staging[0].exists()
