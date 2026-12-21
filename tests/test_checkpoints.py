"""Epoch publication and history across runs."""

import json
from pathlib import Path
from shutil import copytree
from typing import Any

import pytest

from structcast_model.base_trainer import BestCriterion
from structcast_model.checkpoints import loading, saving
from structcast_model.loggers.base import NullLogger
from tests.fakes import SteppedInfo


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
    assert not (path / "manifest.json").exists()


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
