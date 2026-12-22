"""Epoch publication and history across runs."""

from collections.abc import Callable, Sequence
import json
from math import inf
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


def _write_epoch(path: Path) -> None:
    """Write both files of a complete pt epoch into its staging directory."""
    (path / "weights.pt").touch()
    (path / "resume.pt").touch()


def _publish(root: Path, bests: Sequence[BestCriterion[Any]]) -> Path:
    """Publish one complete epoch into a fresh run directory and return the checkpoint."""
    with saving(LocalRun(root), bests, storage="pt") as path:
        _write_epoch(path)
    (checkpoint,) = root.iterdir()
    return checkpoint


def _resume(checkpoint: Path, bests: Sequence[BestCriterion[Any]]) -> None:
    """Restore the best records of a published checkpoint into fresh monitors."""
    with loading(LocalRun(checkpoint.parent), str(checkpoint), bests, formats=("pt",)):
        pass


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


def test_failed_publication_still_removes_the_staged_epoch(tmp_path: Path) -> None:
    """Record the agreed behaviour: local staging cleanup does not depend on publication success.

    A fully written epoch whose upload fails is deleted with its staging directory, the caller
    sees the upload error, and no monitor points at weights that were never published.
    """
    staged: list[str] = []

    class FailingRun(LocalRun):
        def publish_checkpoint(self, directory: Path, reference: str) -> None:
            staged.extend(sorted(p.name for p in directory.iterdir()))
            raise OSError("upload failed")

    loss: BestCriterion[Any] = BestCriterion(target="loss", save=True)
    info = SteppedInfo(current_step=1)
    info.logs().update(loss=1.0)
    loss.on_epoch_end(info)
    with pytest.raises(OSError, match="upload failed"), saving(FailingRun(tmp_path), [loss], storage="pt") as path:
        _write_epoch(path)
    assert staged == ["manifest.json", "resume.pt", "weights.pt"]
    assert not path.exists()
    assert loss.reference is None


@pytest.mark.parametrize("written", ["weights.pt", "resume.pt"])
def test_epoch_missing_a_layout_file_is_never_published(tmp_path: Path, written: str) -> None:
    """A resume needs both weights and resume data, so a half-written epoch must not become a checkpoint."""
    with (
        pytest.raises(ValueError, match="Incomplete pt checkpoint"),
        saving(LocalRun(tmp_path), [], storage="pt") as path,
    ):
        (path / written).touch()
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("damaged", ["file", "manifest"])
def test_checkpoint_missing_a_manifest_entry_is_rejected_before_restoring(tmp_path: Path, damaged: str) -> None:
    """Resume data counts only when the file exists and the manifest names it; otherwise fail before restoring."""
    checkpoint = _publish(tmp_path / "run", [])
    if damaged == "file":
        (checkpoint / "resume.pt").unlink()
    else:
        manifest = json.loads((checkpoint / "manifest.json").read_text())
        del manifest["resume"]
        (checkpoint / "manifest.json").write_text(json.dumps(manifest))
    with (
        pytest.raises(ValueError, match="Invalid resume location"),
        loading(LocalRun(tmp_path), str(checkpoint), [], formats=("pt",)),
    ):
        pytest.fail("A checkpoint without resume data must never reach the reader.")


def test_best_records_resume_only_monitors_with_the_same_target_and_direction(tmp_path: Path) -> None:
    """A minimum of a target is not a maximum of it: flipping the mode restarts that monitor instead."""
    info = SteppedInfo(current_step=3)
    info.logs().update(loss=2.0)
    saved: BestCriterion[Any] = BestCriterion(target="loss", save=True)
    saved.on_epoch_end(info)
    checkpoint = _publish(tmp_path / "run", [saved])
    same: BestCriterion[Any] = BestCriterion(target="loss")
    flipped: BestCriterion[Any] = BestCriterion(target="loss", mode="max")
    _resume(checkpoint, [same, flipped])
    assert (same.value, same.step, same.reference) == (2.0, 3, str(checkpoint))
    assert (flipped.value, flipped.step, flipped.reference) == (-inf, 0, None)


def test_criterion_never_produced_before_a_save_resumes_unset(tmp_path: Path) -> None:
    """A skipped validation leaves no value, so the first value after resuming must count as an improvement."""
    bests: list[BestCriterion[Any]] = [
        BestCriterion(target="val_loss"),
        BestCriterion(target="val_accuracy", mode="max"),
    ]
    checkpoint = _publish(tmp_path / "run", bests)
    resumed: list[BestCriterion[Any]] = [
        BestCriterion(target="val_loss"),
        BestCriterion(target="val_accuracy", mode="max"),
    ]
    _resume(checkpoint, resumed)
    info = SteppedInfo(current_step=5)
    info.logs().update(val_loss=0.5, val_accuracy=0.25)
    for best in resumed:
        best.on_epoch_end(info)
    assert [(b.value, b.step, b.improved) for b in resumed] == [(0.5, 5, True), (0.25, 5, True)]


def test_only_save_criteria_claim_the_epoch_weights(tmp_path: Path) -> None:
    """Every monitored target is recorded, but only the targets asked to save point at the saved weights."""
    bests: list[BestCriterion[Any]] = BestCriterion.from_criteria(
        ["accuracy", "val_accuracy"], ["loss", "val_loss"], {"val_accuracy", "val_loss"}, NullLogger()
    )
    info = SteppedInfo(current_step=1)
    info.logs().update(accuracy=0.5, val_accuracy=0.4, loss=1.0, val_loss=1.2)
    for best in bests:
        best.on_epoch_end(info)
    checkpoint = _publish(tmp_path / "run", bests)
    assert [(b.target, b.reference) for b in bests] == [
        ("accuracy", None),
        ("val_accuracy", str(checkpoint)),
        ("loss", None),
        ("val_loss", str(checkpoint)),
    ]


def test_best_reference_stays_on_the_epoch_that_scored_the_best_value(tmp_path: Path) -> None:
    """A later epoch that does not improve must not take over the reference of the best weights."""
    loss: BestCriterion[Any] = BestCriterion(target="loss", save=True)
    info = SteppedInfo(current_step=1)
    info.logs().update(loss=1.0)
    loss.on_epoch_end(info)
    best = _publish(tmp_path / "first", [loss])
    info.epoch = 2
    info.logs().update(loss=2.0)
    loss.on_epoch_end(info)
    later = _publish(tmp_path / "second", [loss])
    assert loss.reference == str(best)
    assert json.loads((later / "manifest.json").read_text())["bests"][0]["reference"] == str(best)


def test_new_best_without_saving_drops_the_older_weights_reference(tmp_path: Path) -> None:
    """A new best value must never be paired with weights that scored an older one."""
    info = SteppedInfo(current_step=1)
    info.logs().update(loss=2.0)
    saved: BestCriterion[Any] = BestCriterion(target="loss", save=True)
    saved.on_epoch_end(info)
    checkpoint = _publish(tmp_path / "first", [saved])
    resumed: BestCriterion[Any] = BestCriterion(target="loss")
    _resume(checkpoint, [resumed])
    info.logs().update(loss=1.0)
    resumed.on_epoch_end(info)
    replacement = _publish(tmp_path / "second", [resumed])
    assert resumed.reference is None
    assert json.loads((replacement / "manifest.json").read_text())["bests"][0]["reference"] is None
