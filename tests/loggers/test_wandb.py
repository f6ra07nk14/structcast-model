"""Unit tests for structcast_model.loggers.wandb."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import wandb

from structcast_model.checkpoints import saving
from structcast_model.loggers.base import Logger
from structcast_model.loggers.state_backends import FlaxStateBackend
from structcast_model.loggers.wandb import WandbLogger
from structcast_model.torch.trainer import TorchTrainer
import torch


@pytest.fixture
def wandb_offline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    """Point wandb at offline mode in a temp directory, so tests exercise the real SDK without network."""
    monkeypatch.setenv("WANDB_MODE", "offline")
    monkeypatch.setenv("WANDB_DIR", str(tmp_path))
    monkeypatch.setenv("WANDB_SILENT", "true")
    monkeypatch.setenv("WANDB_CONSOLE", "off")
    yield wandb
    if wandb.run is not None:
        wandb.finish()
    # wandb caches its settings (WANDB_DIR among them) in a process-global singleton and exports
    # WANDB_SERVICE, so a later test would write into this test's directory; teardown() resets both.
    wandb.teardown()


def test_wandb_logger_run_lifecycle_and_content(wandb_offline: Any, tmp_path: Path, epoch_info: TorchTrainer) -> None:
    """The wandb backend must offer the same lifecycle and calls as MLflow, so the CLI can swap them."""
    artifact = tmp_path / "config.yaml"
    artifact.write_text("key: value\n")

    with WandbLogger(experiment="phase-two") as logger:
        assert wandb_offline.run is not None
        run_dir = Path(wandb_offline.run.dir)

        logger.log_params({"epochs": 1})
        assert wandb_offline.config["epochs"] == 1

        logger.log_dict({"epochs": 1}, "arguments.yaml")
        logger.log_artifact(str(artifact))
        logger.log_state_dict({"weight": torch.zeros(2)}, "training_state")
        logger.on_epoch_end(epoch_info)
        # wandb.run.summary is empty in offline mode (wandb>=0.24) because the internal process
        # that writes summary data does not flush synchronously; no epoch-metric assertion here.

    assert wandb_offline.run is None
    assert "epochs: 1" in (run_dir / "arguments.yaml").read_text()
    assert torch.load(run_dir / "training_state.pt", weights_only=True)["weight"].tolist() == [0.0, 0.0]
    assert any(run_dir.rglob("config.yaml"))


def test_wandb_logger_round_trips_a_flax_state_through_the_run_directory(wandb_offline: Any) -> None:
    """Swapping the backend must not disturb the run-directory flow: a Flax state is one file too.

    That single file is what makes the `wandb://<entity>/<project>/<run_id>/<file>` reference and the
    run-directory sync work unchanged for a framework whose checkpoints are directories.
    """
    backend = FlaxStateBackend()
    states = {"models": {"model": {"kernel": np.ones(2, np.float32)}}, "meta": {"epoch": 1}}

    with WandbLogger(experiment="phase-two", state_backend=backend) as logger:
        run_dir = Path(wandb_offline.run.dir)
        logger.log_state_dict(states, "training_state")

    saved = run_dir / "training_state.tar.gz"
    assert saved.is_file()
    restored = WandbLogger(experiment="phase-two", state_backend=backend).fetch_training_state(str(saved))
    assert restored["meta"] == {"epoch": 1}
    assert restored["models"]["model"]["kernel"].tolist() == [1.0, 1.0]


def test_wandb_logger_rejects_file_writes_outside_a_run() -> None:
    """Run-directory writes need an active run, so misuse must fail with a clear error, not a crash."""
    with pytest.raises(RuntimeError, match="No active wandb run"):
        WandbLogger(experiment="phase-two").log_dict({"epochs": 1}, "arguments.yaml")


def test_wandb_logger_fetches_a_training_state_from_a_local_path(tmp_path: Path) -> None:
    """A state copied out of the run directory must still resume, so a plain path stays a valid reference."""
    path = tmp_path / "training_state.pt"
    torch.save({"weight": torch.zeros(2)}, path)
    state = WandbLogger(experiment="phase-two").fetch_training_state(str(path))
    assert state["weight"].tolist() == [0.0, 0.0]


@pytest.mark.parametrize(("reference", "local"), [("missing.pt", True), ("runs:/run-id/training_state", False)])
def test_wandb_logger_rejects_a_reference_it_cannot_resolve(tmp_path: Path, reference: str, local: bool) -> None:
    """A logger only knows its own scheme, so a foreign reference must fail naming the wandb form."""
    with pytest.raises(ValueError, match="wandb://"):
        WandbLogger(experiment="phase-two").fetch_training_state(str(tmp_path / reference) if local else reference)


def test_wandb_logger_satisfies_the_logger_protocol() -> None:
    """The CLI picks a backend by name, so a member missing from one of them breaks that choice."""
    assert isinstance(WandbLogger(experiment="phase-two"), Logger)


def test_offline_checkpoint_includes_manifest_and_shards(wandb_offline: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify that a checkpoint can carry a complete directory of shards."""
    with WandbLogger(experiment="checkpoints") as logger:
        entries = set()
        run = wandb_offline.run
        publish = run.log_artifact

        def capture(artifact: Any) -> Any:
            entries.update(artifact.manifest.entries)
            return publish(artifact)

        monkeypatch.setattr(run, "log_artifact", capture)
        with saving(logger, [], storage="dcp") as directory:
            (directory / "resume").mkdir()
            (directory / "weights").mkdir()
            (directory / "resume/state").touch()
            (directory / "weights/.metadata").write_bytes(b"index")
            (directory / "weights/part").write_bytes(b"shard")
        assert not directory.exists()
        assert entries == {"manifest.json", "resume/state", "weights/.metadata", "weights/part"}
