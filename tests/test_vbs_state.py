"""Activation of the external SQLite pair is local and VBS-specific."""

import json
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from src.ingest import vbs_state as state


@pytest.fixture
def staged(tmp_path, monkeypatch):
    monkeypatch.setattr(state, "PROJECT_ROOT", tmp_path)
    base = tmp_path / "data-root"
    folder = base / "state/vbs-20261217"
    folder.mkdir(parents=True)
    record = json.dumps(
        dict(version=1, data_root=base.as_posix(), folder=folder.name, identifier="a" * 32)
    )
    (folder / "origin.json").write_text(record)
    for name in ("jobs", "artifacts"):
        with closing(sqlite3.connect(folder / (name + ".sqlite3"))) as db:
            db.execute("create table example(id text)")
    marker = tmp_path / "data/state/vbs-corpus/active.json"
    marker.parent.mkdir(parents=True)
    marker.write_text(record)
    return (
        dict(
            data=dict(
                catalog_db="data/state/jobs.sqlite3", artifact_db="data/state/artifacts.sqlite3"
            )
        ),
        folder,
        marker,
    )


def test_only_registered_vbs_batches_select_both_databases(staged):
    cfg, folder, marker = staged
    for name in ("vbs-v3c", "vbs-mvk1", "vbs-mvk2", "vbs-lhe"):
        actual = state.vbs_state_config(cfg, name)
        assert Path(actual["data"]["artifact_db"]) == folder / "artifacts.sqlite3"
        assert Path(actual["data"]["catalog_db"]) == folder / "jobs.sqlite3"
        assert Path(actual["data"]["vbs_data_root"]) == folder.parent.parent
    assert cfg["data"]["catalog_db"] == "data/state/jobs.sqlite3"
    for name in ("aic25-b1-reference", "vbs-v3c-test", "aic26-b2", None):
        assert state.vbs_state_config(cfg, name) is cfg
    marker.unlink()
    assert state.vbs_state_config(cfg, "vbs-v3c") is cfg


def test_ignore_explicit_paths_and_reject_root_conflict(staged):
    cfg, folder, marker = staged
    with pytest.raises(ValueError, match="root differs"):
        state.vbs_state_config(cfg, "vbs-v3c", root=folder / "other")
    cfg["data"]["catalog_db"] = "custom.sqlite3"
    assert state.vbs_state_config(cfg, "vbs-v3c") is cfg


@pytest.mark.parametrize("damage", ["missing", "marker", "origin", "empty", "traversal"])
def test_missing_external_state_never_initializes_a_new_db(staged, damage):
    cfg, folder, marker = staged
    db = folder / "jobs.sqlite3"
    if damage == "missing":
        db.unlink()
    elif damage == "marker":
        marker.write_text("{")
    elif damage == "origin":
        (folder / "origin.json").write_text("{}")
    elif damage == "traversal":
        record = json.loads(marker.read_bytes())
        record["folder"] = "../elsewhere"
        marker.write_text(json.dumps(record))
    else:
        db.write_bytes(b"")
    with pytest.raises((OSError, ValueError)):
        state.vbs_state_config(cfg, "vbs-mvk2")
    if damage == "missing":
        assert not db.exists()


def _relocate(folder, marker, state_base):
    """Copy the pair to a faster drive, as T-43 does, and record where it lives."""
    record = json.loads(marker.read_bytes())
    record["state_root"] = state_base.as_posix()
    moved = state_base / "state" / folder.name
    moved.mkdir(parents=True)
    for name in ("jobs.sqlite3", "artifacts.sqlite3"):
        moved.joinpath(name).write_bytes(folder.joinpath(name).read_bytes())
    text = json.dumps(record)
    (moved / "origin.json").write_text(text)
    marker.write_text(text)
    return moved


def test_state_root_keeps_the_media_root_but_reads_databases_from_the_new_drive(staged, tmp_path):
    cfg, folder, marker = staged
    moved = _relocate(folder, marker, tmp_path / "fast")
    actual = state.vbs_state_config(cfg, "vbs-v3c")
    assert Path(actual["data"]["artifact_db"]) == moved / "artifacts.sqlite3"
    assert Path(actual["data"]["catalog_db"]) == moved / "jobs.sqlite3"
    # Keyframes, videos and matrices stay on the media drive.
    assert Path(actual["data"]["vbs_data_root"]) == folder.parent.parent
    assert state.vbs_state_config(cfg, "vbs-v3c", root=folder.parent.parent) == actual


@pytest.mark.parametrize("bad", ["relative/state", "//server/share"])
def test_state_root_must_be_a_local_absolute_path(staged, tmp_path, bad):
    cfg, folder, marker = staged
    _relocate(folder, marker, tmp_path / "fast")
    record = json.loads(marker.read_bytes())
    record["state_root"] = bad
    marker.write_text(json.dumps(record))
    with pytest.raises(ValueError):
        state.vbs_state_config(cfg, "vbs-v3c")


def test_relocated_pair_with_the_old_origin_is_rejected(staged, tmp_path):
    # A stale copy (origin.json without state_root) must never be selected silently.
    cfg, folder, marker = staged
    moved = _relocate(folder, marker, tmp_path / "fast")
    (moved / "origin.json").write_bytes((folder / "origin.json").read_bytes())
    with pytest.raises(ValueError, match="origin"):
        state.vbs_state_config(cfg, "vbs-v3c")
