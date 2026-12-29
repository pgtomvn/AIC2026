"""Exercise the real MVK1 SQLite detector cache across commits and timestamp changes."""

import os
import sqlite3
import threading
import time
from contextlib import closing
from types import SimpleNamespace

import pytest

from src.browser_api import GraphService
from src.graph.vbs_timeline import TimelineGraph


@pytest.fixture
def graph_path(tmp_path):
    path = tmp_path / "vbs-mvk1" / "timeline.sqlite3"
    path.parent.mkdir()
    with closing(sqlite3.connect(path)) as db:
        db.executescript("""
            CREATE TABLE header(version, batch_id);
            INSERT INTO header VALUES (1, 'vbs-mvk1');
            CREATE TABLE detections(video_id,keyframe_ordinal,source_frame_idx,label,
                                    confidence,y0,x0,y1,x1);
            INSERT INTO detections VALUES ('video',1,10,'cat',0.95,0,0,1,1);
        """)
    return path


@pytest.fixture
def graph_cache(graph_path):
    service = GraphService(SimpleNamespace(config={"graph": {"root": graph_path.parent.parent}}))
    yield graph_path, lambda: service._load("vbs-mvk1", "object")
    service.close()


def _wait_for_classes(load, expected):
    deadline = time.monotonic() + 2
    while True:
        try:
            observed = load().classes
        except FileNotFoundError:
            observed = []
        if observed == expected or time.monotonic() >= deadline:
            assert observed == expected
            return
        time.sleep(0.01)


def test_touch_does_not_rebuild_object_index(graph_cache, monkeypatch):
    path, load = graph_cache
    builds = []
    real = TimelineGraph.objects

    def build(timeline):
        builds.append(timeline.batch_id)
        return real(timeline)

    monkeypatch.setattr(TimelineGraph, "objects", build)
    first = load()
    modified = path.stat().st_mtime_ns + 2_000_000_000
    os.utime(path, ns=(modified, modified))
    assert load() is first
    assert builds == ["vbs-mvk1"]


@pytest.mark.parametrize("journal", ["delete", "wal"])
def test_changed_detections_refresh_once_in_background(graph_cache, monkeypatch, journal):
    path, load = graph_cache
    pending = threading.Event()
    release = threading.Event()
    real = TimelineGraph.objects
    builds = []

    def blocked(timeline):
        builds.append(timeline.batch_id)
        pending.set()
        if not release.wait(2):
            raise TimeoutError("Reader blocked on rebuild")
        return real(timeline)

    with closing(sqlite3.connect(path)) as db:
        assert db.execute(f"PRAGMA journal_mode={journal}").fetchone()[0] == journal
        old = load()
        assert old.classes == ["cat"]
        monkeypatch.setattr(TimelineGraph, "objects", blocked)
        db.execute("UPDATE detections SET label='dog'")
        db.commit()
        try:
            assert load() is old
            assert pending.wait(1)
            assert load() is old
        finally:
            release.set()
        _wait_for_classes(load, ["dog"])
        assert builds == ["vbs-mvk1"]


def test_wal_restart_same_size_and_timestamp_still_refreshes(graph_cache):
    path, load = graph_cache
    with closing(sqlite3.connect(path)) as db:
        assert db.execute("PRAGMA journal_mode=wal").fetchone()[0] == "wal"
        db.execute("UPDATE detections SET label='dog'")
        db.commit()
        assert db.execute("PRAGMA wal_checkpoint(RESTART)").fetchone()[0] == 0
        assert load().classes == ["dog"]
        wal = path.with_name(path.name + "-wal")
        previous = wal.stat()
        db.execute("UPDATE detections SET label='fox'")
        db.commit()
        os.utime(wal, ns=(previous.st_atime_ns, previous.st_mtime_ns))
        assert wal.stat().st_size == previous.st_size
        _wait_for_classes(load, ["fox"])


@pytest.mark.parametrize("warm", [False, True])
def test_empty_detections_are_cached_until_repopulated(graph_cache, monkeypatch, warm):
    path, load = graph_cache
    if warm:
        assert load().classes == ["cat"]
    builds = []
    real = TimelineGraph.objects

    def build(timeline):
        builds.append(timeline.batch_id)
        return real(timeline)

    monkeypatch.setattr(TimelineGraph, "objects", build)
    with closing(sqlite3.connect(path)) as db:
        db.execute("DELETE FROM detections")
        db.commit()
        _wait_for_classes(load, [])
        with pytest.raises(FileNotFoundError):
            load()
        assert builds == ["vbs-mvk1"]
        db.execute("INSERT INTO detections VALUES ('video',1,10,'dog',0.95,0,0,1,1)")
        db.commit()
        _wait_for_classes(load, ["dog"])
        assert builds == ["vbs-mvk1", "vbs-mvk1"]


def test_api_shutdown_releases_read_only_watcher(graph_path, monkeypatch):
    from fastapi.testclient import TestClient

    from src.api import create_app

    readers = []
    connect = sqlite3.connect

    def capture(*args, **kwargs):
        reader = connect(*args, **kwargs)
        readers.append(reader)
        return reader

    app = create_app(
        SimpleNamespace(
            config={"graph": {"root": graph_path.parent.parent}}, pipeline=SimpleNamespace()
        )
    )
    with TestClient(app):
        monkeypatch.setattr(sqlite3, "connect", capture)
        load = app.state.graph_service._load
        assert load("vbs-mvk1", "object") is load("vbs-mvk1", "object")
        active = []
        for reader in readers:
            try:
                assert not reader.in_transaction
            except sqlite3.ProgrammingError:
                continue
            active.append(reader)
        assert len(active) == 1
        watcher = active[0]
        assert watcher.execute("PRAGMA trusted_schema").fetchone()[0] == 0
        with pytest.raises(sqlite3.OperationalError, match="readonly"):
            watcher.execute("DELETE FROM detections")
    with pytest.raises(sqlite3.ProgrammingError, match="closed"):
        watcher.execute("SELECT 1")
