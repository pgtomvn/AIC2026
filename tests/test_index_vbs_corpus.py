"""Offline safeguards for the opt-in incremental VBS queue."""

import json
import sqlite3
from contextlib import closing
from types import SimpleNamespace

import pytest

from scripts import index_vbs_corpus as runner


def test_inventory_reads_filename_first_and_rejects_duplicate(tmp_path, monkeypatch):
    root = tmp_path / "mvk"
    folder = root / "small/MVK2"
    folder.mkdir(parents=True)
    meta = root / "information/metadata/Test"
    meta.mkdir(parents=True)
    (meta / "0001.json").write_text("{}")
    p = folder / "movies-SHA256.txt"
    line = "Sydney_2023_0036.mp4 " + "a" * 64 + "\n"
    p.write_text(line + line.replace("0036", "0038"), encoding="utf-8-sig")
    monkeypatch.setattr(runner, "TARGETS", dict(mvk1=1, mvk2=2, v3c=2, lhe=1))
    assert runner.inventory(tmp_path) == dict(
        mvk1={"Test_0001"},
        mvk2={"Sydney_2023_0036", "Sydney_2023_0038"},
        v3c={"00001", "00002"},
        lhe={"LHE01"},
    )
    p.write_text(line * 2)
    with pytest.raises(ValueError, match="inventory"):
        runner.inventory(tmp_path)


def test_schedule_alternates_then_wraps_without_duplicates():
    todo = dict(v3c={"00001", "17618", "17733", "17732"}, mvk1={"M_0001"}, lhe=set())
    assert list(runner.schedule(todo, 2)) == [
        ("v3c", ["17618", "17732"]),
        ("mvk1", ["M_0001"]),
        ("v3c", ["17733", "00001"]),
    ]


def test_completed_requires_active_video_target_and_both_asr_receipts():
    with closing(sqlite3.connect(":memory:")) as db:
        db.executescript("""
            CREATE TABLE stages (batch_id,video_id,stage_name,state,fingerprint);
            CREATE TABLE videos (batch_id,video_id,active);
            INSERT INTO videos VALUES ('vbs-v3c','00001',1);
        """)
        for name in ("vbs_frames", "vbs_metadata", "qdrant_vectors", "vbs_asr", "vbs_asr_meili"):
            assert not runner._completed(db, "v3c", "here")
            db.execute(
                "INSERT INTO stages VALUES ('vbs-v3c','00001',?,'completed','here:1')", (name,)
            )
        assert runner._completed(db, "v3c", "here") == {"00001"}
        assert not runner._completed(db, "v3c", "elsewhere")
        assert not runner._completed(db, "v3c", "here", ["00002"])
        db.execute("UPDATE videos SET active=0")
        assert not runner._completed(db, "v3c", "here")


def test_lock_is_released_after_crash(tmp_path):
    p = tmp_path / "lock"
    with pytest.raises(RuntimeError):
        with runner._lock(p):
            with pytest.raises(OSError), runner._lock(p):
                pytest.fail("double writer")
            raise RuntimeError
    with runner._lock(p):
        pass


def test_disk_floor_rejects_low_space(monkeypatch, tmp_path):
    monkeypatch.setattr(runner.shutil, "disk_usage", lambda _: SimpleNamespace(free=27 * 2**30))
    with pytest.raises(RuntimeError, match="disk"):
        runner._space(tmp_path)


def test_project_disk_reserve_is_checked_before_rounding(monkeypatch, tmp_path):
    free = {runner.PROJECT_ROOT: 5 << 30, tmp_path: 28 << 30}
    monkeypatch.setattr(runner.shutil, "disk_usage", lambda path: SimpleNamespace(free=free[path]))
    assert runner._space(tmp_path) == {str(runner.PROJECT_ROOT): 5, str(tmp_path): 28}
    free[runner.PROJECT_ROOT] -= 1
    with pytest.raises(RuntimeError, match="disk"):
        runner._space(tmp_path)


def test_scoped_meili_and_duplicate_payload_guard(tmp_path, monkeypatch):
    cfg = dict(
        services={"qdrant": {}}, data=dict(artifact_db=tmp_path / "a", catalog_db=tmp_path / "j")
    )
    with closing(sqlite3.connect(cfg["data"]["artifact_db"])) as db:
        db.executescript("""
            CREATE TABLE canonical_frames(batch_id,video_id,index_ready,source_frame_idx,timestamp_ms);
            INSERT INTO canonical_frames VALUES ('vbs-mvk1','M_0001',1,7,8);
            CREATE TABLE canonical_text_segments(batch_id,video_id,index_ready,kind);
        """)
    cfg["data"]["catalog_db"].touch()
    monkeypatch.setattr(runner, "vector_receipt_prefix", lambda *_: "prefix")
    monkeypatch.setattr(runner, "_completed", lambda *_: {"M_0001"})
    audit = object.__new__(runner.Audit)
    audit.cfg = cfg
    filters = []
    audit.text = {
        "metadata": SimpleNamespace(count_documents=lambda expr: filters.append(expr) or 1)
    }
    rows = [dict(batch_id="vbs-mvk1", video_id="M_0001", source_frame_idx=7, timestamp_ms=8)]
    audit.vectors = {"mvk1": SimpleNamespace(iter_payloads=lambda _: rows)}
    assert audit.verify("mvk1", ["M_0001"]) == {"M_0001": (1, 0)}
    assert filters == ['batch_id = "vbs-mvk1" AND video_id = "M_0001"']
    rows.append(rows[0])
    with pytest.raises(RuntimeError, match="timeline"):
        audit.verify("mvk1", ["M_0001"])


def test_recovery_detects_missing_id_even_with_an_extra_point(tmp_path):
    artifact = tmp_path / "frames.db"
    with closing(sqlite3.connect(artifact)) as db:
        db.executescript("""
            CREATE TABLE canonical_frames(batch_id,video_id,index_ready,source_frame_idx);
            INSERT INTO canonical_frames VALUES ('vbs-v3c','a',1,0),('vbs-v3c','b',1,1),
                ('vbs-v3c','b',1,2),('vbs-v3c','c',1,3),('vbs-mvk1','a',1,4);
        """)
    expected = {"a": (1, 0), "b": (2, 0)}
    actual = {"vbs-v3c:a:0", "vbs-v3c:b:1", "vbs-v3c:c:3"}
    audit = object.__new__(runner.Audit)
    audit.cfg = {"data": {"artifact_db": artifact}}
    store = SimpleNamespace(is_available=lambda: True, missing_points=lambda ids: set(ids) - actual)
    audit.vectors = {"v3c": store}
    assert audit.missing_vectors("v3c", expected) == {"b"}
    actual.add("vbs-v3c:b:2")
    assert audit.missing_vectors("v3c", expected) == set()
    with pytest.raises(RuntimeError, match="canonical frames"):
        audit.missing_vectors("v3c", {"b": (1, 0)})
    # An unreachable store proves nothing about lost points: never requeue everything.
    store.is_available = lambda: False
    with pytest.raises(RuntimeError, match="unavailable"):
        audit.missing_vectors("v3c", expected)


def test_queue_resumes_from_verified_data_and_never_counts_failed_video(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "STATE", tmp_path)
    monkeypatch.setattr(runner, "inventory", lambda _: {"v3c": {"00001", "00002", "00003"}})
    monkeypatch.setattr(runner, "_ensure_loopback_no_proxy", lambda: None)
    done = {"00001": (10, 5), "00003": (20, 1)}
    monkeypatch.setattr(runner, "checkpoint", lambda *_: done.copy())
    monkeypatch.setattr(runner, "_space", lambda _: {})
    monkeypatch.setattr(runner, "_commit_available", lambda: 6)
    monkeypatch.setattr(runner, "_encoder", lambda _: SimpleNamespace(unload=lambda: None))
    monkeypatch.setattr(runner, "Audit", lambda _: SimpleNamespace(
        totals=lambda *a, **kw: (), missing_vectors=lambda ds, rows: {"00003"}
    ))
    seen = []
    suspended = []
    monkeypatch.setattr(runner, "JobLedger", lambda _: SimpleNamespace(
        suspend_missing_vectors=lambda b, ids: suspended.append((b, ids))
    ))

    def append(imp, enc, audit, ds, ids):
        seen.append(ids)
        if "00002" in ids:
            raise ValueError("bad source")
        return {v: (20, 1) for v in ids}, {}

    monkeypatch.setattr(runner, "_append", append)
    assert runner._work({"data": {"catalog_db": "unused"}}, tmp_path, 2, None, True) == 1
    assert suspended == [("vbs-v3c", {"00003"})]
    assert seen == [["00002", "00003"], ["00002"], ["00003"]]
    status = json.loads((tmp_path / "status.json").read_bytes())
    assert status["verified"]["v3c"]["videos"] == 2
    assert status["state"] == "incomplete"
    assert list(status["errors"]) == ["v3c/00002"]


def test_default_invocation_does_not_enable_bulk(monkeypatch):
    monkeypatch.setattr(runner, "load_config", lambda: {})
    monkeypatch.setattr(runner, "_work", lambda *args: int(args[-1]))
    assert runner.main([]) == 0
    with pytest.raises(SystemExit):
        runner.main(["--videos-per-batch", "0"])


@pytest.fixture
def worker(tmp_path, monkeypatch):
    """Exercise the lock and atomic status path without a real corpus or service."""
    path = tmp_path / "status.json"
    old = dict(
        state="running",
        pid=0,
        start=1.0,
        updated=12.5,
        batches=99,
        verified={"mvk1": {"videos": 123, "frames": 456}},
        current={"dataset": "mvk1"},
        errors={"old": "obsolete"},
    )
    path.write_text(json.dumps(old), encoding="utf8")
    monkeypatch.setattr(runner, "STATE", tmp_path)
    monkeypatch.setattr(runner, "load_config", lambda: {"data": {"artifact_db": tmp_path / "a"}})
    monkeypatch.setattr(runner, "vbs_state_config", lambda cfg, *args, **kwargs: cfg)
    monkeypatch.setattr(runner, "resolve_vbs_data_root", lambda *_: tmp_path)
    monkeypatch.setattr(runner, "inventory", lambda _: {"v3c": {"00001"}})
    monkeypatch.setattr(runner, "checkpoint", lambda *_: {"00001": (11, 4)})
    monkeypatch.setattr(runner, "_ensure_loopback_no_proxy", lambda: None)
    monkeypatch.setattr(runner, "VbsImporter", lambda **kwargs: None)
    monkeypatch.setattr(runner, "_encoder", lambda _: SimpleNamespace(unload=lambda: None))
    monkeypatch.setattr(runner, "_space", lambda _: {})
    monkeypatch.setattr(runner, "_commit_available", lambda: 5)
    audit = SimpleNamespace(missing_vectors=lambda *_: set(), totals=lambda *a, **kw: ())
    monkeypatch.setattr(runner, "Audit", lambda _: audit)
    monkeypatch.setattr(runner, "_append", lambda *_: pytest.fail("unexpected import"))
    return SimpleNamespace(path=path, old=old, read=lambda: json.loads(path.read_bytes()))


@pytest.mark.parametrize(
    ("method", "phase"),
    [
        ("load_config", "configuration"),
        ("vbs_state_config", "configuration"),
        ("resolve_vbs_data_root", "configuration"),
        ("inventory", "inventory"),
        ("checkpoint", "checkpoint"),
        ("VbsImporter", "importer"),
        ("Audit", "services"),
    ],
)
def test_failure_before_service_audit_preserves_old_counts_and_age(
    worker, monkeypatch, method, phase
):
    def interrupted(*args, **kwargs):
        starting = worker.read()
        assert starting["state"] == "starting" and starting["phase"] == phase
        assert starting["pid"] == runner.os.getpid()
        raise OSError("private configuration detail")

    monkeypatch.setattr(runner, method, interrupted)
    for _ in range(2):
        with pytest.raises(OSError, match="private"):
            runner.main(["--full"])
        status = worker.read()
        assert status["state"] == "stopped" and status["reason"] == "OSError"
        assert status["phase"] == phase and status["pid"] == runner.os.getpid()
        assert status["start"] > worker.old["updated"] and status["updated"] >= status["start"]
        assert status["verified"] == worker.old["verified"]
        assert status["verified_at"] == 12.5 and status["verified_source"] == "previous_run"
        assert status["batches"] == 0 and status["current"] == status["errors"] == {}
        assert "private" not in json.dumps(status)


def test_dry_run_and_lock_contention_cannot_replace_status(worker, tmp_path):
    before = worker.path.read_bytes()
    assert runner.main([]) == 0
    with runner._lock(tmp_path / "worker.lock"), pytest.raises(OSError):
        runner.main(["--full"])
    assert worker.path.read_bytes() == before


def test_malformed_status_does_not_hide_interrupted_start(worker, monkeypatch):
    worker.path.write_bytes(b"{")

    def interrupt():
        raise KeyboardInterrupt

    monkeypatch.setattr(runner, "load_config", interrupt)
    with pytest.raises(KeyboardInterrupt):
        runner.main(["--full"])
    status = worker.read()
    assert status["state"] == "stopped" and status["reason"] == "KeyboardInterrupt"
    assert status["verified_source"] == "none" and status["verified_at"] is None
    assert status["verified"] == {}


def test_audited_counts_replace_carried_counts_even_on_encoder_failure(worker, monkeypatch):
    def unavailable(_):
        raise RuntimeError("encoder")

    monkeypatch.setattr(runner, "_encoder", unavailable)
    with pytest.raises(RuntimeError, match="encoder"):
        runner.main(["--full"])
    status = worker.read()
    assert status["phase"] == "encoder" and status["state"] == "stopped"
    assert status["verified_source"] == "current_run"
    assert status["verified"]["v3c"]["frames"] == 11
    assert status["start"] <= status["verified_at"] <= status["updated"]


def test_queue_failure_keeps_details_and_current_video(worker, monkeypatch):
    monkeypatch.setattr(
        runner, "inventory", lambda _: {"v3c": {"00001", "00002", "00003", "00004"}}
    )

    def reject(*args):
        raise ValueError("bad source")

    monkeypatch.setattr(runner, "_append", reject)
    with pytest.raises(ValueError, match="bad source"):
        runner.main(["--full", "--videos-per-batch", "1"])
    status = worker.read()
    assert status["phase"] == "processing" and status["state"] == "stopped"
    assert status["reason"] == "ValueError" and status["verified_source"] == "current_run"
    assert status["verified"]["v3c"]["videos"] == 1
    assert status["current"] == {"dataset": "v3c", "videos": ["00004"]}
    assert status["errors"] == {f"v3c/{i:05d}": "bad source" for i in (2, 3, 4)}


def test_successful_run_clears_stale_status_without_reimport(worker):
    assert runner.main(["--full"]) == 0
    status = worker.read()
    assert status["state"] == "complete" and status["phase"] == "final_audit"
    assert status["verified_source"] == "current_run" and status["batches"] == 0
    assert status["verified"]["v3c"]["videos"] == 1 and "mvk1" not in status["verified"]
    assert not status["errors"] and "reason" not in status


@pytest.mark.parametrize("accept", [False, True])
def test_mass_vector_loss_stops_before_revoking_finished_videos(tmp_path, monkeypatch, accept):
    # An empty or replaced Qdrant disk would otherwise send days of finished work back to the queue.
    monkeypatch.setattr(runner, "STATE", tmp_path)
    finished = {f"{i:05d}": (10, 0) for i in range(40)}
    monkeypatch.setattr(runner, "inventory", lambda _: {"v3c": set(finished)})
    monkeypatch.setattr(runner, "_ensure_loopback_no_proxy", lambda: None)
    monkeypatch.setattr(runner, "checkpoint", lambda *_: finished.copy())
    monkeypatch.setattr(runner, "_space", lambda _: {})
    monkeypatch.setattr(runner, "_commit_available", lambda: 6)
    monkeypatch.setattr(runner, "_encoder", lambda _: SimpleNamespace(unload=lambda: None))
    monkeypatch.setattr(runner, "Audit", lambda _: SimpleNamespace(
        totals=lambda *a, **kw: (), missing_vectors=lambda ds, rows: set(list(rows)[:30])
    ))
    suspended = []
    monkeypatch.setattr(runner, "JobLedger", lambda _: SimpleNamespace(
        suspend_missing_vectors=lambda b, ids: suspended.append((b, ids))
    ))
    monkeypatch.setattr(runner, "_append", lambda imp, enc, audit, ds, ids: ({v: (10, 0) for v in ids}, {}))
    cfg = {"data": {"catalog_db": "unused"}}
    if accept:
        runner._work(cfg, tmp_path, 8, None, True, accept_vector_rebuild=True)
        assert len(suspended[0][1]) == 30
    else:
        with pytest.raises(RuntimeError, match="accept-vector-rebuild"):
            runner._work(cfg, tmp_path, 8, None, True)
        assert suspended == []
