"""Only transient SQLite fixtures, synthetic bytes and an injected CPU recognizer."""

from __future__ import annotations

import json
import sqlite3
import time
from contextlib import closing
from types import SimpleNamespace

import pytest

from scripts import frame_text_queue
from scripts import run_v3c_ocr_batches as runner
from scripts.build_v3c_ocr import BATCH

WRITE = ["--write", "--full"]


@pytest.fixture
def home(tmp_path, monkeypatch):
    root = tmp_path / "external"
    root.mkdir()
    state = tmp_path / "sidecar" / "v3c-ocr"
    t32 = tmp_path / "other"
    t32.mkdir()
    index = state.parent / "v3c.sqlite3"
    jobs = root / "jobs.sqlite3"
    catalog = root / "artifacts.sqlite3"
    graph = tmp_path / "graph.sqlite3"
    cfg = {
        "services": {
            "qdrant": {
                "url": "http://127.0.0.1:6343",
                "grpc_port": 6344,
                "collections": {"native_frames": "frames_{batch}"},
            }
        },
        "models": {"reference_provisioning": {"rapidocr": {}}},
        "data": {"catalog_db": str(jobs), "artifact_db": str(catalog), "vbs_data_root": str(root)},
    }
    prefix = runner.vector_receipt_prefix(cfg["services"]["qdrant"], BATCH)
    with closing(sqlite3.connect(jobs)) as db:
        db.executescript("""CREATE TABLE videos(batch_id,video_id,active);
            CREATE TABLE stages(batch_id,video_id,stage_name,fingerprint,state);""")
    with closing(sqlite3.connect(catalog)) as db:
        db.executescript("""CREATE TABLE canonical_frames(
            batch_id,video_id,source_frame_idx,keyframe_ordinal,timestamp_ms,
            image_uri,record_fingerprint,index_ready);""")
    with closing(sqlite3.connect(graph)) as db:
        db.executescript("""CREATE TABLE header(batch_id);
            INSERT INTO header VALUES ('vbs-v3c');
            CREATE TABLE videos(video_id,frames,topics);""")

    def add(video, n=1, *, verified=True, bad=False):
        directory = root / "v3c" / "keyframes" / video
        directory.mkdir(parents=True)
        with closing(sqlite3.connect(jobs)) as db, db:
            db.execute("INSERT INTO videos VALUES (?,?,1)", (BATCH, video))
            for stage in (
                "vbs_frames",
                "vbs_asr_meili",
                "vbs_asr",
                "vbs_metadata",
                "qdrant_vectors",
            ):
                db.execute(
                    "INSERT INTO stages VALUES (?,?,?,?,'completed')",
                    (BATCH, video, stage, prefix if verified else "old_target"),
                )
        with closing(sqlite3.connect(graph)) as db, db:
            db.execute("INSERT INTO videos VALUES (?,?,1)", (video, n))
        with closing(sqlite3.connect(catalog)) as db, db:
            for ordinal in range(1, min(n, 8) + 1):
                image = directory / f"{ordinal}.webp"
                if not bad or ordinal != n:
                    image.write_bytes(video.encode())
                db.execute(
                    "INSERT INTO canonical_frames VALUES (?,?,?,?,?,?,?,1)",
                    (BATCH, video, ordinal * 2, ordinal, ordinal * 3, str(image), "valid"),
                )

    calls = []
    loads = []

    def recognize(raw):
        calls.append(raw.decode())
        return [{"text_nfc": "PRIVATE TEST TEXT", "confidence": 0.9}]

    def fake_engine(_, *, threads):
        loads.append(threads)
        return "synthetic", recognize

    monkeypatch.setattr(runner, "_active", lambda: cfg)
    monkeypatch.setattr(runner, "STATE", state)
    monkeypatch.setattr(runner, "T32_STATE", t32)
    monkeypatch.setattr(runner.builder, "GRAPH", graph)
    monkeypatch.setattr(runner.builder, "DEFAULT_INDEX", index)
    monkeypatch.setattr(runner.builder, "_ocr", fake_engine)
    monkeypatch.setattr(runner.builder, "_memory_guard", lambda: None)
    monkeypatch.setattr(
        runner, "_space", lambda _: {str(root): 100.0, str(runner.PROJECT_ROOT): 5.01}
    )
    monkeypatch.setattr(runner, "_commit_available", lambda: 5.0)
    return SimpleNamespace(
        root=root,
        state=state,
        index=index,
        t32=t32,
        cfg=cfg,
        calls=calls,
        loads=loads,
        add=add,
        graph=graph,
        status=lambda: json.loads((state / "status.json").read_bytes()),
    )


def test_scheduling_bounded_all_sizes_without_duplicates():
    counts = {
        f"{i:05d}": n
        for i, n in enumerate([1, 19, 1, 31, 3, 8, 8, 8, 9, 32, 33, 90, 110, 190, 192, 193, 4096])
    }
    batches = list(runner._batches(counts))
    assert batches == list(runner._batches(dict(reversed(list(counts.items())))))
    assert sorted(v for group in batches for v in group) == sorted(counts)
    for group in batches:
        assert 1 <= len(group) <= 4
        assert sum(counts[v] for v in group) <= 192 or len(group) == 1
    assert [counts[v] for v in batches[0]][:2] == [1, 33]


def test_follow_new_batch_then_stop_on_pause(home, monkeypatch):
    home.add("00001")
    path = home.t32 / "status.json"

    def update(n):
        path.write_text(json.dumps(dict(state="running", batches=n, updated=time.time())))

    update(1)

    def sleep(_):
        if home.calls == ["00001"]:
            home.add("00002")
            update(2)
        else:
            (home.state / "pause").touch()

    monkeypatch.setattr(frame_text_queue, "time", SimpleNamespace(time=time.time, sleep=sleep))
    assert runner.main([*WRITE, "--follow-ingest"]) == 0
    assert home.calls == ["00001", "00002"]
    assert home.status()["state"] == "paused"
    assert home.status()["coverage"]["frames"] == 2


def test_no_poll_of_stale_checkpoint_or_unbounded_dry_run(home):
    path = home.t32 / "status.json"
    stale = dict(state="running", batches=1, updated=time.time() - 1900)
    path.write_text(json.dumps(stale))
    assert runner.wait_for_ingest(path, stale, home.state / "pause") is None
    with pytest.raises(SystemExit):
        runner.main(["--follow-ingest", "--max-batches", "2"])


def test_dry_run_and_mandatory_write_limit(home, capsys):
    home.add("00001")
    home.add("00002", verified=False)
    home.add("00003")
    (home.t32 / "status.json").write_text(
        json.dumps(dict(state="running", current=dict(dataset="v3c", videos=["00003"])))
    )
    assert runner.main([]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["first_batches"] == [["00001"]]
    assert data["deferred"]["missing_receipts"] == ["00002"]
    assert data["deferred"]["ingest"] == ["00003"]
    assert not home.state.exists() and not home.index.exists() and not home.loads
    for argv in (["--write"], ["--write", "--max-batches", "0"], [*WRITE, "--max-batches", "3"]):
        with pytest.raises(SystemExit):
            runner.main(argv)
    assert not home.state.exists()


def test_thread_budget_does_not_duplicate_frames_or_change_resume(home, capsys):
    home.add("00001", 2)
    for invalid in ("0", "3"):
        with pytest.raises(SystemExit):
            runner.main([*WRITE, "--ocr-threads", invalid])
    assert runner.main(["--ocr-threads", "2"]) == 0
    assert json.loads(capsys.readouterr().out)["ocr_threads"] == 2
    assert not home.loads and not home.index.exists()
    assert runner.main([*WRITE, "--ocr-threads", "2"]) == 0
    assert home.status()["ocr_threads"] == 2
    home.add("00002", 1)
    assert runner.main(WRITE) == 0
    assert home.loads == [2, 1]
    assert home.calls == ["00001", "00001", "00002"]


def test_priority_packs_requested_ids_only_and_reports_omissions(home, capsys):
    home.add("00001")
    home.add("15066", 3)
    home.add("16104", 2)
    home.add("16105", verified=False)
    first = ["--first", "16104", "15066", "16105"]
    assert runner.main([*first, "--max-batches", "1", "--write"]) == 0
    assert home.calls == ["16104"] * 2 + ["15066"] * 3
    assert home.status()["priority"]["unavailable"] == ["16105"]
    capsys.readouterr()
    assert runner.main(first) == 0
    preview = json.loads(capsys.readouterr().out)
    assert preview["priority"]["already_done"] == ["16104", "15066"]
    assert preview["first_batches"] == [["00001"]]
    with pytest.raises(SystemExit):
        runner.main(["--first", "15066", "15066"])


def test_commit_dip_after_inference_does_not_restart_video(home, monkeypatch):
    home.add("00001", 2)
    waits = []

    def sleep(_):
        waits.append(home.status()["current"]["processed"])

    monkeypatch.setattr(
        runner, "time", SimpleNamespace(sleep=sleep, time=time.time, monotonic=time.monotonic)
    )
    monkeypatch.setattr(
        runner, "_commit_available", lambda: 2.2 if len(home.calls) == 1 and not waits else 3.0
    )
    assert runner.main(WRITE) == 0
    assert waits == [1] and home.calls == ["00001", "00001"]
    assert home.status()["errors"] == {}


def test_early_builder_guard_retries_only_the_uncommitted_video(home, monkeypatch):
    home.add("00001")
    home.add("00002", 2)
    waits = []
    blocked = []

    def builder_guard():
        if home.calls == ["00001", "00002"] and not blocked:
            blocked.append(1)
            raise RuntimeError("Less than 2.3 GiB of free commit. Retry this batch later.")

    def sleep(_):
        waits.append(home.status()["current"]["memory_retries"])

    monkeypatch.setattr(runner.builder, "_memory_guard", builder_guard)
    monkeypatch.setattr(
        runner, "time", SimpleNamespace(sleep=sleep, time=time.time, monotonic=time.monotonic)
    )
    monkeypatch.setattr(runner, "_commit_available", lambda: 2.2 if blocked and not waits else 3.0)
    assert runner.main(WRITE) == 0
    assert waits == [1] and home.calls == ["00001", "00002", "00002", "00002"]
    assert home.status()["added_frames"] == 3 and home.status()["errors"] == {}


def test_limit_resume_idempotence_and_metadata_only(home):
    for i in range(9):
        home.add(f"{i:05d}")
    assert runner.main(["--write", "--max-batches", "1"]) == 0
    assert home.status()["state"] == "limited"
    assert len(home.calls) == 4
    assert runner.main(WRITE) == 0
    assert len(home.calls) == 9 and len(set(home.calls)) == 9
    assert home.status()["coverage"] == dict(videos=9, frames=9, frames_with_text=9)
    assert home.status()["batches"] == 2
    assert len(home.loads) == 2
    for name in ("events.jsonl", "status.json"):
        assert "PRIVATE TEST TEXT" not in (home.state / name).read_text()
    before = home.index.read_bytes()
    assert runner.main(WRITE) == 0
    assert home.status()["state"] == "snapshot_complete"
    assert home.status()["added_frames"] == 0
    assert len(home.loads) == 2 and home.index.read_bytes() == before


def test_corrupt_source_rolls_back_and_retries_after_healthy_videos(home):
    home.add("00001", 2, bad=True)
    for i in range(2, 7):
        home.add(f"{i:05d}", 2)
    assert runner.main(["--write", "--max-batches", "1"]) == 1
    assert home.status()["errors"] == {"00001": "FileNotFoundError"}
    assert home.status()["coverage"]["videos"] == 3
    with closing(sqlite3.connect(home.index)) as db:
        assert not db.execute("select 1 from frames where video_id='00001'").fetchone()
    (home.root / "v3c/keyframes/00001/2.webp").write_bytes(b"00001")
    home.calls.clear()
    assert runner.main(WRITE) == 0
    assert home.calls == ["00005", "00005", "00006", "00006", "00001", "00001"]
    assert home.status()["coverage"]["videos"] == 6


def test_pause_during_wait_is_observed_before_recovered_memory(home, monkeypatch):
    home.add("00001")
    remaining = iter([2.4, 2.5])
    monkeypatch.setattr(runner, "_commit_available", lambda: next(remaining))
    monkeypatch.setattr(
        runner,
        "time",
        SimpleNamespace(sleep=lambda _: (home.state / "pause").touch(), time=time.time),
    )
    assert runner.main(WRITE) == 0
    assert home.status()["state"] == "paused"
    assert not home.loads and not home.index.exists()


def test_wait_memory_and_pause_between_whole_videos(home, monkeypatch):
    home.add("00001", 2)
    home.add("00002", 2)
    sleeps = []

    def sleep(seconds):
        assert home.status()["state"] == "waiting_memory"
        sleeps.append(seconds)

    monkeypatch.setattr(
        runner, "time", SimpleNamespace(sleep=sleep, time=time.time, monotonic=time.monotonic)
    )
    monkeypatch.setattr(runner, "_commit_available", lambda: 2.4 if not sleeps else 2.5)

    def pause_after_first_frame(raw):
        (home.state / "pause").touch()
        return []

    monkeypatch.setattr(
        runner.builder, "_ocr", lambda _, **kw: ("synthetic", pause_after_first_frame)
    )
    assert runner.main(WRITE) == 0
    assert sleeps == [15]
    assert home.status()["state"] == "paused"
    assert home.status()["coverage"] == dict(videos=1, frames=2, frames_with_text=0)
    assert (home.state / "pause").exists()


@pytest.mark.parametrize(("local", "external"), [(5, 29), (20, 28)])
def test_low_disk_does_not_start_recognizer(home, monkeypatch, local, external):
    home.add("00001")
    monkeypatch.setattr(
        runner, "_space", lambda _: {str(home.root): external, str(runner.PROJECT_ROOT): local}
    )
    with pytest.raises(RuntimeError, match="reserve"):
        runner.main(WRITE)
    assert home.status()["state"] == "stopped"
    assert not home.loads and not home.index.exists()


def test_oversize_and_changed_ready_count_never_overwrite(home):
    home.add("00001")
    assert runner.main(WRITE) == 0
    before = home.index.read_bytes()
    with closing(sqlite3.connect(home.graph)) as db, db:
        db.execute("UPDATE videos SET frames=3 WHERE video_id='00001'")
    home.add("00002", 4097)
    assert runner.main(WRITE) == 1
    assert home.status()["errors"] == {
        "00001": "changed_frame_count",
        "00002": "more_than_4096_frames",
    }
    assert home.index.read_bytes() == before
