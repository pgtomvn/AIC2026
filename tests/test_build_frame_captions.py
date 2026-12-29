"""Exercise caption orchestration with local fake vectors and a deterministic text bank."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import build_frame_captions as build
from scripts import index_vbs_corpus as corpus


def _hash(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _json(path: Path, data: dict) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")
    return _hash(path.read_bytes())


@pytest.fixture
def local(tmp_path, monkeypatch):
    root = tmp_path / "external"
    root.mkdir()
    state = tmp_path / "state"
    graph = tmp_path / "graphs"
    jobs = root / "jobs.sqlite3"
    artifacts = root / "artifacts.sqlite3"
    qdrant = {
        "url": "http://127.0.0.1:6343",
        "grpc_port": 6344,
        "collections": {"native_frames": "frames_{batch}"},
    }
    cfg = {
        "services": {"qdrant": qdrant},
        "data": {
            "catalog_db": str(jobs),
            "artifact_db": str(artifacts),
            "vbs_data_root": str(root),
        },
    }
    with closing(sqlite3.connect(jobs)) as db:
        db.executescript("""CREATE TABLE videos(batch_id,video_id,active,source_sha256);
            CREATE TABLE stages(batch_id,video_id,stage_name,state,fingerprint);""")
    with closing(sqlite3.connect(artifacts)) as db:
        db.execute("""CREATE TABLE canonical_frames(batch_id,video_id,source_frame_idx,
            keyframe_ordinal,timestamp_ms,image_uri,source_sha256,shot_id,extractor_version,index_ready)""")

    def add(ds, video, *, bad_receipt=False):
        batch = build.BATCHES[ds]
        directory = graph / batch
        directory.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(directory / "timeline.sqlite3")) as db, db:
            db.executescript(
                "CREATE TABLE IF NOT EXISTS header(batch_id PRIMARY KEY); CREATE TABLE IF NOT EXISTS videos(video_id,frames,topics);"
            )
            db.execute("INSERT OR IGNORE INTO header VALUES (?)", (batch,))
            db.execute("INSERT INTO videos VALUES (?,1,1)", (video,))
        source = ledger_sha = _hash(video.encode())
        image = root / "image.webp"
        version = "sample"
        manifest = None
        if ds == "lhe":
            manifest = root / "lhe/keyframes" / f"{video}.json"
            ledger_sha = _json(manifest, {"source_sha256": source, "video_id": video})
        if ds == "mvk1":
            folder = root / "mvk/small-keyframes/MVK1"
            folder.mkdir(parents=True, exist_ok=True)
            image = folder / f"{video}.jpg"
            image.write_bytes(b"synthetic-fixture")
            manifest = image.with_suffix(".json")
            digest = _json(
                manifest,
                dict(
                    video_id=video,
                    metadata_sha256=source,
                    frames=[
                        dict(
                            sha256=_hash(image.read_bytes()), source_frame_idx=7, timestamp_ms=1500
                        )
                    ],
                ),
            )
            version = "vbs-mvk1-small-midpoint-v1-" + digest[:16]
        frame = dict(
            batch_id=batch,
            video_id=video,
            source_frame_idx=7,
            keyframe_ordinal=1,
            timestamp_ms=1500,
            image_uri=str(image),
            source_sha256=source,
            shot_id="s1",
            extractor_version=version,
        )
        with closing(sqlite3.connect(artifacts)) as db, db:
            db.execute(
                "INSERT INTO canonical_frames VALUES (?,?,?,?,?,?,?,?,?,1)", tuple(frame.values())
            )
        model_id = build.domain_captions.MODEL_ID
        folder = root / "embeddings" / batch / model_id
        doc = dict(
            batch_id=batch,
            video_id=video,
            model_fingerprint=model_id,
            vector_dimension=768,
            frames=[frame],
        )
        _json(folder / f"{video}.json", doc)
        matrix = np.zeros((1, 768), dtype=np.float16)
        matrix[0, 0] = 1
        file = folder / f"{video}.npy"
        np.save(file, matrix, allow_pickle=False)
        prefix = build.vector_receipt_prefix(qdrant, batch)
        collection = build.batch_collection_name(qdrant["collections"]["native_frames"], batch)
        fp = build._mapping_fingerprint(doc, matrix, collection, prefix)
        with closing(sqlite3.connect(jobs)) as db, db:
            db.execute("INSERT INTO videos VALUES (?,?,1,?)", (batch, video, ledger_sha))
            for stage in (
                "vbs_frames",
                "vbs_metadata",
                "qdrant_vectors",
                "vbs_asr",
                "vbs_asr_meili",
            ):
                db.execute(
                    "INSERT INTO stages VALUES (?,?,?,'completed',?)",
                    (batch, video, stage, "wrong" if bad_receipt else fp),
                )

        def read():
            with closing(build._ro(jobs)) as j, closing(build._ro(artifacts)) as db:
                return build._read_video(cfg, ds, video, 1, j, db)

        return SimpleNamespace(
            read=read,
            manifest=manifest,
            image=image,
            file=file,
            fp=fp,
            source=source,
            ledger=ledger_sha,
            target=root / "frame-captions" / f"{batch}.sqlite3",
        )

    banks = []

    def fake_bank(batch):
        banks.append(batch)
        return lambda matrix: ["fixture caption"] * len(matrix)

    monkeypatch.setattr(build, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(build, "STATE", state)
    monkeypatch.setattr(build, "GRAPH", graph)
    monkeypatch.setattr(build, "load_config", lambda: {})
    monkeypatch.setattr(build, "vbs_state_config", lambda base, batch: cfg)
    monkeypatch.setattr(build, "_commit_available", lambda: 4.0)
    monkeypatch.setattr(build, "_space", lambda _: {str(tmp_path): 5.01, str(root): 100.0})
    monkeypatch.setattr(build.domain_captions, "build_bank", fake_bank)
    return SimpleNamespace(
        root=root,
        jobs=jobs,
        artifacts=artifacts,
        state=state,
        add=add,
        banks=banks,
        cfg=cfg,
        status=lambda ds: json.loads((state / f"{ds}.json").read_bytes()),
    )


def test_default_is_dry_and_limits_to_ready_videos(local, capsys):
    ready = local.add("v3c", "12345")
    local.add("v3c", "12346", bad_receipt=True)
    assert build.main(["--dataset", "v3c"]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["planned"] == plan["planned_frames"] == 1
    assert plan["first"] == ["12345"] and not plan["write"]
    assert not local.banks and not local.state.exists() and not ready.target.exists()
    for videos in (["12345", "12345"], ["12346"], ["../bad"]):
        with pytest.raises(ValueError):
            build.run("v3c", videos=videos, limit=None, write=False)


@pytest.mark.parametrize(
    "argv",
    [
        ["--dataset", "lhe", "--write"],
        ["--dataset", "all", "--videos", "LHE01"],
        ["--dataset", "lhe", "--limit", "0"],
        ["--dataset", "lhe", "--limit", "65"],
        ["--dataset", "lhe", "--full", "--limit", "1"],
        ["--dataset", "unknown"],
        ["--dataset", "lhe", "--write", "--full", "--follow-ingest"],
        ["--dataset", "all", "--write", "--limit", "1", "--follow-ingest"],
    ],
)
def test_cli_rejects_unbounded_or_ambiguous_requests(local, argv):
    with pytest.raises(SystemExit):
        build.main(argv)
    assert not local.banks and not local.state.exists()


def test_follow_catches_up_with_last_completed_batch(local, monkeypatch):
    local.add("v3c", "12345")
    t32 = local.state.parent / "t32"
    monkeypatch.setattr(build, "T32_STATE", t32)
    producer = t32 / "status.json"
    _json(producer, dict(state="running", batches=1, updated=time.time()))
    run = build.run

    def process(*args, **kwargs):
        result = run(*args, **kwargs)
        if result["coverage"]["videos"] == 1:
            local.add("v3c", "12346")
            _json(producer, dict(state="complete", batches=2, updated=time.time()))
        return result

    monkeypatch.setattr(build, "run", process)
    assert build.main(["--dataset", "v3c", "--full", "--write", "--follow-ingest"]) == 0
    assert local.status("v3c")["coverage"]["frames"] == 2
    assert local.status("v3c")["added"] == 1


def test_v3c_v2_has_its_own_index_status_and_pause_marker(local, monkeypatch):
    v = local.add("v3c", "12345")
    args = ["--dataset", "v3c", "--full", "--write"]
    assert build.main(args) == 0
    old = v.target.read_bytes()
    old_state = local.status("v3c")
    new = v.target.with_name("vbs-v3c-v2.sqlite3")
    new_state = local.state.with_name("captions-v2")

    def factory():
        return lambda m: ["second template"] * len(m)

    monkeypatch.setattr(build.domain_captions, "build_v3c_v2_bank", factory)
    assert build.main(["--dataset", "v3c", "--v3c-v2", "--limit", "1"]) == 0
    assert not new.exists() and not new_state.exists()
    with pytest.raises(SystemExit):
        build.main(["--dataset", "all", "--v3c-v2", "--write", "--full"])
    assert build.main([*args, "--v3c-v2"]) == 0
    assert build.main([*args, "--v3c-v2"]) == 0
    report = json.loads((new_state / "v3c.json").read_bytes())
    assert report["state"] == "up_to_date" and report["coverage"]["frames"] == 1
    assert report["coverage"]["engine"].endswith(build.domain_captions.V3C_V2_FINGERPRINT)
    local.add("v3c", "12346")
    (new_state / "pause").touch()
    assert build.main([*args, "--v3c-v2"]) == 0
    assert json.loads((new_state / "v3c.json").read_bytes())["state"] == "paused"
    assert v.target.read_bytes() == old and local.status("v3c") == old_state


def test_bad_midpoint_does_not_block_independent_collections(local):
    v = local.add("mvk1", build._SHORT)
    v.image.write_bytes(b"changed")
    local.add("lhe", "LHE01")
    local.add("mvk2", "Cove_0001")
    local.add("v3c", "12345")
    assert build.main(["--dataset", "all", "--full", "--write"]) == 1
    assert local.status("mvk1")["state"] == "incomplete"
    for ds in ["lhe", "mvk2", "v3c"]:
        assert local.status(ds)["coverage"]["frames"] == 1


def test_vector_bytes_receipt_and_ready_metadata(local):
    v = local.add("v3c", "12345")
    frames, matrix, fp = v.read()
    assert frames[0]["timestamp_ms"] == 1500 and fp == v.fp
    matrix[0, 0] = -1
    np.save(v.file, matrix, allow_pickle=False)
    with pytest.raises(ValueError, match="receipt"):
        v.read()
    matrix[0, 0] = 1
    np.save(v.file, matrix, allow_pickle=False)
    with closing(sqlite3.connect(local.artifacts)) as db, db:
        db.execute("UPDATE canonical_frames SET index_ready=0")
    with pytest.raises(ValueError, match="Canonical"):
        v.read()


def test_lhe_two_digests_and_replay(local):
    v = local.add("lhe", "LHE01")
    assert v.ledger == _hash(v.manifest.read_bytes()) != v.source
    args = ["--dataset", "lhe", "--videos", "LHE01", "--write"]
    assert build.main(args) == 0 and local.status("lhe")["added"] == 1
    with closing(build._ro(v.target)) as db:
        assert db.execute("SELECT source_sha256,frames FROM videos").fetchall() == [(v.source, 1)]
    assert build.main(args) == 0 and local.status("lhe")["skipped"] == 1
    assert build.main(["--dataset", "lhe", "--full", "--write"]) == 0
    assert local.status("lhe")["state"] == "up_to_date"
    digest = _json(v.manifest, dict(video_id="LHE01", source_sha256="e" * 64))
    with pytest.raises(ValueError, match="manifest"):
        v.read()
    with closing(sqlite3.connect(local.jobs)) as db, db:
        db.execute("UPDATE videos SET source_sha256=?", (digest,))
    with pytest.raises(ValueError, match="Canonical"):
        v.read()


def test_mvk1_only_fills_the_unpublished_midpoint_and_checks_image(local):
    video = build._SHORT
    v = local.add("mvk1", video)
    local.add("mvk1", "Other_0002")
    plan = build.run("mvk1", videos=None, limit=None, write=False)
    assert plan["first"] == [video] and plan["planned"] == 1
    source = v.read()
    _, rows = build._produce(local.root, "mvk1", video, source, lambda _: ["test"])
    assert rows == [(7, 1, 1500, "test")]
    v.image.write_bytes(b"changed")
    with pytest.raises(ValueError, match="fallback"):
        build._produce(
            local.root, "mvk1", video, source, lambda _: pytest.fail("unexpected inference")
        )


@pytest.mark.parametrize("disk", ["D", "E"])
def test_disk_reserves_before_model(local, monkeypatch, disk):
    v = local.add("lhe", "LHE01")
    monkeypatch.setattr(
        build,
        "_space",
        lambda root: {
            str(build.PROJECT_ROOT): 5 if disk == "D" else 20,
            str(root): 28.1 if disk == "E" else 80,
        },
    )
    with pytest.raises(RuntimeError, match="reserve"):
        build.main(["--dataset", "lhe", "--full", "--write"])
    assert local.status("lhe")["state"] == "stopped"
    assert not local.banks and not v.target.exists()


def test_pause_arrives_while_waiting_for_commit(local, monkeypatch):
    v = local.add("lhe", "LHE01")

    def pause(_):
        assert local.status("lhe")["state"] == "waiting_memory"
        (local.state / "pause").touch()

    monkeypatch.setattr(
        build, "_commit_available", lambda: 3.5 if (local.state / "pause").exists() else 2.0
    )
    monkeypatch.setattr(build, "time", SimpleNamespace(time=time.time, sleep=pause))
    assert build.main(["--dataset", "lhe", "--full", "--write"]) == 0
    assert local.status("lhe")["state"] == "paused"
    assert not local.banks and not v.target.exists()


def test_reader_at_commit_retries_whole_video_once(local, monkeypatch):
    first = local.add("v3c", "12345")
    assert build.main(["--dataset", "v3c", "--full", "--write"]) == 0
    local.add("v3c", "12346")
    writer = build.frame_captions.open_writer
    delays = []

    def fast_writer(*args):
        db = writer(*args)
        db.execute("PRAGMA busy_timeout=0")
        return db

    monkeypatch.setattr(build.frame_captions, "open_writer", fast_writer)
    with closing(build._ro(first.target)) as reader:
        reader.execute("BEGIN")
        assert reader.execute("SELECT frames FROM header").fetchone() == (1,)

        def release(delay):
            assert local.status("v3c")["state"] == "waiting_reader"
            delays.append(delay)
            reader.rollback()

        monkeypatch.setattr(build, "time", SimpleNamespace(time=time.time, sleep=release))
        assert build.main(["--dataset", "v3c", "--full", "--write"]) == 0
    assert delays == [1]
    assert local.status("v3c")["added"] == 1
    assert local.status("v3c")["busy_retries"] == 1
    assert build.frame_captions.coverage(first.target, "vbs-v3c")["frames"] == 2


@pytest.mark.parametrize("code,waits", [(sqlite3.SQLITE_BUSY, 6), (sqlite3.SQLITE_IOERR, 0)])
def test_permanent_caption_failure_is_bounded(local, monkeypatch, code, waits):
    video = local.add("v3c", "12345")
    delays = []

    def fail(*args):
        exc = sqlite3.OperationalError("simulated")
        exc.sqlite_errorcode = code
        raise exc

    monkeypatch.setattr(build.frame_captions, "append_video", fail)
    monkeypatch.setattr(build, "time", SimpleNamespace(time=time.time, sleep=delays.append))
    with pytest.raises(sqlite3.OperationalError, match="simulated"):
        build.main(["--dataset", "v3c", "--full", "--write"])
    assert len(delays) == waits
    assert local.status("v3c")["state"] == "stopped"
    assert build.frame_captions.coverage(video.target, "vbs-v3c")["frames"] == 0


def test_changed_vector_receipt_same_endpoint_during_generation(local, monkeypatch):
    v = local.add("v3c", "12345")

    def generate(_):
        with closing(sqlite3.connect(local.jobs)) as db, db:
            db.execute(
                "UPDATE stages SET fingerprint=? WHERE stage_name='qdrant_vectors'",
                (v.fp[:-1] + ("0" if v.fp[-1] != "0" else "1"),),
            )
        return ["test"]

    monkeypatch.setattr(build.domain_captions, "build_bank", lambda _: generate)
    assert build.main(["--dataset", "v3c", "--full", "--write"]) == 1
    assert local.status("v3c")["state"] == "incomplete"
    assert build.frame_captions.coverage(v.target, "vbs-v3c")["frames"] == 0


@pytest.mark.parametrize(
    ("system", "failures", "delays", "success"),
    [
        ("nt", 2, [0.05, 0.1], True),
        ("nt", 9, [0.05, 0.1, 0.2, 0.4, 0.5, 0.5, 0.5, 0.5], False),
        ("posix", 1, [], False),
    ],
)
def test_atomic_retries_only_windows_permission_errors(
    tmp_path, monkeypatch, system, failures, delays, success
):
    target = tmp_path / "state.json"
    temp = target.with_suffix(".tmp")
    _json(target, {"state": "before"})
    attempts = []
    waits = []
    flushes = []
    original = Path.replace

    def replace(path, dest):
        assert path == temp and dest == target
        assert json.loads(target.read_bytes()) == {"state": "before"}
        assert json.loads(temp.read_bytes()) == {"state": "after"}
        attempts.append(path)
        if len(attempts) <= failures:
            raise PermissionError("simulated sharing violation")
        return original(path, dest)

    monkeypatch.setattr(corpus, "os", SimpleNamespace(name=system, fsync=flushes.append))
    monkeypatch.setattr(corpus, "time", SimpleNamespace(sleep=waits.append))
    monkeypatch.setattr(Path, "replace", replace)
    if success:
        corpus._atomic(target, {"state": "after"})
    else:
        with pytest.raises(PermissionError):
            corpus._atomic(target, {"state": "after"})
    assert len(flushes) == 1 and waits == delays and len(attempts) == len(delays) + 1
    assert json.loads(target.read_bytes()) == {"state": "after" if success else "before"}
