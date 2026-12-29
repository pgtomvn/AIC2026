"""Offline tests with synthetic frames and callbacks, no OCR runtime or services."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from scripts import build_v3c_ocr as build
from scripts import index_vbs_corpus
from scripts.index_vectors import vector_receipt_prefix
from src.retrieval.v3c_ocr import check_index, coverage, search


@pytest.fixture(autouse=True)
def safe_memory(monkeypatch):
    monkeypatch.setattr(index_vbs_corpus, "_commit_available", lambda: 5)


def _frames(root: Path, v: str = "18457") -> list[build.Frame]:
    (root / v).mkdir()
    result = []
    for i in (1, 2, 3):
        path = root / v / f"{v}_{i}.webp"
        path.write_bytes(bytes([i]))
        result.append(build.Frame(v, 90 * i, i, 3003 * i, str(path), "f" + str(i)))
    return result


def _recognize(data: bytes) -> list[dict]:
    text, confidence = {
        1: ("Model in Motion 2010", 0.95),
        2: ("Motion review", 0.8),
        3: ("Model in Motion 2010", 0.59),
    }[data[0]]
    return [{"text_nfc": text, "confidence": confidence}]


def test_literal_terms_order_and_frame_identity(tmp_path):
    path = tmp_path / "ocr.sqlite3"
    with closing(build._index(path, "test")) as db:
        assert check_index(db) == "test"
        assert build.append_video(db, _frames(tmp_path), tmp_path, _recognize)
    assert coverage(path) == {"videos": 1, "frames": 3, "frames_with_text": 2}
    hits = search(path, ' MoTiOn, "MODEL" 2010 2010 ')
    assert len(hits) == 1
    score = hits[0].pop("score")
    assert isinstance(score, float) and score > 0
    assert hits[0] == dict(
        video_id="18457",
        source_frame_idx=90,
        keyframe_ordinal=1,
        timestamp_ms=3003,
        text="Model in Motion 2010",
    )
    assert len(search(path, "motion")) == 2
    assert search(path, "model motion", phrases=("model motion",)) == []
    assert search(path, "motion motion", phrases=("motion motion",)) == []
    assert len(search(path, "motion 2010 model", phrases=("motion 2010", "model"))) == 1
    assert search(path, "motion", limit=1) == search(path, "motion")[:1]
    for query in ("", "  *:()'  ", "model OR review", "mode*", "model review", "-@", "東京"):
        assert search(path, query) == []
    for limit in (0, -1, True, 1001):
        with pytest.raises(ValueError):
            search(path, "motion", limit=limit)
    with pytest.raises(ValueError):
        search(path, "a" * 2049)


def test_independent_reader_atomic_commit_retry_skip_and_source_change(tmp_path):
    path = tmp_path / "ocr.sqlite3"
    first = _frames(tmp_path)
    second = _frames(tmp_path, "18242")
    with closing(build._index(path, "test")) as db:
        build.append_video(db, first, tmp_path, _recognize)

        def interrupted(data):
            if data[0] == 2:
                raise KeyboardInterrupt
            return _recognize(data)

        with pytest.raises(KeyboardInterrupt):
            build.append_video(db, second, tmp_path, interrupted)
        with pytest.raises(sqlite3.IntegrityError):
            build.append_video(db, [second[0], second[0]], tmp_path, _recognize)
        assert coverage(path)["videos"] == 1
        assert len(search(path, "motion")) == 2
        assert build.append_video(db, second, tmp_path, _recognize)
        assert not build.append_video(
            db, first, tmp_path, lambda _: pytest.fail("Duplicate inference")
        )
        Path(first[1].image).write_bytes(b"changed")
        with pytest.raises(ValueError, match="overwrite"):
            build.append_video(db, first, tmp_path, _recognize)
    assert coverage(path)["frames"] == 6
    assert len(search(path, "model")) == 2


def test_resume_rejects_corrupt_identity_or_coverage_without_rewriting(tmp_path):
    path = tmp_path / "ocr.sqlite3"
    frames = _frames(tmp_path)
    with closing(build._index(path, "test")) as db:
        assert build.append_video(db, frames, tmp_path, _recognize)
        with db:
            db.execute("UPDATE frames SET timestamp_ms=9999 WHERE keyframe_ordinal=1")
        with pytest.raises(ValueError, match="overwrite"):
            build.append_video(db, frames, tmp_path, _recognize)
        assert db.execute(
            "SELECT timestamp_ms FROM frames WHERE keyframe_ordinal=1"
        ).fetchone() == (9999,)
        with db:
            db.execute("UPDATE frames SET timestamp_ms=3003 WHERE keyframe_ordinal=1")
            db.execute("UPDATE videos SET frames_with_text=4")
        with pytest.raises(ValueError, match="coverage"):
            coverage(path)
        with pytest.raises(ValueError, match="overwrite"):
            build.append_video(db, frames, tmp_path, _recognize)


def test_missing_or_foreign_index_and_unsafe_images(tmp_path, monkeypatch):
    path = tmp_path / "missing.sqlite3"
    with pytest.raises(FileNotFoundError):
        search(path, "model")
    assert not path.exists()
    path.write_bytes(b"foreign")
    with pytest.raises(sqlite3.Error):
        coverage(path)
    with pytest.raises(sqlite3.Error):
        build._index(path, "test")
    assert path.read_bytes() == b"foreign"
    frames = _frames(tmp_path)
    with closing(build._index(tmp_path / "index.sqlite3", "test")) as db:
        with pytest.raises(ValueError, match="path"):
            build.append_video(db, [frames[0]._replace(image=str(path))], tmp_path, _recognize)
        monkeypatch.setattr(index_vbs_corpus, "_commit_available", lambda: 2.2)
        with pytest.raises(RuntimeError, match="free commit"):
            build.append_video(db, frames, tmp_path, _recognize)
        assert db.execute("select count(*) from videos").fetchone() == (0,)
    with pytest.raises(ValueError, match="mix OCR"):
        build._index(tmp_path / "index.sqlite3", "another")


def test_cli_requires_active_database_and_explicit_write(tmp_path, monkeypatch, capsys):
    from src.utils import io_helpers

    destination = tmp_path / "test.sqlite3"
    config = {"data": {}}
    monkeypatch.setattr(io_helpers, "load_config", lambda: config)
    monkeypatch.setattr(build, "DEFAULT_INDEX", destination)
    monkeypatch.setattr(build, "_ocr", lambda _: pytest.fail("unexpected model load"))
    monkeypatch.setattr(build, "vbs_state_config", lambda cfg, batch: cfg)
    with pytest.raises(ValueError, match="active VBS"):
        build.main(["--videos", "18457"])
    monkeypatch.setattr(build, "vbs_state_config", lambda cfg, batch: dict(cfg))
    monkeypatch.setattr(
        build, "select_frames", lambda cfg, videos, cap: {"18457": _frames(tmp_path)}
    )
    assert build.main(["--videos", "18457"]) == 0
    assert '"write": false' in capsys.readouterr().out
    assert not destination.exists()


def _database(path: Path, sql: str) -> None:
    with closing(sqlite3.connect(path)) as db:
        db.executescript(sql)


def test_only_verified_active_frames_from_matching_target(tmp_path, monkeypatch):
    jobs = tmp_path / "jobs.sqlite3"
    artifacts = tmp_path / "artifacts.sqlite3"
    graph = tmp_path / "graph.sqlite3"
    monkeypatch.setattr(build, "GRAPH", graph)
    qdrant = {
        "url": "http://127.0.0.1:6343",
        "grpc_port": 6344,
        "collections": {"native_frames": "frames_{batch}"},
    }
    cfg = {
        "data": {"artifact_db": str(artifacts), "catalog_db": str(jobs)},
        "services": {"qdrant": qdrant},
    }
    prefix = vector_receipt_prefix(qdrant, "vbs-v3c")
    _database(
        jobs,
        f"""
    CREATE TABLE videos(batch_id,video_id,active);
    CREATE TABLE stages(batch_id,video_id,stage_name,fingerprint,state);
    INSERT INTO videos VALUES ('vbs-v3c','18457',1);
    INSERT INTO stages VALUES
      ('vbs-v3c','18457','vbs_frames','','completed'),
      ('vbs-v3c','18457','vbs_metadata','','completed'),
      ('vbs-v3c','18457','vbs_asr','','completed'),
      ('vbs-v3c','18457','vbs_asr_meili','','completed'),
      ('vbs-v3c','18457','qdrant_vectors','{prefix}abc','completed');
    """,
    )
    _database(
        artifacts,
        """
    CREATE TABLE canonical_frames(batch_id,video_id,source_frame_idx,keyframe_ordinal,
                                  timestamp_ms,image_uri,record_fingerprint,index_ready);
    INSERT INTO canonical_frames VALUES ('vbs-v3c','18457',90,1,3003,'f1','a',1),
                                       ('vbs-v3c','18457',186,2,6206,'f2','b',1);
    """,
    )
    _database(
        graph,
        """
    CREATE TABLE header(batch_id);
    INSERT INTO header VALUES ('vbs-v3c');
    CREATE TABLE videos(video_id,frames,topics);
    INSERT INTO videos VALUES ('18457',2,1);
    """,
    )
    for invalid in ([], ["../"], ["18457", "18457"], [" 18457"]):
        with pytest.raises(ValueError):
            build.select_frames(cfg, invalid, 2)
    with pytest.raises(ValueError, match="exceed"):
        build.select_frames(cfg, ["18457"], 1)
    assert build.select_frames(cfg, ["18457"], 2)["18457"][1].source == 186
    qdrant["grpc_port"] = 6334
    with pytest.raises(ValueError, match="receipts"):
        build.select_frames(cfg, ["18457"], 2)
    qdrant["grpc_port"] = 6344
    _database(graph, "UPDATE videos SET frames=3;")
    with pytest.raises(ValueError, match="Graph"):
        build.select_frames(cfg, ["18457"], 2)
    _database(graph, "UPDATE videos SET frames=2;")
    _database(artifacts, "UPDATE canonical_frames SET index_ready=0 WHERE keyframe_ordinal=2;")
    with pytest.raises(ValueError, match="canonical"):
        build.select_frames(cfg, ["18457"], 2)
