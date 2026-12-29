"""CPU-only checks for the isolated, frame-level ClipCap channel."""

import hashlib
import json
import sqlite3
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import build_mvk_captions as builder
from src.retrieval.mvk_captions import BATCH, coverage, search, search_phrases


@pytest.fixture
def sample(tmp_path, monkeypatch):
    root = tmp_path / "data"
    catalog = tmp_path / "jobs.sqlite3"
    archive = tmp_path / "artifacts.sqlite3"
    cfg = dict(
        data=dict(catalog_db=str(catalog), artifact_db=str(archive), vbs_data_root=str(root))
    )
    monkeypatch.setattr(builder.shutil, "disk_usage", lambda _: SimpleNamespace(free=6 << 30))
    with closing(sqlite3.connect(catalog)) as jobs, closing(sqlite3.connect(archive)) as db:
        jobs.executescript("""
            CREATE TABLE videos(batch_id,video_id,source_sha256,active);
            CREATE TABLE stages(batch_id,video_id,stage_name,state,fingerprint);
            CREATE TABLE artifacts(batch_id,video_id,stage_name,kind,fingerprint,size_bytes,sha256);
            """)
        db.execute("""CREATE TABLE canonical_frames(batch_id,video_id,source_frame_idx,
            keyframe_ordinal,timestamp_ms,image_uri,source_sha256,shot_id,extractor_version,index_ready)""")
        for loc in ["Reef", "Shoal"]:
            ids = ["00001", "00002", "00003"]
            paths = [f"information/selected_frames/{loc}/0001_{key}.jpg" for key in ids]
            source = root / f"mvk/information/metadata/{loc}/0001.json"
            source.parent.mkdir(parents=True)
            # Caption arrays are deliberately in a different order from the image selector.
            data = dict(
                filename="0001.mp4",
                selected_frames=[dict(id=ids, path=paths)],
                captions=[
                    dict(
                        id=ids[::-1],
                        ClipCapCaption=[
                            "turtles near the sea",
                            "A sea turtle swims.",
                            "A sea turtle swims.",
                        ],
                    )
                ],
            )
            source.write_text(json.dumps(data), encoding="utf8")
            sha = hashlib.sha256(source.read_bytes()).hexdigest()
            video = loc + "_0001"
            args = BATCH, video
            jobs.execute("INSERT INTO videos VALUES(?,?,?,1)", (*args, sha))
            for name in ("vbs_frames", "qdrant_vectors"):
                jobs.execute("INSERT INTO stages VALUES(?,?,?,'completed','fp')", (*args, name))
            jobs.execute(
                "INSERT INTO artifacts VALUES(?,?,'vbs_frames','vbs_frames','fp',3,?)", (*args, sha)
            )
            for k, (key, rel) in enumerate(zip(ids, paths, strict=True), 1):
                db.execute(
                    "INSERT INTO canonical_frames VALUES(?,?,?,?,?,?,?,?,?,1)",
                    (
                        *args,
                        k * 101,
                        k,
                        738 + k * 1079,
                        str(root / "mvk" / rel),
                        sha,
                        "mvk1:" + key,
                        "vbs-mvk1-keyframes-v1",
                    ),
                )
        jobs.commit()
        db.commit()
    return cfg, tmp_path / "sidecar.sqlite3"


def _change(path, sql):
    with closing(sqlite3.connect(path)) as db:
        db.execute(sql)
        db.commit()


def test_frame_identity_phrase_coverage_and_no_reader_writes(sample):
    cfg, target = sample
    stats = builder.build(cfg, target, limit=2)
    assert stats["distinct"] == 2 and stats["excluded"] == []
    assert coverage(target) == {"videos": 2, "frames": 6}
    old = target.read_bytes()
    hits = search(target, "find a sea turtle")
    assert [(x["video_id"], x["keyframe_ordinal"]) for x in hits] == [
        (video, k) for k in (1, 2, 3) for video in ("Reef_0001", "Shoal_0001")
    ]
    assert hits[0]["batch_id"] == BATCH
    assert hits[0]["text"] == "A sea turtle swims."
    assert hits[0]["timestamp_ms"] == 1817 and hits[0]["source_frame_idx"] == 101
    assert isinstance(hits[0]["score"], float) and 1.0 == hits[0]["score"] > hits[-1]["score"] > 0
    assert search(target, "Sea turtle", limit=2) == hits[:2]
    assert search(target, "TURTLES swimming") == hits[:4]
    assert not search(target, "turtle shark")
    assert search(target, "shark sea turtle")
    assert search_phrases(target, ("a sea", "turtle swims")) == hits[:4]
    assert search_phrases(target, ("near the sea",), limit=1)[0]["keyframe_ordinal"] == 3
    assert not search_phrases(target, ("turtle sea",))
    assert not search_phrases(target, ("near sea",))
    assert not search_phrases(target, ("sea sea",))
    assert not search(target, "    * OR and the ! ")
    assert not search(target, '""" NEAR( OR 1=1 ; DROP TABLE terms --')
    with pytest.raises(FileExistsError):
        builder.build(cfg, target, limit=1)
    assert target.read_bytes() == old
    assert list(target.parent.glob(target.name + "-*")) == []


def test_corrupt_coverage_or_frame_is_not_silently_accepted(sample):
    cfg, target = sample
    builder.build(cfg, target, limit=1)
    _change(target, "UPDATE header SET frames=4")
    with pytest.raises(ValueError, match="coverage"):
        coverage(target)
    _change(target, "UPDATE header SET frames=3")
    _change(target, "UPDATE frames SET source_frame_idx=-99 WHERE keyframe_ordinal=2")
    with pytest.raises(ValueError, match="hit"):
        search(target, "turtle")


def test_no_clobber_on_publish_race(sample, monkeypatch):
    cfg, target = sample

    def concurrent_publisher(scratch):
        target.write_bytes(b"other builder")
        return coverage(scratch)

    monkeypatch.setattr(builder, "coverage", concurrent_publisher)
    with pytest.raises(FileExistsError):
        builder.build(cfg, target, limit=1)
    assert target.read_bytes() == b"other builder"
    assert not list(target.parent.glob(".mvk1-*"))


def test_limits_and_bad_or_missing_index(tmp_path):
    path = tmp_path / "missing.sqlite3"
    for fn in (coverage, lambda p: search(p, "shark")):
        with pytest.raises(OSError):
            fn(path)
    assert not path.exists()
    for limit in (True, 0, -1, 201, 2.5):
        with pytest.raises(ValueError):
            search(path, "fish", limit=limit)
    for query in ("x" * 4097, " ".join(str(i) for i in range(13))):
        with pytest.raises(ValueError):
            search(path, query)
    path.write_bytes(b"not SQLite")
    with pytest.raises(sqlite3.Error):
        search(path, "fish")


@pytest.mark.parametrize(
    "sql",
    ["DELETE FROM header", "UPDATE header SET version=0", "UPDATE header SET batch_id='vbs-v3c'"],
)
def test_bad_header_is_not_a_valid_empty_index(sample, sql):
    cfg, path = sample
    builder.build(cfg, path, limit=1)
    _change(path, sql)
    with pytest.raises(ValueError):
        coverage(path)
    with pytest.raises(ValueError):
        search(path, "fish")


@pytest.mark.parametrize(
    "database,sql",
    [
        ("artifact_db", "UPDATE canonical_frames SET keyframe_ordinal=99"),
        ("artifact_db", "UPDATE canonical_frames SET index_ready=0"),
        ("artifact_db", "UPDATE canonical_frames SET source_sha256='foreign'"),
        ("artifact_db", "UPDATE canonical_frames SET shot_id='mvk1:00999'"),
        ("artifact_db", "UPDATE canonical_frames SET image_uri='../other'"),
        ("artifact_db", "UPDATE canonical_frames SET timestamp_ms=-1"),
        ("artifact_db", "DELETE FROM canonical_frames"),
        ("catalog_db", "UPDATE videos SET active=0"),
        ("catalog_db", "UPDATE stages SET state='running'"),
        ("catalog_db", "UPDATE artifacts SET size_bytes=4"),
    ],
)
def test_stale_source_is_never_published(sample, database, sql):
    cfg, target = sample
    _change(cfg["data"][database], sql)
    with pytest.raises(ValueError):
        builder.build(cfg, target, limit=2)
    assert not target.exists()
    assert not list(target.parent.glob(".mvk1-*"))


def test_metadata_mutation_and_empty_or_duplicate_ids_rejected(sample):
    cfg, target = sample
    path = Path(cfg["data"]["vbs_data_root"]) / "mvk/information/metadata/Reef/0001.json"
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(ValueError, match="Stale"):
        builder.build(cfg, target, limit=1)
    assert not target.exists()
    for ids in (["00001", "00001"], ["1", "00002"], ["00001"]):
        data = {"captions": [dict(id=ids, ClipCapCaption=["turtle", "shark"])]}
        with pytest.raises(ValueError):
            builder._pairs(data, "captions", "ClipCapCaption")


def test_requires_scope_and_reserves_disk(sample, monkeypatch):
    cfg, target = sample
    with pytest.raises(SystemExit):
        builder.main([])
    for kw in ({}, {"limit": -1}, {"limit": 101}, {"limit": 1, "full": True}):
        with pytest.raises(ValueError):
            builder.build(cfg, target, **kw)
    monkeypatch.setattr(builder, "DEFAULT_PATH", target)
    with pytest.raises(ValueError, match="separate"):
        builder.build(cfg, target, limit=1)
    monkeypatch.setattr(builder, "DEFAULT_PATH", target.with_name("another.sqlite3"))
    with pytest.raises(ValueError, match="1,373"):
        builder.build(cfg, target, full=True)
    floor = (5 << 30) + builder.MAX_BYTES
    monkeypatch.setattr(builder.shutil, "disk_usage", lambda _: SimpleNamespace(free=floor))
    with pytest.raises(OSError, match="Reserve"):
        builder.build(cfg, target, limit=1)
    assert not target.exists()
