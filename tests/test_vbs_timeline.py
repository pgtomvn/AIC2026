"""Offline chapter identity, source attribution, graph search and rank safety."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest

from scripts import build_vbs_graph as builder
from scripts.prepare_mvk_objects import _objects
from src.browser_api import GraphRequest, GraphService
from src.graph.vbs_timeline import TimelineGraph
from src.video_api import _overview

BATCH = "vbs-lhe"
VIDEO = "LHE01"


def _fixture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> NS:
    monkeypatch.setattr(builder, "_fingerprint", lambda: "fixed")
    folder = tmp_path / "embeddings" / BATCH / "fixed"
    folder.mkdir(parents=True)
    frames = [
        dict(
            batch_id=BATCH,
            video_id=VIDEO,
            keyframe_ordinal=i + 1,
            source_frame_idx=i * 20,
            timestamp_ms=i * 1000,
            source_sha256="f" * 64,
            shot_id=str(i),
        )
        for i in range(9)
    ]
    path = folder / f"{VIDEO}.json"
    path.write_text(
        json.dumps(
            dict(
                batch_id=BATCH,
                video_id=VIDEO,
                model_fingerprint="fixed",
                vector_dimension=768,
                frames=frames,
            )
        )
    )
    array = np.zeros((len(frames), 768), dtype=np.float32)
    array[::3, 0] = 1
    array[1::3, 1] = 1
    array[2::3, 1] = 1
    np.save(folder / f"{VIDEO}.npy", array)
    sql = tmp_path / "canonical.db"
    with closing(sqlite3.connect(sql)) as db, db:
        db.execute(
            "CREATE TABLE canonical_frames(batch_id,video_id,keyframe_ordinal,source_frame_idx,timestamp_ms,source_sha256,shot_id,index_ready)"
        )
        db.executemany(
            "INSERT INTO canonical_frames VALUES (?,?,?,?,?,?,?,1)",
            [tuple(f.values()) for f in frames],
        )
        db.execute(
            "CREATE TABLE canonical_text_segments(batch_id,video_id,start_ms,end_ms,text_nfc,kind,index_ready,segment_id)"
        )
        db.execute(
            "INSERT INTO canonical_text_segments VALUES (?,?,3050,3900,'Diving camera','asr',1,1)",
            (BATCH, VIDEO),
        )
    graph_root = tmp_path / "graphs"
    scope = NS(
        batch_id=BATCH,
        video_id=VIDEO,
        frames=[NS(**f) for f in frames],
        vectors=NS(manifest_sha256=hashlib.sha256(path.read_bytes()).hexdigest()),
    )
    context = NS(
        config={"graph": {"root": graph_root}},
        artifact_repository=NS(get_frame=lambda b, v, idx: scope.frames[idx // 20]),
        qa_image_resolver=NS(probe=lambda f: True),
    )
    return NS(
        root=graph_root,
        db=sql,
        scope=scope,
        ctx=context,
        path=path,
        run=lambda videos=None: builder.build(
            "lhe", tmp_path, videos, database=sql, graph_root=graph_root
        ),
    )


def test_medoid_chapters_fts_chain_and_incremental_updates(tmp_path, monkeypatch):
    f = _fixture(tmp_path, monkeypatch)
    first = f.run()
    assert (first["updated"], first["topics"], first["next_edges"], first["frames"]) == (1, 3, 2, 9)
    assert f.run([VIDEO])["reused"] == 1
    graph = TimelineGraph(f.root, BATCH)
    result = graph.search("díving", 5)
    assert [r["relation"] for r in result["edges"]] == ["NEXT", "NEXT"]
    hit = result["matches"][0]
    assert hit["timestamp_ms"] == 4000
    assert hit["transcript"] == "Diving camera"
    assert not graph.search("camera", 5, ["LHE02"])["matches"]
    assert not graph.search("camera OR 1", 5)["matches"]
    with closing(sqlite3.connect(f.db)) as db, db:
        db.execute("UPDATE canonical_text_segments SET text_nfc='Hiking trip'")
    assert f.run()["updated"] == 1
    assert not graph.search("diving", 3)["matches"]
    assert graph.search("trip", 2)["matches"]
    with pytest.raises(KeyError):
        graph.chain(hit["topic_id"], 1)
    f.path.write_text(f.path.read_text().replace('"source_frame_idx": 0', '"source_frame_idx": 1'))
    with pytest.raises(ValueError, match="Stale manifest"):
        f.run()
    assert graph.search("trip", 2)["matches"]


def test_locked_timeline_recovers_but_wrong_version_is_incompatible(tmp_path, monkeypatch):
    fixture = _fixture(tmp_path, monkeypatch)
    fixture.run()
    svc = GraphService(fixture.ctx)
    request = GraphRequest(query="camera")
    path = TimelineGraph(fixture.root, BATCH).path
    with closing(sqlite3.connect(path)) as db:
        db.execute("BEGIN EXCLUSIVE")
        busy = svc.search(request, (BATCH,), "topic")
        assert busy["fallback_reason"] == "graph_busy"
        assert busy["batch_statuses"][BATCH]["reason"] == "graph_busy"
        anchors = [dict(batch_id=BATCH, video_id=VIDEO, timestamp_ms=3510)]
        assert svc.timeline_context(anchors)["fallback_reason"] == "graph_busy"
        db.rollback()
        assert svc.search(request, (BATCH,), "topic")["hits"]
        db.execute("UPDATE header SET version=99")
        db.commit()
        incompatible = svc.search(request, (BATCH,), "topic")
        assert incompatible["fallback_reason"] == "graph_artifact_incompatible"
        assert svc.timeline_context(anchors)["fallback_reason"] == "graph_artifact_incompatible"


def test_context_does_not_mutate_ranking_and_stale_overview_falls_back(tmp_path, monkeypatch):
    f = _fixture(tmp_path, monkeypatch)
    f.run()
    data = _overview(f.ctx, f.scope)
    assert [r["timestamp_ms"] for r in data["samples"]] == [1000, 4000, 7000]
    assert [r["evidence_source"] for r in data["summary"]["chapters"]] == [
        "visual",
        "asr",
        "visual",
    ]
    assert str(tmp_path) not in str(data)
    service = GraphService(f.ctx)
    inputs = [dict(batch_id=BATCH, video_id=VIDEO, timestamp_ms=3510, rank=1)]
    before = json.dumps(inputs)
    mapping = service.timeline_context(inputs)
    assert before == json.dumps(inputs)
    assert mapping["context_only"] and len(mapping["edges"]) == 2
    center = mapping["nodes"][1]
    assert center["role"] == "anchor"
    assert center["id"] == service.topic_chain(BATCH, center["topic_id"], 1)[1]["id"]
    out = service.search(GraphRequest(query="camera"), (BATCH,), "topic")
    assert out["hits"][0]["graph_evidence"]["source"] == "asr"
    f.scope.vectors.manifest_sha256 = "new"
    assert "summary" not in _overview(f.ctx, f.scope)
    assert [r["timestamp_ms"] for r in _overview(f.ctx, f.scope)["samples"]] == [0, 4000, 8000]
    f.ctx.config["graph"]["enabled"] = False
    assert not service.timeline_context(inputs)["nodes"]


def test_object_ranking_requires_verified_relation_and_exact_frame(tmp_path):
    batch = "vbs-mvk1"
    graph = TimelineGraph(tmp_path, batch)
    frame = NS(keyframe_ordinal=2, source_frame_idx=3, timestamp_ms=50, shot_id="s")
    ctx = NS(
        config={"graph": {"root": tmp_path}}, artifact_repository=NS(get_frame=lambda *_: frame)
    )
    rows = [
        ("v", 2, 3, "Fish", 0.93, 0, 0, 0.4, 0.25),
        ("v", 2, 3, "Plant", 0.91, 0, 0.70, 0.4, 0.95),
    ]
    with closing(builder._open(graph.path, batch)) as db:
        builder._store(
            db,
            ("v", "sha", "fp", "", "", 1, 1, 2),
            [("v", 0, 0, 100, 2, 3, 50, "clipcap", "Reef fish")],
            rows,
        )
    svc = GraphService(ctx)

    def ranked(q):
        return svc.object_hits(q, (batch,), [], 10, 10)[0]

    assert ranked("fish left of plant")[0]["fraction"] == 1.0
    assert not ranked("fish right of plant")
    assert not ranked("fish behind plant")
    assert not ranked("fish")
    proof = svc.search(GraphRequest(query="reef"), (batch,), "topic")["hits"][0]["graph_evidence"]
    assert proof["source"] == "clipcap" and not proof["transcript"]
    frame.keyframe_ordinal = 4
    assert not ranked("fish left of plant")


def test_coincident_frames_share_chapter_and_endpoint_clamp_is_exact():
    frames = [(1, 5, 10, "a"), (2, 6, 10, "a"), (3, 7, 20, "a")]
    chapters = builder._chapters("v", frames, np.eye(3), [], {}, "", "")
    assert [(c[1], c[2], c[3]) for c in chapters] == [(0, 0, 15), (1, 15, 21)]
    payload = dict(
        source_frame_idx=7,
        timestamp_ms=31,
        detection_class_entities=["Fish"],
        detection_scores=[0.8],
        detection_boxes=[[0, 0, 1, 1]],
    )
    archive = NS(NameToInfo={"objects/v/003.json": 1}, read=lambda _: json.dumps(payload))
    assert len(builder._objects(archive, "v", frames, 21)) == 1
    with pytest.raises(ValueError):
        builder._objects(archive, "v", frames, 22)


def test_detector_filters_low_confidence_and_rejects_invalid_geometry():
    row = dict(
        detector="frcnn-oiv4",
        object_class_names=["Fish", "Plant"],
        object_scores=[0.1, 0.8],
        object_boxes_yxyx=[[0, 0, 0.5, 0.5], [0.5, 0.5, 0.8, 0.9]],
    )
    assert _objects(row, 2, 123)["detection_class_entities"] == ["Plant"]
    row["object_boxes_yxyx"][1][2] = 0
    with pytest.raises(ValueError):
        _objects(row, 2, 123)


@pytest.mark.parametrize("videos", [[], ["../outside"], ["a", "a"]])
def test_invalid_ids_cannot_implicitly_request_full(tmp_path, monkeypatch, videos):
    fixture = _fixture(tmp_path, monkeypatch)
    with pytest.raises(ValueError):
        fixture.run(videos)
    assert not fixture.root.exists()
