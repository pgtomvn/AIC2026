"""Offline tests for the session-bound single-video timeline and evidence routes."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.contracts import FrameRecord, QACandidateFrame
from src.ingest.frame_identity import candidate_identity
from src.retrieval.video_evidence import select_evidence
from src.video_api import register_video_routes

FRAMES = "/v1/qa/search/session/video/frames"
EVIDENCE = "/v1/qa/search/session/video/evidence"


def _setup(tmp_path: Path, batch: str = "vbs-v3c") -> NS:
    """Model a long clip whose two key scenes precede the injected frame."""
    ordinal = batch == "aic26-b2"
    video = "M08_V001" if ordinal else "17277"
    frames = [
        FrameRecord(
            batch_id=batch,
            video_id=video,
            keyframe_ordinal=i + 1,
            source_frame_idx=(i // 2 if ordinal else i) * 25,
            pts=(i // 2 if ordinal else i) * 1000,
            time_base="1/1000",
            timestamp_ms=(i // 2 if ordinal else i) * 1000,
            fps_num=25,
            fps_den=1,
            shot_id=f"shot{i}",
            sampling_reasons=("test",),
            image_uri=f"private/{i}.webp",
            video_uri="private/video",
            source_sha256="1" * 64,
            extractor_version="test",
        )
        for i in range(122)
    ]
    anchor = frames[109]
    candidate = QACandidateFrame(
        candidate_id=candidate_identity(anchor),
        retrieval_rank=1,
        retrieval_score=0,
        batch_id=batch,
        video_id=video,
        source_frame_idx=anchor.source_frame_idx,
        timestamp_ms=anchor.timestamp_ms,
        shot_id=anchor.shot_id,
        keyframe_ordinal=anchor.keyframe_ordinal if ordinal else None,
    )
    state = {
        "session_id": "session",
        "state_version": 3,
        "session_candidates": [candidate.to_dict()],
    }
    missing, unready, calls = set(), set(), []

    def probe(frame):
        if frame.keyframe_ordinal in missing:
            raise OSError(frame.image_uri)
        return object()

    def iterate(*, batch_id, video_id, index_ready_only=False):
        assert (batch_id, video_id) == (batch, video)
        return (f for f in frames if not index_ready_only or f.keyframe_ordinal not in unready)

    def text(*, batch_id, video_id, kind, index_ready_only):
        assert (batch_id, video_id, kind, index_ready_only) == (batch, video, "asr", True)
        segment = dict(video_id=video, kind="asr", start_ms=33_000, end_ms=34_000)
        return [
            NS(batch_id=batch, **segment, text_nfc="Xin chào"),
            NS(batch_id="other", **segment, text_nfc="private"),
        ]

    def encode(questions):
        calls.append(questions)
        return np.array([[1.0, 0.0] if q == "question" else [0.0, 1.0] for q in questions])

    repository = NS(iter_text_segments=text)
    setattr(repository, "iter_ordinal_frames" if ordinal else "iter_frames", iterate)
    encoder = NS(fingerprint="fp", local_files_only=True, encode_text=encode)
    config = {
        "data": {"vbs_data_root": str(tmp_path), "embeddings": str(tmp_path / "embeddings")},
        "models": {"visual": {"embedding_dim": 2}},
    }
    context = NS(
        artifact_repository=repository,
        qa_pipeline=NS(get_search=lambda s: state if s == "session" else None),
        pipeline=NS(dense_channels=[NS(name="visual", encoder=encoder)]),
        qa_image_resolver=NS(probe=probe),
        config=config,
        selected_batch_id=batch,
        ledger=NS(is_batch_active=lambda b: b == batch),
    )
    path = tmp_path / "embeddings" / batch / "fp"
    path.mkdir(parents=True)
    meta = path / f"{video}.json"
    meta.write_text(
        json.dumps(
            {
                "batch_id": batch,
                "video_id": video,
                "model_fingerprint": "fp",
                "vector_dimension": 2,
                "frames": [f.to_dict() for f in reversed(frames)],
            }
        ),
        encoding="utf-8",
    )
    vectors = np.tile([0.0, 1.0], (len(frames), 1)).astype(np.float16)
    vectors[55] = vectors[109] = [1, 0]
    vectors[33] = [5, 1]
    matrix = path / f"{video}.npy"
    np.save(matrix, vectors[::-1])
    app = FastAPI()
    register_video_routes(
        app,
        context,
        validate_batches=lambda ctx, b: b,
        can_transfer=lambda b, v: (b, v) == ("vbs-v3c", "17277"),
    )
    client = TestClient(app)
    params = {"candidate_id": candidate.candidate_id}
    first = client.get(FRAMES, params=params)
    assert first.status_code == 200, first.text
    body = {**params, "question": "question", "snapshot_id": first.json()["snapshot_id"]}
    return NS(
        client=client,
        params=params,
        context=context,
        first=first.json(),
        body=body,
        state=state,
        matrix=matrix,
        meta=meta,
        missing=missing,
        unready=unready,
        calls=calls,
        frames=frames,
    )


@pytest.fixture
def clip(tmp_path: Path) -> NS:
    return _setup(tmp_path)


def test_overview_bound_to_frozen_video_no_inference(clip):
    path = FRAMES.replace("/frames", "/overview")
    res = clip.client.get(path, params=clip.params)
    assert res.status_code == 200
    assert "private" not in res.text and not clip.calls
    assert res.json()["highlights"] == [{"start_ms": 33_000, "text": "Xin chào"}]
    assert [r["timestamp_ms"] for r in res.json()["samples"]] == [0, 61_000, 121_000]
    assert clip.client.get(path, params={"candidate_id": "other"}).status_code == 404
    clip.missing.add(62)
    clip.context.artifact_repository.iter_text_segments = None
    res = clip.client.get(path, params=clip.params).json()
    assert [r["timestamp_ms"] for r in res["samples"]] == [0, 121_000]
    assert res["highlights"] == []


def test_overview_limits_speech_deduplicates_and_sorts(clip):
    def lines(**kwargs):
        for i in (4, 0, 2, 3, 1, 0):
            yield NS(batch_id="vbs-v3c", video_id="17277", kind="asr", start_ms=i,
                     text_nfc=f"{i} " + "word " * 60)

    clip.context.artifact_repository.iter_text_segments = lines
    data = clip.client.get(FRAMES.replace("/frames", "/overview"), params=clip.params).json()
    assert [r["start_ms"] for r in data["highlights"]] == [0, 1, 3]
    assert all(len(r["text"]) <= 180 for r in data["highlights"])


def test_page_from_anchor_traverse_entire_timeline_and_jump(clip):
    page = clip.first
    assert (page["offset"], page["anchor_index"], page["total"]) == (96, 109, 122)
    assert (page["first_ms"], page["last_ms"]) == (0, 121_000)
    assert page["search_supported"] and page["transfer_enabled"]
    offset, rows = 0, []
    while offset is not None:
        res = clip.client.get(
            FRAMES, params={**clip.params, "offset": offset, "snapshot_id": page["snapshot_id"]}
        )
        assert res.status_code == 200 and "private" not in res.text
        rows.extend(res.json()["frames"])
        offset = res.json()["next_offset"]
    assert [r["index"] for r in rows] == list(range(122))
    assert [r["asr"] for r in rows[32:35]] == ["", "Xin chào", ""]
    assert rows[33]["thumbnail_url"] == "/v1/frames/vbs-v3c/17277/825/image"
    for at, expected in [(0, 0), (33_500, 33), (33_501, 34), (999_999, 121)]:
        jump = clip.client.get(FRAMES, params={**clip.params, "at_ms": at}).json()
        assert jump["nearest_index"] == expected and jump["delta_ms"] == expected * 1000 - at
        assert expected in [r["index"] for r in jump["frames"]]
    for extra in (
        {"limit": 65},
        {"limit": 0},
        {"offset": 122},
        {"offset": 0, "at_ms": 0},
        {"offset": -1},
    ):
        assert clip.client.get(FRAMES, params={**clip.params, **extra}).status_code == 422
    assert not clip.calls


def test_search_is_exact_scoped_stable_and_chronological(clip):
    for budget in (6, 10, 16):
        response = clip.client.post(EVIDENCE, json={**clip.body, "budget": budget})
        assert response.status_code == 200 and "private" not in response.text
        data = response.json()
        assert data["inspected"] == data["viewable"] == 122
        assert [f["keyframe_ordinal"] for f in data["ranked"][:4]] == [56, 34, 1, 2]
        assert len(data["ranked"]) == 50 and data["ranked"][1]["asr"] == "Xin chào"
        chosen = [f["keyframe_ordinal"] for f in data["selected"]]
        assert chosen == sorted(set(chosen)) and len(chosen) == budget
        assert {56, 34, 110} <= set(chosen)
        if budget >= 10:
            assert {33, 35, 55, 57} <= set(chosen)
    alt = clip.client.post(EVIDENCE, json={**clip.body, "alternate": " translation "}).json()
    assert [f["keyframe_ordinal"] for f in alt["ranked"][:3]] == [56, 1, 34]
    assert clip.calls[-1] == ["question", "translation"]


def test_deleted_images_and_partial_vectors(clip):
    clip.missing.add(56)
    clip.unready.add(34)
    data = clip.client.post(EVIDENCE, json=clip.body).json()
    assert data["inspected"] == 120 and data["viewable"] == 121
    assert data["ranked"][0]["keyframe_ordinal"] == 1
    assert 56 not in [f["keyframe_ordinal"] for f in data["selected"]]
    clip.missing.add(110)
    assert clip.client.post(EVIDENCE, json=clip.body).status_code == 409
    clip.context.artifact_repository.iter_text_segments = None
    page = clip.client.get(FRAMES, params=clip.params).json()
    assert not page["frames"][13]["available"] and page["frames"][13]["asr_unavailable"]


def test_ordinal_identity_preserves_distinct_frames_with_equal_pts(tmp_path):
    case = _setup(tmp_path, "aic26-b2")
    a, b = case.first["frames"][12:14]
    assert case.first["anchor_index"] == 109 and not case.first["transfer_enabled"]
    assert a["source_frame_idx"] == b["source_frame_idx"] and a["timestamp_ms"] == b["timestamp_ms"]
    assert b["thumbnail_url"] == "/v1/keyframes/aic26-b2/M08_V001/110/image"
    assert a["thumbnail_url"] != b["thumbnail_url"]
    assert case.client.post(EVIDENCE, json=case.body).json()["inspected"] == 122


def test_expired_wrong_batch_outside_session_and_stale_source(clip):
    assert clip.client.get(FRAMES.replace("session", "gone"), params=clip.params).status_code == 404
    assert clip.client.get(FRAMES, params={"candidate_id": "other:17277:2725"}).status_code == 404
    clip.context.ledger.is_batch_active = lambda b: False
    assert clip.client.get(FRAMES, params=clip.params).status_code == 404
    clip.context.ledger.is_batch_active = lambda b: True
    clip.state["state_version"] = 2
    assert clip.client.get(FRAMES, params=clip.params).status_code == 409
    clip.state["state_version"] = 3
    clip.frames[0] = replace(clip.frames[0], timestamp_ms=1)
    assert clip.client.post(EVIDENCE, json=clip.body).status_code == 409
    clip.frames[0] = replace(clip.frames[0], batch_id="other")
    assert clip.client.get(FRAMES, params=clip.params).status_code == 409
    assert not clip.calls


def test_absent_vectors_do_not_break_browsing_or_invoke_model(clip):
    clip.context.pipeline = None
    page = clip.client.get(FRAMES, params=clip.params).json()
    assert not page["search_supported"] and page["total"] == 122
    assert clip.client.post(EVIDENCE, json=clip.body).status_code == 409
    response = clip.client.post(EVIDENCE, json={**clip.body, "snapshot_id": page["snapshot_id"]})
    assert response.status_code == 503 and not clip.calls


@pytest.mark.parametrize("bad", ["identity", "duplicate", "zero", "truncated"])
def test_reject_corrupt_matrix_without_ranking(clip, bad):
    if bad in ("identity", "duplicate"):
        metadata = json.loads(clip.meta.read_bytes())
        if bad == "identity":
            metadata["frames"][0]["video_id"] = "wrong"
        else:
            metadata["frames"][0] = metadata["frames"][1]
        clip.meta.write_text(json.dumps(metadata), encoding="utf-8")
    elif bad == "zero":
        np.save(clip.matrix, np.zeros((122, 2)))
    else:
        clip.matrix.write_bytes(b"private")
    assert clip.client.post(EVIDENCE, json=clip.body).status_code == 409
    snapshot = clip.client.get(FRAMES, params=clip.params).json()["snapshot_id"]
    res = clip.client.post(EVIDENCE, json={**clip.body, "snapshot_id": snapshot})
    assert res.status_code == 503 and "private" not in res.text
    assert not clip.calls


def test_no_client_supplied_paths_scope_model_or_unbounded_budget(clip):
    for invalid in (
        {"path": "x"},
        {"batch_id": "other"},
        {"model": "external"},
        {"budget": 99},
        {"question": " "},
    ):
        assert clip.client.post(EVIDENCE, json={**clip.body, **invalid}).status_code == 422
    assert not clip.calls


def test_neighbor_expansion_respects_time_and_ordinal_gaps(clip):
    frames = clip.frames
    frames[6] = replace(frames[6], timestamp_ms=20_000)
    frames[4] = replace(frames[4], keyframe_ordinal=1)
    assert select_evidence(frames, 0, [5], set(range(7)), 6) == [0, 5]
