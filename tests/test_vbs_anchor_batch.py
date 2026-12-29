"""VBS text anchors must preserve the scalar frame and each independent segment."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import pytest

from src.contracts import FrameRecord
from src.ingest.artifacts import ArtifactRepository
from src.retrieval.frame_resolution import BatchedFrameResolver
from src.retrieval.textual_kis import TextualKISPipeline

VBS = "vbs-v3c"


@pytest.fixture
def repo(tmp_path):
    db = ArtifactRepository(tmp_path / "anchors.sqlite3")
    db.initialize()
    frame = FrameRecord(
        batch_id=VBS, video_id="v", keyframe_ordinal=1, source_frame_idx=0,
        pts=0, time_base="1/25", timestamp_ms=0, fps_num=25, fps_den=1,
        shot_id="s1", sampling_reasons=("reference",),
        image_uri="zip://frames.zip!/v/001.jpg", video_uri="zip://videos.zip!/v.mp4",
        source_sha256="0" * 64, extractor_version="reference-v1",
    )
    db.upsert_frames([
        frame, replace(frame, keyframe_ordinal=2, source_frame_idx=25, pts=25, timestamp_ms=1000),
        replace(frame, keyframe_ordinal=3, source_frame_idx=26, pts=26, timestamp_ms=1000),
        replace(frame, batch_id="vbs-mvk2", source_frame_idx=200, timestamp_ms=800),
    ])
    return db


def segment(t, frame=None, batch=VBS, video="v", text="clue"):
    return {"score": 0.75, "payload": {
        "batch_id": batch, "video_id": video, "source_frame_idx": frame, "kind": "asr",
        "start_ms": t, "end_ms": t+1, "text": text,
    }}


def test_grouped_midpoints_are_bounded_and_preserve_ties(repo):
    assert repo.nearest_frames(VBS, []) == {}
    result = repo.nearest_frames(VBS, [("v", 500), ("v", 501), ("v", 501), ("missing", 0)])
    assert {k: v.source_frame_idx for k, v in result.items()} == {("v", 500): 0, ("v", 501): 25}
    assert len(repo.nearest_frames(VBS, [("v", i) for i in range(100)] + [("v", 0)])) == 100
    with pytest.raises(ValueError):
        repo.nearest_frames(VBS, [("v", i) for i in range(101)])
    for invalid in (True, -1, "0"):
        with pytest.raises((ValueError, TypeError)):
            repo.nearest_frames(VBS, [("v", invalid)])


def test_vbs_auto_mode_preserves_metadata_and_fallback_without_affecting_aic(repo):
    calls = []

    def legacy(row):
        calls.append(row)
        return row

    resolver = BatchedFrameResolver(repo, scalar_fallback=legacy, vbs_batch_anchors=True)
    resolver.set_request_mode("automatic")
    resolver.begin_request()
    pipeline = TextualKISPipeline(frame_resolver=resolver)
    direct = segment(1000, 0)
    direct["payload"]["start_ms"] = "unused"
    rows = [direct, segment(501, 999), segment(500), segment(500, text="again"),
            segment(0, batch="vbs-mvk2"), segment(0, batch="aic25-b1-reference")]
    output = pipeline._resolve_results(rows)
    assert calls == rows[-1:]
    assert [r["payload"]["source_frame_idx"] for r in output[:-1]] == [0, 25, 0, 0, 200]
    for raw, mapped in zip(rows, output, strict=True):
        assert mapped["payload"]["text"] == raw["payload"]["text"]
        assert raw["score"] == mapped["score"]
    assert rows[1]["payload"]["source_frame_idx"] == 999
    resolver.vbs_batch_anchors = False
    resolver.begin_request()
    assert resolver(rows[0]) is rows[0]
    assert calls[-1] == rows[0]


def test_grouped_missing_anchor_cache_expires_between_requests_and_threads(repo, monkeypatch):
    calls = []
    original = repo.nearest_frames

    def read(batch, anchors):
        calls.append(len(anchors))
        return original(batch, anchors)

    monkeypatch.setattr(repo, "nearest_frames", read)
    resolver = BatchedFrameResolver(repo, vbs_batch_anchors=True)
    rows = [segment(i) for i in range(201)] + [segment(0, video="x")] * 3
    resolver.prefetch(rows)
    assert calls == [100, 100, 2]
    assert resolver(rows[-1]) is None
    resolver.prefetch(rows)
    assert calls == [100, 100, 2]
    with ThreadPoolExecutor(1) as pool:
        assert pool.submit(resolver, rows[-1]).result() is None
    resolver.begin_request()
    assert resolver(rows[-1]) is None
    assert calls == [100, 100, 2, 1, 1]


def test_minimal_store_keeps_scalar_nearest_fallback():
    class Minimal:
        def nearest_frame(self, batch, video, midpoint):
            assert (batch, video, midpoint) == (VBS, "v", 7)
            return None

    resolver = BatchedFrameResolver(Minimal(), vbs_batch_anchors=True)
    resolver.prefetch([segment(7)])
    assert resolver(segment(7)) is None
