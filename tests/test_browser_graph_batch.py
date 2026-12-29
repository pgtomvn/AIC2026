"""Canonical identity and fallback invariants for browser Graph result pages."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from src.browser_api import GraphRequest, GraphService


def _match(rank, source, **extra):
    return {
        "video_id": "v",
        "source_frame_idx": source,
        "rank": rank,
        "keyframe_ordinal": 2,
        "timestamp_ms": 1000,
        "score": 1.0,
        "evidence": {"label": str(rank)},
        **extra,
    }


def _frame(batch, video, source):
    return SimpleNamespace(
        batch_id=batch,
        video_id=video,
        source_frame_idx=source,
        shot_id=batch,
        keyframe_ordinal=2,
        timestamp_ms=1000,
    )


def _service(repository):
    return GraphService(SimpleNamespace(config={}, artifact_repository=repository))


def test_unified_object_search_batches_only_full_matches_and_rechecks_each_reference(monkeypatch):
    batch = "vbs-mvk1"
    rows = [
        _match(1, 9),
        _match(2, 9, keyframe_ordinal=1),
        _match(3, 9, timestamp_ms=999),
        _match(4, 8),
        _match(5, 7, score=0.5),
        _match(6, 6),
        _match(7, 9),
    ]
    query = SimpleNamespace(nodes=[1, 2], edges=[1], unverified=(), to_dict=lambda _: {})
    graph = SimpleNamespace(classes=[], parse=lambda _: query, search=Mock(return_value=rows))
    get_frames = Mock(return_value={("v", n): _frame(batch, "v", n) for n in [6, 9]})
    svc = _service(SimpleNamespace(get_frames=get_frames))
    monkeypatch.setattr(svc, "_load", lambda *_: graph)
    prior = [dict(batch_id=batch, video_id="v", source_frame_idx=9)]
    hits, _ = svc.object_hits("fish left of fish", (batch,), prior, 50, 600)
    graph.search.assert_called_once_with(query, limit=50, prior={("v", 9): 1.0}, max_candidates=600)
    get_frames.assert_called_once_with(batch, [("v", i) for i in [9, 9, 9, 8, 6, 9]])
    assert [h["source_frame_idx"] for h in hits] == [9, 6, 9]
    assert [h["graph_evidence"]["label"] for h in hits] == ["1", "6", "7"]
    assert [h["fraction"] for h in hits] == [1.0] * 3
    get_frames.return_value = {}
    assert not svc.object_hits("fish left of fish", (batch,), prior, 50, 600)[0]
    assert get_frames.call_count == 2


def test_standalone_keeps_partial_graph_evidence_and_exact_batch_scopes(monkeypatch):
    rows = [_match(1, 9), _match(2, 9, score=0.5, video_id="other")]
    graph = SimpleNamespace(search_with_evidence=Mock(return_value={"matches": rows}))

    def bulk(batch, keys):
        return {(v, i): _frame(batch, v, i) for v, i in reversed(keys)}

    repo = SimpleNamespace(get_frames=Mock(side_effect=bulk))
    svc = _service(repo)
    monkeypatch.setattr(svc, "_load", lambda *_: graph)
    req = GraphRequest(query="fish", mode="object", video_ids=["v", "other"])
    batches = ("vbs-mvk1", "vbs-mvk2")
    result = svc.search(req, batches, "object")
    assert [c.args[0] for c in repo.get_frames.call_args_list] == list(batches)
    assert all(
        c.kwargs["video_ids"] == req.video_ids for c in graph.search_with_evidence.call_args_list
    )
    assert [(h["shot_id"], h["video_id"], h["fused_score"]) for h in result["hits"]] == [
        (b, v, score) for v, score in [("v", 1.0), ("other", 0.5)] for b in batches
    ]
    assert [h["rank"] for h in result["hits"]] == [1, 2, 3, 4]


@pytest.mark.parametrize("bad", [True, -1, None, 1.0])
def test_invalid_source_rejected_before_bulk_lookup(monkeypatch, bad):
    repo = SimpleNamespace(get_frames=Mock())
    graph = SimpleNamespace(
        search_with_evidence=lambda *a, **kw: {"matches": [_match(1, 0), _match(2, bad)]}
    )
    svc = _service(repo)
    monkeypatch.setattr(svc, "_load", lambda *_: graph)
    result = svc.search(GraphRequest(query="fish"), ("vbs-mvk1",), "object")
    assert result["fallback_reason"] == "graph_artifact_incompatible"
    assert not result["hits"]
    repo.get_frames.assert_not_called()


@pytest.mark.parametrize(
    ("count", "bulk"), [(0, False), (1, False), (2, True), (100, True), (101, False)]
)
def test_page_bounds_and_repository_without_bulk_getter(count, bulk):
    rows = [_match(i + 1, i) for i in range(count)]
    repo = SimpleNamespace(
        get_frame=Mock(side_effect=_frame),
        get_frames=Mock(side_effect=lambda b, keys: {(v, i): _frame(b, v, i) for v, i in keys}),
    )
    actual = _service(repo)._hits("vbs-v3c", iter(rows), "topic")
    expected = _service(SimpleNamespace(get_frame=_frame))._hits("vbs-v3c", rows, "topic")
    assert actual == expected and len(actual) == count
    assert repo.get_frames.call_count == int(bulk)
    assert repo.get_frame.call_count == (0 if bulk else count)


def test_b02_keeps_ordinal_resolution_and_stale_source_check():
    repo = SimpleNamespace(
        get_ordinal_frame=Mock(return_value=_frame("aic26-b2", "v", 9)), get_frames=Mock()
    )
    svc = _service(repo)
    rows = [_match(1, 9), _match(2, 8)]
    with pytest.raises(ValueError, match="source coordinate"):
        svc._hits("aic26-b2", rows, "topic")
    assert [call.args for call in repo.get_ordinal_frame.call_args_list] == [
        ("aic26-b2", "v", 2)
    ] * 2
    repo.get_frames.assert_not_called()


def test_topic_matches_interleave_by_local_rank_across_score_scales(monkeypatch):
    svc = _service(SimpleNamespace(get_frame=_frame))
    encoder = SimpleNamespace(fingerprint="e", encode_text=lambda _: [[1]])
    monkeypatch.setattr(svc, "_encoder", lambda: encoder)

    def load(batch, mode):
        scores = {"z": [0.2, 0.1], "a": [10, 9, 8], "b": [1]}[batch]
        rows = [_match(i, i, score=s) for i, s in enumerate(scores, 1)]
        return SimpleNamespace(encoder_fingerprint="e", search=lambda *_, **kw: {"matches": rows})

    monkeypatch.setattr(svc, "_load", load)
    req = GraphRequest(query="boat", mode="topic", top_k=5)
    hits = svc.search(req, ("z", "a", "b"), "topic")["hits"]
    assert [(h["batch_id"], h["channel_ranks"]["graph_topic"]) for h in hits] == [
        ("z", 1), ("a", 1), ("b", 1), ("z", 2), ("a", 2)
    ]
    assert [h["rank"] for h in hits] == [1, 2, 3, 4, 5]
    assert [h["fused_score"] for h in hits] == [0.2, 10, 1, 0.1, 9]


def test_topic_search_releases_shared_cache_lock_before_inference(monkeypatch):
    import threading
    from concurrent.futures import ThreadPoolExecutor

    svc = _service(SimpleNamespace(get_frame=_frame))
    entered, release = threading.Event(), threading.Event()

    def encode(_):
        entered.set()
        release.wait(3)
        return [[1]]

    graph = SimpleNamespace(encoder_fingerprint="e", search=lambda *_, **kw: {"matches": []})
    monkeypatch.setattr(svc, "_load", lambda *_: graph)
    monkeypatch.setattr(svc, "_encoder", lambda: SimpleNamespace(fingerprint="e", encode_text=encode))
    with ThreadPoolExecutor(max_workers=1) as pool:
        task = pool.submit(svc.search, GraphRequest(query="boat"), ("a",), "topic")
        try:
            assert entered.wait(2)
            assert svc._lock.acquire(blocking=False)
            svc._lock.release()
        finally:
            release.set()
        assert task.result()["hits"] == []
