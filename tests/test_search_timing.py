"""Offline browser search timings. No models, services or user data."""

import asyncio
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from src import browser_api, search_timing
from src.browser_api import install_browser_routes
from src.graph.fusion import fuse
from src.retrieval.frame_resolution import BatchedFrameResolver
from src.retrieval.textual_kis import DenseChannel, TextualKISPipeline

_PATH = "/v1/search"


def _app(search, refine=None):
    app = FastAPI()
    context = SimpleNamespace(config={"graph": {"enabled": False}})
    install_browser_routes(
        app,
        context,
        search=search,
        refine=refine,
        public_hits=lambda hits: hits,
        validate_batches=lambda _, b: b or ("vbs-v3c",),
    )
    return app


def _timings(response):
    assert response.status_code == 200
    values = {}
    for item in response.headers["Server-Timing"].split(", "):
        name, duration = item.split(";dur=")
        assert re.fullmatch(r"[0-9]+\.[0-9]{2}", duration)
        assert name not in values
        values[name] = float(duration)
    return values


def test_pipeline_reports_steps_without_altering_ids_scores_ranks_or_json():
    def search_vectors(vector, *, top_k, filters):
        assert filters == {"batch_id": ["vbs-v3c"]}
        return [
            {
                "payload": dict(
                    batch_id="vbs-v3c",
                    video_id=f"private-video-{i}",
                    source_frame_idx=i * 10,
                    keyframe_ordinal=i,
                    timestamp_ms=i * 1000,
                ),
                "score": 1 / i,
            }
            for i in [1, 2, 3]
        ]

    pipeline = TextualKISPipeline(
        clip_encoder=SimpleNamespace(encode_text=lambda _: np.array([1.0, 0.0])),
        vector_store=SimpleNamespace(search=search_vectors, is_available=lambda _: True),
    )
    query = "fish left of fish"
    body = dict(original_text=query, batch_filters=["vbs-v3c"], limit=2)
    expected = fuse(pipeline.search(body, limit=2), [], [], limit=2)
    assert len(expected) == 2
    app = _app(lambda payload: {"hits": pipeline.search(payload, limit=payload["limit"])})
    response = TestClient(app).post(
        _PATH,
        json=dict(
            query=query, query_id="private-query-id", batch_filters=body["batch_filters"], top_k=2
        ),
    )
    values = _timings(response)
    assert set(values) == {
        "total",
        "kis",
        "graph_topic",
        "graph_wait",
        "graph_object",
        "graph_context",
        "merge",
        "encode",
        "prepare",
        "temporal",
        "verify",  # Relation triggers the verification stage even with no verifier loaded.
        "qdrant",
        "fusion",
        "diversify",
    }
    assert values["total"] >= values["kis"] >= values["encode"]
    assert values["total"] >= values["graph_topic"]
    payload = response.json()
    assert set(payload) == {"query_id", "hits", "graph", "evidence", "latency_ms"}
    assert payload["query_id"] == "private-query-id"
    assert payload["hits"] == expected
    assert payload["evidence"] == dict(
        topic_matches=0, object_matches=0, conventional=2, conventional_available=True,
        unavailable_channels=[],
    )


@pytest.mark.parametrize(("join_ms", "wait_ms"), [(5, 7.0), (20, 0.0)])
def test_topic_only_counts_unfinished_tail_on_critical_path(monkeypatch, join_ms, wait_ms):
    state = threading.local()

    def clock():
        if getattr(state, "kis", False):
            return join_ms * 1_000_000
        # On the separate worker, topic evaluation spans [2, 12] ms.
        timestamp = 12 if getattr(state, "started", False) else 2
        state.started = True
        return timestamp * 1_000_000

    def search(_):
        state.kis = True
        return {"hits": []}

    app = _app(search)
    monkeypatch.setattr(
        browser_api, "time", SimpleNamespace(monotonic=time.monotonic, perf_counter_ns=clock)
    )
    monkeypatch.setattr(
        app.state.graph_service,
        "search",
        lambda *_: dict(
            hits=[dict(video_id="v", source_frame_idx=1, graph_evidence={})],
            graph={"nodes": []},
            fallback_reason=None,
        ),
    )
    values = _timings(TestClient(app).post(_PATH, json={"query": "quiet river"}))
    assert values["graph_topic"] == 10.0
    assert values["graph_wait"] == wait_ms
    assert "graph_context" not in values
    assert "encode" not in values


def test_failed_refinement_and_search_accumulate_only_their_actual_work(monkeypatch):
    now = 0

    def lookup(delay, fail):
        nonlocal now
        now += delay
        if fail:
            raise HTTPException(status_code=409, detail="private")
        return {"hits": []}

    monkeypatch.setattr(search_timing, "perf_counter_ns", lambda: now)
    app = _app(
        lambda _: search_timing.timed("qdrant", lookup, 3_250_000, False),
        refine=lambda _: search_timing.timed("qdrant", lookup, 5_250_000, True),
    )
    response = TestClient(app).post(
        _PATH, json={"query": "quiet river", "reference_frame": {"frame": 1}}
    )
    values = _timings(response)
    assert values["qdrant"] == values["kis"] == values["total"] == 8.50
    assert "encode" not in values


def test_overlapping_requests_do_not_share_metrics_or_allow_arbitrary_header_names():
    ready = threading.Barrier(2, timeout=10)

    def search(payload):
        step = "qdrant" if payload["query_id"] == "first" else "encode"
        search_timing.record_duration(step, 1_000_000)
        search_timing.record_duration("private;dur=99\r\nother: secret", 10)
        ready.wait()
        return {"hits": []}

    app = _app(search)

    def fetch(key):
        result = TestClient(app).post(_PATH, json={"query": "quiet river", "query_id": key})
        assert "private" not in result.headers["server-timing"]
        return _timings(result)

    with ThreadPoolExecutor(max_workers=2) as pool:
        left, right = pool.map(fetch, ["first", "second"])
    assert left["qdrant"] == right["encode"] == 1.0
    assert "encode" not in left and "qdrant" not in right


def test_header_is_scoped_to_successful_unified_search():
    def search(_):
        raise HTTPException(status_code=503, detail="channel_unavailable")

    app = _app(search)

    @app.post("/v1/kis/search")
    def legacy():
        return {"hits": []}

    client = TestClient(app)
    for response, status in [
        (client.post(_PATH, json={"query": "quiet river"}), 503),
        (client.post(_PATH, json={"query": " "}), 422),
        (client.get(_PATH), 405),
        (client.post("/v1/kis/search"), 200),
    ]:
        assert response.status_code == status
        assert "server-timing" not in response.headers


def test_dense_timings_include_coverage_and_shadow_rescue_without_double_counting(monkeypatch):
    now = 0

    def advance(ms, value):
        nonlocal now
        now += ms * 1_000_000
        return value

    monkeypatch.setattr(search_timing, "perf_counter_ns", lambda: now)
    encoder = SimpleNamespace(
        encode_text_with_diagnostics=lambda _: advance(2, (np.array([1.0, 0.0]), None))
    )
    row = {"payload": {"batch_id": "vbs-v3c", "video_id": "v", "source_frame_idx": 5}, "score": 0.9}
    store = SimpleNamespace(
        is_available=lambda _: advance(3, True),
        count=lambda _: advance(5, 10),
        search=lambda vector, top_k, filters: advance(7 if top_k == 300 else 11, [row]),
        search_grouped=lambda vector, **kw: advance(13, [row]),
    )
    pipeline = TextualKISPipeline(
        dense_channels=[
            DenseChannel("visual", encoder, store, require_complete=True, expected_count=10)
        ],
        candidate_rescue={"mode": "shadow"},
    )
    app = _app(lambda payload: {"hits": pipeline.search(payload)})
    response = TestClient(app).post(_PATH, json={"query": "blue ocean"})
    values = _timings(response)
    assert values["encode"] == 2
    assert values["qdrant"] == 3 + 5 + 7 + 11 + 13
    assert values["kis"] == 41
    assert len(response.json()["hits"]) == 1


def test_lexical_sqlite_and_refinement_measure_separate_calls_not_cache_hits(monkeypatch):
    now = 0

    def advance(ms, value):
        nonlocal now
        now += ms * 1_000_000
        return value

    monkeypatch.setattr(search_timing, "perf_counter_ns", lambda: now)
    frame = dict(
        batch_id="vbs-v3c", video_id="v", source_frame_idx=4, timestamp_ms=1000, keyframe_ordinal=1
    )
    sample = dict(id="ocr:one", score=0.7, payload={**frame, "kind": "ocr", "text": "ocean"})
    store = SimpleNamespace(
        is_available=lambda _: advance(2, True),
        search_many=lambda requests, **kw: advance(3, [[sample, sample] for _ in requests]),
    )
    repository = SimpleNamespace(
        get_frames=lambda *_: advance(5, {}),
        nearest_frame=lambda *_: advance(7, SimpleNamespace(to_dict=lambda: frame)),
    )
    pipeline = TextualKISPipeline(
        text_store=store,
        frame_resolver=BatchedFrameResolver(repository),
        raw_refiner=lambda plan, hits: advance(11, hits),
        advanced_reranker=lambda processing, hits: advance(13, hits),
    )
    monkeypatch.setattr(pipeline, "_verification_requested", lambda _: True)
    app = _app(lambda payload: {"hits": pipeline.search(payload)})
    response = TestClient(app).post(_PATH, json={"query": "blue ocean"})
    values = _timings(response)
    assert values["lexical"] == 2 + 3
    assert values["sqlite"] == 5 + 7
    assert values["verify"] == 13
    assert values["raw_refine"] == 11
    assert values["kis"] == 41
    assert len(response.json()["hits"]) == 1


def test_scope_is_reset_if_response_is_cancelled():
    async def cancelled(*_):
        assert search_timing._active.get() is not None
        raise asyncio.CancelledError

    async def check():
        middleware = search_timing.SearchTimingMiddleware(cancelled)
        with pytest.raises(asyncio.CancelledError):
            await middleware(dict(type="http", method="POST", path=_PATH), None, None)
        assert search_timing._active.get() is None

    asyncio.run(check())
