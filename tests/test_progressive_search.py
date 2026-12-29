"""Offline, deterministic verification of early frames and the final browser response."""

from __future__ import annotations

import asyncio
import json
import threading
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from src.api import _public_hits
from src.browser_api import install_browser_routes
from src.indexing.vector_store import BatchVectorStore
from src.progressive_search import search_events
from src.retrieval.preview import frame_observer

ROUTE = "/v1/search/progressive"
V3C, MVK = "vbs-v3c", "vbs-mvk1"
QUERY = {"query_id": "same", "query": "blue boat"}


def _point(batch=V3C, video="12345", index=9):
    identity = f"{batch}:{video}:{index}"
    p = dict(
        batch_id=batch,
        video_id=video,
        source_frame_idx=index,
        keyframe_ordinal=1,
        timestamp_ms=1000,
        external_id=identity,
        image_uri="private",
    )
    return dict(id=identity, payload=p, score=0.36)


def _client(search, scope=(V3C, MVK)):
    def resolve(_, values):
        if not set(values).issubset(scope):
            raise ValueError("unknown")
        return values or scope

    app = FastAPI()
    ctx = SimpleNamespace(config={}, pipeline=SimpleNamespace(dense_channels=[]))
    install_browser_routes(
        app, ctx, search=search, validate_batches=resolve, public_hits=_public_hits
    )
    service = app.state.graph_service
    service.search = lambda *a: {"fallback_reason": "empty"}
    service.timeline_context = lambda hits: {"nodes": [], "edges": []}
    service.object_hits = lambda *a, **kw: ([], {})
    return TestClient(app)


def _events(client, **args):
    response = client.post(ROUTE, json={**QUERY, **args})
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("application/x-ndjson")
    assert response.headers["cache-control"] == "no-store"
    return [json.loads(line) for line in response.iter_lines()]


@pytest.mark.parametrize("parallel", [False, True])
def test_one_search_per_batch_and_stable_final(monkeypatch, parallel):
    monkeypatch.setenv("AIC_VBS_QDRANT_WORKERS", "2" if parallel else "1")
    reads = []

    def query_points(**kwargs):
        name = kwargs["collection_name"]
        reads.append(name)
        point = _point(name[7:])
        return SimpleNamespace(points=[SimpleNamespace(**point)])

    store = BatchVectorStore(
        url="http://127.0.0.1:6343",
        collection_template="frames_{batch}",
        vbs_scope=True,
        vector_size=2,
    )
    store._client = SimpleNamespace(collection_exists=lambda **kw: True, query_points=query_points)

    def search(body):
        hits = store.search(np.asarray([1.0, 0.0]), filters={"batch_id": [V3C, MVK]})
        return {"hits": _public_hits([h["payload"] for h in hits])}

    with _client(search) as c:
        assert c.get("/assets/early-frames.js").status_code == 200
        packets = _events(c)
        assert sorted(reads) == ["frames_vbs-mvk1", "frames_vbs-v3c"]
        assert {p["batch_id"] for p in packets[:-1]} == {MVK, V3C}
        assert len(packets) == 3
        assert "private" not in str(packets)
        end = packets[-1]
        assert (
            end["type"] == "final" and "total;dur=" in end["timing"] and "kis;dur=" in end["timing"]
        )
        expected = c.post("/v1/search", json=QUERY).json()
        for doc in (expected, end["result"]):
            doc.pop("latency_ms")
        assert expected == end["result"]
        assert len(reads) == 4
    assert frame_observer.get() is None


def test_only_sanitized_distinct_scoped_frames_and_one_event_per_store():
    def search(_):
        send = frame_observer.get()
        send([_point(MVK)])
        send(
            [
                {},
                _point(video=".."),
                _point(index=-1),
                _point(index=True),
                {"id": "bad", "payload": _point()["payload"]},
            ]
        )
        send([_point(index=0), _point(), *[_point(video=str(i)) for i in range(25)]])
        send([_point(video="ignored")])
        return {"hits": []}

    with _client(search) as c:
        first, last = _events(c, batch_filters=[V3C])
        assert first["type"] == "preview" and first["batch_id"] == V3C
        assert len(first["hits"]) == 6
        assert first["hits"][0] == dict(
            batch_id=V3C,
            video_id="12345",
            keyframe_ordinal=1,
            source_frame_idx=0,
            timestamp_ms=1000,
        )
        assert len({h["video_id"] for h in first["hits"]}) == 6
        assert last["type"] == "final" and not last["result"]["hits"]
        assert len(_events(c, batch_filters=[V3C], top_k=1)[0]["hits"]) == 1


@pytest.mark.parametrize(
    "body", [{"reference_frame": {}}, {"batch_filters": ["aic26-b2"]}, {"query": " "}, {"top_k": 0}]
)
def test_reject_invalid_request_before_stream(body):
    with _client(lambda _: pytest.fail("no search")) as c:
        assert c.post(ROUTE, json={**QUERY, **body}).status_code == 422


def test_no_non_vbs_preview():
    with _client(lambda _: pytest.fail("no search"), ("aic26-b2",)) as c:
        assert c.post(ROUTE, json=QUERY).status_code == 422


@pytest.mark.parametrize(
    "exc",
    [
        RuntimeError("secret path"),
        HTTPException(503, detail={"code": "all_channels_failed", "reason": "secret"}),
    ],
)
def test_failure_after_partial_response_never_becomes_final(exc):
    def fail(_):
        frame_observer.get()([_point()])
        raise exc

    with _client(fail) as c:
        lines = _events(c)
        assert [x["type"] for x in lines] == ["preview", "error"]
        assert "secret" not in str(lines)
        assert lines[-1]["status"] in (503, 500)


def test_empty_preview_still_returns_terminal_result():
    with _client(lambda _: {"hits": []}) as c:
        (event,) = _events(c)
        assert event["type"] == "final" and event["result"]["hits"] == []


def test_preview_arrives_before_completion_and_sessions_are_isolated():
    async def run():
        release = threading.Event()

        def search(name):
            frame_observer.get()([_point(video=name)])
            assert release.wait(timeout=5)
            return {"hits": []}

        feeds = [search_events(lambda n=name: search(n), (V3C,), 6) for name in ("one", "two")]
        try:
            parts = await asyncio.wait_for(asyncio.gather(*[anext(feed) for feed in feeds]), 3)
            assert [json.loads(part)["hits"][0]["video_id"] for part in parts] == ["one", "two"]
            await feeds[0].aclose()
        finally:
            release.set()
        assert json.loads(await anext(feeds[1]))["type"] == "final"
        await feeds[1].aclose()

    asyncio.run(run())
