"""In-process browser contracts for local suggestions and query language routing."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from src import api
from src.contracts import QueryRequest, TRAKEQueryRequest
from src.query.translator import QueryTextAdapter
from src.query.vbs_decomposition import LocalDecomposer
from src.retrieval.textual_kis import TextualKISPipeline
from src.retrieval.trake_alignment import encode_trake_prompts

VBS = "vbs-v3c"
HIT = {"batch_id": VBS, "video_id": "00123", "source_frame_idx": 7, "timestamp_ms": 123}
ROUTE = "/v1/search"


@pytest.fixture
def browser(monkeypatch):
    calls = []
    topics = []
    pipeline = TextualKISPipeline(query_adapter=QueryTextAdapter())

    def no_model(*args, **kwargs):
        pytest.fail("The deterministic strategy must never contact a model")

    def search(request, **kwargs):
        calls.append(request)
        pipeline._prepare_query(request, pipeline._plan(request))
        pipeline.last_query_processing.update(
            {"private": "not for display", "precision_profile": "automatic"}
        )
        return [dict(HIT), dict(HIT, video_id="00456")]

    def topic(request, batches, mode):
        topics.append((request.query, request.refinement))
        return {"fallback_reason": "topic_unavailable", "hits": [], "graph": {}}

    monkeypatch.setattr(api, "source_contract_fingerprint", lambda: "a" * 64)
    monkeypatch.setattr(LocalDecomposer, "choose", no_model)
    monkeypatch.setattr(pipeline, "search", search)
    ctx = SimpleNamespace(config={}, pipeline=pipeline, selected_batch_id=VBS)
    app = api.create_app(ctx)
    graph = app.state.graph_service
    monkeypatch.setattr(graph, "search", topic)
    monkeypatch.setattr(graph, "timeline_context", lambda hits: {"nodes": [], "edges": []})
    monkeypatch.setattr(graph, "object_hits", lambda *args, **kwargs: ([], {}))
    with TestClient(app) as client:
        yield SimpleNamespace(post=client.post, calls=calls, topics=topics, ctx=ctx, graph=graph)


def test_local_split_is_vbs_only_without_model_configuration_or_search(browser):
    url = ROUTE + "/decompose"
    payload = {
        "query": "Cô gái mở hộp rồi ngồi xuống rồi đọc sách",
        "refinement": "Áo xanh, không đội mũ",
    }
    assert browser.post(url, json=payload).status_code == 503
    payload["strategy"] = "local"
    response = browser.post(url, json=payload)
    assert response.status_code == 200
    assert response.json() == {
        "mode": "ordered",
        "parts": ["Cô gái mở hộp", "ngồi xuống", "đọc sách"],
        "refinement": "Áo xanh, không đội mũ",
    }
    for bad in (
        {"query": "a >> b"},
        {"strategy": "cloud"},
        {"query": "  "},
        {"provider": "ignored"},
    ):
        assert browser.post(url, json={**payload, **bad}).status_code == 422
    browser.ctx.selected_batch_id = "aic25-b1-reference"
    response = browser.post(url, json=payload)
    assert response.status_code == 422 and response.json()["detail"] == "vbs_only"
    assert not browser.calls and not browser.topics


def test_kis_override_reaches_adapter_but_graph_retains_original_clues(browser):
    request = {
        "query": "người phụ nữ",
        "refinement": "người phụ nữ mặc áo đỏ",
        "query_language": "vi",
        "english_text_override": "  a woman in red  ",
        "top_k": 2,
    }
    response = browser.post(ROUTE, json=request)
    assert response.status_code == 200
    data = response.json()
    (submitted,) = browser.calls
    assert isinstance(submitted, QueryRequest)
    assert submitted.query_language == "vi" and submitted.english_text_override == "a woman in red"
    assert submitted.batch_filters == (VBS,) and submitted.original_text == "người phụ nữ mặc áo đỏ"
    assert browser.topics == [("người phụ nữ", "mặc áo đỏ")]
    assert [h["video_id"] for h in data["hits"]] == ["00123", "00456"]
    assert data["evidence"]["topic_matches"] == 0
    processing = data["query_processing"]
    assert processing["translation_source"] == "manual" and processing["detected_language"] == "vi"
    assert processing["english_text"] == "a woman in red"
    assert set(processing) <= {
        "detected_language",
        "translation_source",
        "translation_applied",
        "translation_cache",
        "english_text",
        "failure_code",
    }
    assert "not for display" not in response.text


@pytest.mark.parametrize(
    "extra",
    [
        {"query_language": "fr"},
        {"query_language": True},
        {"english_text_override": "   "},
        {"english_text_override": "a" * 4097},
        {"english_text_override": {"text": "a"}},
        {"english_text_override": "manual", "reference_frame": HIT},
        {"english_text": "wrong field"},
    ],
)
def test_invalid_translation_fields_are_rejected_before_retrieval(browser, extra):
    result = browser.post(ROUTE, json={"query": "xe đạp", **extra})
    assert result.status_code == 422
    assert not browser.calls and not browser.topics


def test_hint_bypasses_ambiguous_detection_and_graph_can_rescue_kis(browser, monkeypatch):
    response = browser.post(ROUTE, json={"query": "xe dap", "query_language": "vi"})
    assert response.json()["query_processing"]["detected_language"] == "vi"
    assert browser.calls[-1].english_text_override is None
    assert browser.post(ROUTE, json={"query": "an old boat"}).status_code == 200
    assert browser.calls[-1].query_language == "auto"

    def unavailable(*args, **kwargs):
        raise HTTPException(status_code=503, detail="KIS unavailable")

    monkeypatch.setattr(browser.ctx.pipeline, "search", unavailable)
    assert browser.post(ROUTE, json={"query": "an old boat"}).status_code == 503
    monkeypatch.setattr(
        browser.graph,
        "search",
        lambda *args: {
            "fallback_reason": None,
            "graph": {"nodes": [], "edges": []},
            "hits": [{**HIT, "graph_evidence": {"start_ms": 0, "end_ms": 1000}}],
        },
    )
    result = browser.post(ROUTE, json={"query": "an old boat", "query_language": "en"})
    assert result.status_code == 200
    data = result.json()
    assert not data["evidence"]["conventional_available"]
    assert data["hits"][0]["video_id"] == HIT["video_id"] and "query_processing" not in data


def test_unified_search_reports_failed_channels_instead_of_a_silent_empty_grid(
    browser, monkeypatch
):
    # A dead vector index while a lexical channel still answers must not look like "no match".
    pipeline = browser.ctx.pipeline

    def visual_down(request, **kwargs):
        pipeline.last_channel_errors = {"visual": "connection closed", "semantic_text": "timeout"}
        pipeline.last_channel_statuses = {
            "visual": {"state": "service_unavailable", "reason_code": "service_unavailable"},
            "semantic_text": {"state": "service_unavailable", "reason_code": "service_unavailable"},
            "metadata": {"state": "ready", "reason_code": "query_completed"},
        }
        return []

    monkeypatch.setattr(pipeline, "search", visual_down)
    result = browser.post(ROUTE, json={"query": "a red car", "query_language": "en"})
    assert result.status_code == 200
    evidence = result.json()["evidence"]
    assert evidence["unavailable_channels"] == ["semantic_text", "visual"]

    def healthy_search(request, **kwargs):
        # The real pipeline clears per-request (thread-local) channel state on entry.
        pipeline.last_channel_errors = {}
        pipeline.last_channel_statuses = {"visual": {"state": "ready"}}
        return [dict(HIT)]

    monkeypatch.setattr(pipeline, "search", healthy_search)
    healthy = browser.post(ROUTE, json={"query": "a red car", "query_language": "en"}).json()
    assert healthy["evidence"]["unavailable_channels"] == []


def test_trake_receives_hint_for_global_and_each_stage(browser):
    calls = []

    def search(request, **kwargs):
        assert isinstance(request, TRAKEQueryRequest)
        encoder = SimpleNamespace(
            encode_text=lambda texts: np.ones((len(texts), 2), dtype=np.float32)
        )
        _, processed = encode_trake_prompts(
            encoder, request, channel_name="visual", adapter=QueryTextAdapter()
        )
        calls.append(
            [(p.translation.detected_language, p.translation.english_text) for p in processed]
        )
        return SimpleNamespace(model_dump=lambda **kwargs: {"results": []})

    browser.ctx.trake_pipeline = SimpleNamespace(search=search)
    body = {
        "query_id": "translated-stages",
        "query_language": "vi",
        "global_description": "mo cua, ngoi xuong",
        "global_description_en": "open and sit",
        "stages": [
            {"stage_index": 1, "description": "mo cua", "description_en": "open the door"},
            {"stage_index": 2, "description": "ngoi xuong", "description_en": "sit down"},
        ],
    }
    result = browser.post("/v1/trake/search", json=body)
    assert result.status_code == 200
    assert calls == [[("vi", "open and sit"), ("vi", "open the door"), ("vi", "sit down")]]
    assert (
        browser.post("/v1/trake/search", json={**body, "query_language": "xx"}).status_code == 422
    )
    assert len(calls) == 1
