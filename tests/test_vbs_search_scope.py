"""Exercise the actual browser scope, vector routing and fusion on CPU-only fixtures."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient

from src.api import create_app
from src.batch_warmup import BatchWarmup, scoped_snapshot
from src.contracts import QACandidateRequest, TRAKEResponse
from src.indexing.vector_store import BatchVectorStore
from src.retrieval.batch_scope import (
    B01,
    BATCHES,
    VBS_BATCHES,
    VBS_DEFAULT_BATCHES,
    VBS_LHE,
    VBS_MVK1,
    VBS_MVK2,
    VBS_V3C,
    search_batches,
)
from src.retrieval.qa_retrieval import VisualQARetriever
from src.retrieval.textual_kis import DenseChannel, LexicalChannel, TextualKISPipeline
from src.retrieval.trake_router import TRAKEPipelineRouter
from src.runtime import RuntimeContext
from src.utils.io_helpers import load_config

MVK = (VBS_MVK1, VBS_MVK2)


def test_lhe_requires_opt_in_and_leaves_aic_unchanged(monkeypatch):
    default = {"retrieval": {"vbs_all_batches": {"enabled": True}}}
    assert search_batches(default, VBS_V3C) == VBS_DEFAULT_BATCHES
    monkeypatch.setenv("AIC_VBS_ALL_BATCHES", "1")
    monkeypatch.setenv("AIC_VBS_INCLUDE_LHE", "0")
    assert search_batches(load_config(), VBS_V3C) == VBS_DEFAULT_BATCHES
    monkeypatch.setenv("AIC_VBS_INCLUDE_LHE", "1")
    config = load_config()
    assert search_batches(config, VBS_V3C) == (*VBS_DEFAULT_BATCHES, VBS_LHE)
    assert search_batches(config, B01) == BATCHES
    monkeypatch.setenv("AIC_VBS_ALL_BATCHES", "0")
    assert search_batches(load_config(), VBS_V3C) == (VBS_V3C,)
    assert search_batches(load_config(), VBS_LHE) == (VBS_LHE,)
    assert QACandidateRequest("q", "boat", VBS_BATCHES).batch_filters == VBS_BATCHES


def test_mvk_pair_stays_ready_if_an_unrelated_collection_is_down():
    def status(batch):
        ready = batch in MVK
        return {"state": "ready" if ready else "degraded", "fully_ready": ready,
                "workflows": {name: {"usable": ready} for name in ("kis", "qa", "trake")}}

    all_status = BatchWarmup.combine(
        {b: status(b) for b in VBS_BATCHES}, primary=VBS_V3C, warming=False
    )
    assert not all_status["search_usable"]
    assert not scoped_snapshot(all_status, (VBS_V3C, VBS_MVK1))["search_usable"]
    marine = scoped_snapshot(all_status, MVK)
    assert marine["search_usable"] and marine["fully_ready"]
    assert set(marine["batches"]) == set(MVK)
    assert all(workflow["usable"] for workflow in marine["workflows"].values())
    assert not all_status["search_usable"]


def _runtime(tmp_path, monkeypatch):
    vectors = BatchVectorStore(
        url="http://127.0.0.1:6333", collection_template="native_{batch}",
        vector_size=2, vbs_scope=True,
    )
    vectors._client = SimpleNamespace(collection_exists=lambda **_: True)
    visits, text_filters, chains = [], [], []

    def store(name):
        batch = name.removeprefix("native_")
        def search(_query, _limit, filters):
            visits.append((batch, filters["batch_id"]))
            # Deliberately share the video name and frame ID across collections.
            return [{"id": batch, "score": .9, "payload": {
                "batch_id": batch, "video_id": "Clip_001", "source_frame_idx": 73,
                "keyframe_ordinal": 2, "timestamp_ms": 3400, "shot_id": "same-shot",
            }}]
        return SimpleNamespace(search=search, count=lambda filters: 1)

    def lexical(_text, *, top_k, filters):
        text_filters.append(filters)
        return []

    monkeypatch.setattr(vectors, "_store", store)
    encoder = SimpleNamespace(encode_text=lambda _: np.array([1., 0.]))
    pipeline = TextualKISPipeline(
        dense_channels=[DenseChannel("visual", encoder, vectors)],
        lexical_channels=[LexicalChannel("metadata", SimpleNamespace(search=lexical))],
    )
    config = {
        "graph": {"root": str(tmp_path)},
        "retrieval": {"vbs_all_batches": {"enabled": True, "include_lhe": True}},
        "services": {"qdrant": {"vbs_http_port": 6343}},
        "readiness": {"batches": {b: {} for b in (*BATCHES, *VBS_BATCHES)}},
    }

    def trake(request, *, default_batch_id, channel_statuses):
        chains.append((default_batch_id, request.batch_filters))
        return TRAKEResponse(query_id=request.query_id)

    ctx = RuntimeContext(
        config=config, pipeline=pipeline, ledger=None, selected_batch_id=VBS_V3C,
        trake_pipeline=TRAKEPipelineRouter({"visual": SimpleNamespace(search=trake)}, config),
    )
    return ctx, visits, text_filters, chains


@pytest.mark.parametrize("filters", [(), (VBS_V3C,), MVK, (VBS_LHE,)])
def test_scope_reaches_physical_stores_graph_and_trajectory_before_top_k(
    tmp_path, monkeypatch, filters
):
    context, visits, text_filters, chains = _runtime(tmp_path, monkeypatch)
    app = create_app(context)
    client = TestClient(app)
    caps = client.get("/v1/runtime/capabilities").json()
    assert caps["default_search_batches"] == list(VBS_BATCHES)
    graph_calls = []
    original = app.state.graph_service.search

    def record(request, batches, mode):
        graph_calls.append(batches)
        return original(request, batches, mode)

    monkeypatch.setattr(app.state.graph_service, "search", record)
    active = filters or VBS_BATCHES
    response = client.post("/v1/search", json={
        "query": "A boat on the water", "batch_filters": filters, "top_k": len(active),
    })
    assert response.status_code == 200, response.text
    hits = response.json()["hits"]
    assert set(graph_calls) == {active}
    assert set(x[0] for x in visits) == set(active)
    assert all(x[1] == list(active) for x in visits)
    assert set(text_filters) == {" OR ".join(f"batch_id = '{b}'" for b in active)}
    assert {h["batch_id"] for h in hits} == set(active)
    assert all((h["source_frame_idx"], h["keyframe_ordinal"]) == (73, 2) for h in hits)
    assert client.post("/v1/search", json={
        "query": "boat", "batch_filters": [VBS_V3C, B01],
    }).status_code == 422
    trake = client.post("/v1/trake/search", json={
        "query_id": "test", "global_description": "boat moves then stops",
        "stages": [{"stage_index": 1, "description": "boat moves"},
                   {"stage_index": 2, "description": "boat stops"}],
        "batch_filters": filters,
    })
    assert trake.status_code == 200, trake.text
    assert chains == [(b, (b,)) for b in active]
    if len(active) > 1:
        assert trake.json()["query_processing"]["batch_search"]["batches"] == list(active)


def test_qa_uses_both_mvk_identities_and_rejects_unselected_hits():
    hits = [
        dict(batch_id=b, video_id="Spot_0001", source_frame_idx=72, timestamp_ms=800)
        for b in VBS_BATCHES
    ]
    textual = SimpleNamespace(search=lambda *args, **kwargs: hits)
    frame = SimpleNamespace(timestamp_ms=800, shot_id="shot")
    repo = SimpleNamespace(get_frame=lambda *args: frame)
    results = VisualQARetriever(textual, repo).retrieve_frames("boat", batch_filters=MVK)
    assert [r.batch_id for r in results] == list(MVK)
    assert len({r.candidate_id for r in results}) == 2


def test_visual_reference_reads_only_the_origin_but_searches_both_mvk_batches(
    tmp_path, monkeypatch
):
    context, visits, _, _ = _runtime(tmp_path, monkeypatch)
    references = []

    def feedback(channel, keys, *, batch_id):
        references.append((channel, keys, batch_id))
        return np.array([[0., 1.]])

    context.pipeline.feedback_provider = feedback
    client = TestClient(create_app(context))
    reference = dict(batch_id=VBS_MVK2, video_id="Clip_001", source_frame_idx=73)
    response = client.post("/v1/search", json={
        "query": "a boat", "reference_frame": reference, "batch_filters": MVK,
    })
    assert response.status_code == 200, response.text
    assert references == [("visual", (("Clip_001", 73),), VBS_MVK2)]
    assert {batch for batch, filters in visits} == set(MVK)
    assert {row["batch_id"] for row in response.json()["hits"]} == set(MVK)


def test_metadata_for_one_collection_does_not_boost_a_different_video_with_the_same_name():
    pipeline = TextualKISPipeline()
    rows = [dict(batch_id=b, video_id="Clip_001", score=1.) for b in MVK]
    pipeline._execution_state.metadata_boost_videos = {
        pipeline._result_video_id({"payload": rows[1]})
    }
    boosted = pipeline._apply_metadata_video_boost(rows)
    assert [row["batch_id"] for row in boosted] == [VBS_MVK2, VBS_MVK1]
    assert boosted[0]["score"] > boosted[1]["score"] == 1.
