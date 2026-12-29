"""Scene reranking tests with local fakes only. No model, API or Qdrant server."""

from __future__ import annotations

from types import SimpleNamespace
from uuid import NAMESPACE_URL, uuid5

import numpy as np
import pytest

from src.indexing.vector_store import BatchVectorStore
from src.retrieval.clue_rank import ClueRankUnavailable, rank_clues
from src.search_timing import search_clock

BATCH = "vbs-v3c"


def frame(index=0, batch=BATCH, video="00042"):
    return dict(
        batch_id=batch,
        video_id=video,
        source_frame_idx=index,
        keyframe_ordinal=index + 1,
        timestamp_ms=index * 40,
        text="evidence",
        score=0.25,
    )


def context(store, encoder=None, coordinator=None):
    channel = SimpleNamespace(
        name="visual",
        store=store,
        encoder=encoder or SimpleNamespace(encode_text=lambda _: np.array([[2, 0]])),
    )
    return SimpleNamespace(
        pipeline=SimpleNamespace(dense_channels=(SimpleNamespace(name="semantic_text"), channel)),
        gpu_coordinator=coordinator,
    )


def test_empty_scene_and_no_candidates_do_not_use_services():
    original = [frame(3), frame(1)]
    out = rank_clues(None, BATCH, original, "  ")
    assert out == original and all(a is not b for a, b in zip(out, original, strict=True))
    assert rank_clues(None, BATCH, [], "scene") == []


def test_fallback_uses_qualified_coordinates_and_preserves_ties_and_metadata():
    calls = []

    def lookup(keys, *, batch_id):
        calls.append(("vectors", batch_id, keys))
        return [[-5, 0], [3, 4], [20, 0], [6, 8]]

    def encode(text):
        calls.append(("encode", text))
        return [[3, 0]]

    gpu = SimpleNamespace(release_vlm_for_retrieval=lambda batch: calls.append(("release", batch)))
    ctx = context(
        SimpleNamespace(vectors_for_frames=lookup), SimpleNamespace(encode_text=encode), gpu
    )
    before = [frame(i) for i in (3, 2, 1, 0)]
    with search_clock() as timings:
        out = rank_clues(ctx, BATCH, before, " a red car ")
    assert calls == [
        ("vectors", BATCH, [("00042", i) for i in (3, 2, 1, 0)]),
        ("release", BATCH),
        ("encode", "a red car"),
    ]
    assert set(timings) == {"encode", "qdrant", "fusion"}
    assert [r["source_frame_idx"] for r in out] == [1, 2, 0, 3]
    assert [r["scene_score"] for r in out] == pytest.approx([1, 0.6, 0.6, -1])
    assert all(type(r["scene_score"]) is float and r["score"] == 0.25 for r in out)
    assert before == [frame(i) for i in (3, 2, 1, 0)]


def make_store(client, **kwargs):
    store = BatchVectorStore(
        url="http://127.0.0.1:6343",
        collection_template="visual_{batch}",
        vector_size=2,
        vbs_scope=True,
        **kwargs,
    )
    store._client = client
    return store


def point(row, vector):
    # Reproduce the identity written by scripts/index_vectors.py and VectorStore.upsert.
    key = f"{row['batch_id']}:{row['video_id']}:{row['source_frame_idx']}"
    collection = f"visual_{row['batch_id']}"
    return dict(
        id=str(uuid5(NAMESPACE_URL, f"aic2026:qdrant:{collection}:{key}")),
        payload={**row, "external_id": key},
        vector=vector,
    )


@pytest.mark.parametrize("batch", ["vbs-v3c", "vbs-mvk1", "vbs-mvk2", "vbs-lhe"])
def test_runtime_store_one_retrieve_for_100_and_no_global_results(batch):
    candidates = [frame(i, batch, video=f"clip_{i:03d}") for i in range(105)]
    points = [point(r, [r["source_frame_idx"], 1]) for r in candidates[:100]]
    calls = []

    def retrieve(**kwargs):
        calls.append(kwargs)
        return list(reversed(points))

    store = make_store(SimpleNamespace(retrieve=retrieve))
    out = rank_clues(context(store), batch, candidates, "the cyclist")
    assert calls == [
        dict(
            collection_name="visual_" + batch,
            ids=[p["id"] for p in points],
            with_vectors=True,
            with_payload=True,
        )
    ]
    assert [row["source_frame_idx"] for row in out] == list(range(99, -1, -1))
    assert out[-1]["scene_score"] == 0 and out[0]["scene_score"] < 1
    assert all("vector" not in row and "external_id" not in row for row in out)


@pytest.mark.parametrize(
    "field,value",
    [
        ("batch_id", "vbs-mvk1"),
        ("video_id", "wrong"),
        ("source_frame_idx", 3),
        ("keyframe_ordinal", 3),
        ("timestamp_ms", 1),
        ("timestamp_ms", False),
        ("external_id", "vbs-v3c:wrong:0"),
    ],
)
def test_stale_identity_rejects_whole_group_before_encoding(field, value):
    points = [point(frame(i), [1, 0]) for i in range(2)]
    points[0]["payload"][field] = value
    store = make_store(SimpleNamespace(retrieve=lambda **kw: points))
    ctx = context(
        store, SimpleNamespace(encode_text=lambda _: pytest.fail("unexpected model call"))
    )
    with pytest.raises(ClueRankUnavailable):
        rank_clues(ctx, BATCH, [frame(), frame(1)], "scene")


def test_missing_identity_rejects_whole_group_and_never_falls_back():
    calls = []

    def retrieve(**kwargs):
        calls.append(kwargs)
        return [point(frame(0), [1, 0]), point(frame(2), [1, 0])]

    store = make_store(SimpleNamespace(retrieve=retrieve))
    with pytest.raises(ClueRankUnavailable):
        rank_clues(context(store), BATCH, [frame(0), frame(1)], "scene")
    assert len(calls) == 1


def test_wrong_collection_dimension_does_not_load_model():
    wrong = point(frame(), [1, 0, 1])
    store = make_store(SimpleNamespace(retrieve=lambda **kw: [wrong]))
    encoder = SimpleNamespace(encode_text=lambda _: pytest.fail("unexpected model call"))
    with pytest.raises(ClueRankUnavailable):
        rank_clues(context(store, encoder), BATCH, [frame()], "scene")


def test_forbidden_or_malformed_bulk_lookup_fails_before_client():
    store = make_store(None, readable_batches={BATCH})
    for ids, batch in [
        (["vbs-mvk1:X:1"], BATCH),
        (["vbs-mvk1:X:1"], "vbs-mvk1"),
        (["vbs-v3c:X:1"] * 2, BATCH),
        ([f"vbs-v3c:X:{i}" for i in range(101)], BATCH),
    ]:
        with pytest.raises(ValueError):
            store.retrieve_frame_vectors_by_id(ids, batch_id=batch)
    assert store.retrieve_frame_vectors_by_id([], batch_id=BATCH) == []
    assert store._client is None


@pytest.mark.parametrize(
    "data",
    [
        [frame(1), frame(1)],
        [frame(batch="vbs-mvk1")],
        [frame(video=" ")],
        [dict(frame(), timestamp_ms=-1)],
        [dict(frame(), keyframe_ordinal=0)],
        [dict(frame(), source_frame_idx=False)],
        [{}],
    ],
)
def test_never_access_service_for_invalid_frames(data):
    store = SimpleNamespace(vectors_for_frames=lambda *args, **kw: pytest.fail("unqualified"))
    with pytest.raises(ClueRankUnavailable):
        rank_clues(context(store), BATCH, data, "scene")


@pytest.mark.parametrize(
    "matrix",
    [
        [[1, 0]],
        [[0, 0], [1, 0]],
        [[1, 0], [float("nan"), 0]],
        [[1, 0, 0], [1, 1, 0]],
        [[1, 0], [0, float("inf")]],
        [[1, 0], None],
        [["0", "1"], ["1", "0"]],
        None,
    ],
)
def test_partial_nonfinite_or_mismatched_matrix_fails_closed(matrix):
    store = SimpleNamespace(vectors_for_frames=lambda *args, **kw: matrix)
    with pytest.raises(ClueRankUnavailable):
        rank_clues(context(store), BATCH, [frame(), frame(1)], "scene")


def test_cache_aware_encoder_averages_real_chunks_without_creating_another_model():
    calls = []

    def encode(texts):
        calls.append(texts)
        return ((np.eye(2), SimpleNamespace(dropped_tokens=0)),)

    encoder = SimpleNamespace(vbs_query_enabled=True, encode_query_variants=encode)
    store = SimpleNamespace(vectors_for_frames=lambda *args, **kw: [[1, 1], [1, 0]])
    result = rank_clues(context(store, encoder), BATCH, [frame(), frame(1)], "two parts")
    assert calls == [("two parts",)]
    assert [r["scene_score"] for r in result] == pytest.approx([1, 2**-0.5])


@pytest.mark.parametrize(
    "encoder",
    [
        SimpleNamespace(),
        SimpleNamespace(local_files_only=False),
        SimpleNamespace(encode_text=lambda _: np.zeros((1, 2))),
        SimpleNamespace(encode_text=lambda _: np.array([[float("inf"), 1]])),
        SimpleNamespace(
            encode_text_with_diagnostics=lambda _: ([[1, 0]], SimpleNamespace(dropped_tokens=1))
        ),
    ],
)
def test_unavailable_or_truncated_scene_never_returns_unscored_frames(encoder):
    store = SimpleNamespace(vectors_for_frames=lambda *args, **kw: [[1, 0]])
    with pytest.raises(ClueRankUnavailable):
        rank_clues(context(store, encoder), BATCH, [frame()], "scene")


def test_unsupported_and_failed_backends_never_leak_transport_details():
    def error(*args, **kwargs):
        raise OSError("sensitive path")

    for ctx in (None, context(None), context(SimpleNamespace(vectors_for_frames=error))):
        with pytest.raises(ClueRankUnavailable) as exc:
            rank_clues(ctx, BATCH, [frame()], "scene")
        assert "sensitive" not in str(exc.value)
