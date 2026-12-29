"""Offline tests for strict TRAKE retrieval and temporal alignment."""

from __future__ import annotations

import threading
import time
from itertools import combinations
from typing import Any

import numpy as np
import pytest

from src.contracts import TRAKEQueryRequest, TRAKEStage
from src.retrieval.trake import TRAKEPipeline, strict_monotonic_alignment
from src.retrieval.trake_trajectory_cache import TRAKETrajectoryCache


def test_strict_dp_avoids_greedy_trap() -> None:
    similarities = np.array(
        [
            [0.8, 0.2, 1.0],
            [0.1, 0.2, 0.9],
        ],
        dtype=np.float32,
    )

    result = strict_monotonic_alignment(similarities, (10, 20, 30))

    assert result is not None
    positions, score = result
    assert positions == (0, 2)
    assert score == pytest.approx(0.85)


def test_strict_dp_ties_prefer_shorter_span_then_earlier_chain() -> None:
    result = strict_monotonic_alignment(np.ones((2, 4)), (10, 20, 30, 40))

    assert result is not None
    assert result[0] == (0, 1)


def test_strict_dp_rejects_invalid_sequences_and_short_videos() -> None:
    assert strict_monotonic_alignment(np.ones((3, 2))) is None
    with pytest.raises(ValueError, match="strictly increasing"):
        strict_monotonic_alignment(np.ones((2, 3)), (10, 10, 20))
    with pytest.raises(ValueError, match="finite"):
        strict_monotonic_alignment(np.array([[0.1, np.nan]]))


def test_zero_penalties_preserve_original_alignment_semantics() -> None:
    similarities = np.array(
        [[0.8, 0.2, 1.0], [0.1, 0.2, 0.9]],
        dtype=np.float32,
    )
    baseline = strict_monotonic_alignment(similarities, (10, 20, 30))

    with_timeline_metadata = strict_monotonic_alignment(
        similarities,
        (10, 20, 30),
        timestamps_ms=(100, 200, 300),
        shot_ids=("shot-a", "shot-a", "shot-b"),
        max_gap_ms=50,
        gap_penalty_per_second=0.0,
        shot_boundary_penalty=0.0,
    )

    assert with_timeline_metadata == baseline


def test_temporal_gap_penalty_avoids_unrealistic_long_jump() -> None:
    similarities = np.array(
        [[0.9, 0.7, 0.0], [0.0, 0.6, 1.0]],
        dtype=np.float32,
    )
    assert strict_monotonic_alignment(similarities, (10, 20, 30))[0] == (0, 2)

    penalized = strict_monotonic_alignment(
        similarities,
        (10, 20, 30),
        timestamps_ms=(0, 1_000, 101_000),
        max_gap_ms=10_000,
        gap_penalty_per_second=0.01,
    )

    assert penalized is not None
    assert penalized[0] == (0, 1)
    assert penalized[1] == pytest.approx(0.75)


def test_shot_boundary_penalty_prefers_same_shot_sequence() -> None:
    similarities = np.array(
        [[0.9, 0.7, 0.0], [0.0, 0.6, 1.0]],
        dtype=np.float32,
    )

    penalized = strict_monotonic_alignment(
        similarities,
        (10, 20, 30),
        shot_ids=("shot-a", "shot-a", "shot-b"),
        shot_boundary_penalty=0.5,
    )

    assert penalized is not None
    assert penalized[0] == (0, 1)
    assert penalized[1] == pytest.approx(0.75)


def test_penalized_dp_validates_timestamps_and_policy() -> None:
    similarities = np.ones((2, 3), dtype=np.float32)
    with pytest.raises(ValueError, match="timestamps_ms is required"):
        strict_monotonic_alignment(
            similarities,
            gap_penalty_per_second=0.1,
            max_gap_ms=1_000,
        )
    with pytest.raises(ValueError, match="timestamps_ms must be strictly increasing"):
        strict_monotonic_alignment(
            similarities,
            timestamps_ms=(0, 0, 1_000),
        )
    with pytest.raises(ValueError, match="max_gap_ms is required"):
        strict_monotonic_alignment(
            similarities,
            timestamps_ms=(0, 1_000, 2_000),
            gap_penalty_per_second=0.1,
        )
    with pytest.raises(ValueError, match="shot_boundary_penalty"):
        strict_monotonic_alignment(
            similarities,
            shot_boundary_penalty=-0.1,
        )


def test_penalized_dp_matches_exhaustive_viterbi_objective() -> None:
    similarities = np.array(
        [
            [0.81, 0.16, 0.34, 0.62, 0.27, 0.41],
            [0.12, 0.78, 0.55, 0.31, 0.49, 0.22],
            [0.09, 0.24, 0.45, 0.36, 0.73, 0.68],
        ],
        dtype=np.float64,
    )
    timestamps = (0, 2_000, 8_000, 16_000, 31_000, 48_000)
    shots = ("a", "a", "b", "b", "c", "c")
    max_gap_ms = 10_000
    gap_cost = 0.004
    shot_cost = 0.07

    def objective(path: tuple[int, ...]) -> float:
        score = sum(similarities[stage, frame] for stage, frame in enumerate(path))
        for left, right in zip(path, path[1:]):
            excess_ms = max(0, timestamps[right] - timestamps[left] - max_gap_ms)
            score -= gap_cost * excess_ms / 1_000.0
            if shots[left] != shots[right]:
                score -= shot_cost
        return float(score)

    paths = tuple(combinations(range(similarities.shape[1]), similarities.shape[0]))
    expected = max(paths, key=objective)
    result = strict_monotonic_alignment(
        similarities,
        tuple(range(10, 70, 10)),
        timestamps_ms=timestamps,
        shot_ids=shots,
        max_gap_ms=max_gap_ms,
        gap_penalty_per_second=gap_cost,
        shot_boundary_penalty=shot_cost,
    )

    assert result is not None
    assert result[0] == expected
    assert result[1] == pytest.approx(objective(expected) / similarities.shape[0])


def test_short_event_limit_reconsiders_a_weaker_prefix() -> None:
    # The best unbounded path starts in an earlier scene. Filtering it out
    # after alignment would also discard the valid lower-scoring prefix.
    scores = np.array([[9, 7, 0, 0], [0, 0, 9, 0], [0, 0, 0, 9]])
    times = (0, 90_000, 96_000, 102_000)
    assert strict_monotonic_alignment(scores, timestamps_ms=times)[0] == (0, 2, 3)
    result = strict_monotonic_alignment(scores, timestamps_ms=times, max_span_ms=12_000)
    assert result == ((1, 2, 3), 25 / 3)
    # Each gap is 6 seconds, but the span includes both.
    assert strict_monotonic_alignment(scores, timestamps_ms=times, max_span_ms=11_999) is None
    assert strict_monotonic_alignment(scores[:1], timestamps_ms=times, max_span_ms=1) == ((0,), 9)


@pytest.mark.parametrize("gap_cost,shot_cost", [(0, 0), (0.5, 0), (0, 0.25), (0.5, 0.25)])
def test_bounded_alignment_matches_exhaustive_search(gap_cost: float, shot_cost: float) -> None:
    rng = np.random.default_rng(190)
    for _ in range(60):
        n = int(rng.integers(3, 10))
        stages = int(rng.integers(2, min(n, 5) + 1))
        matrix = rng.integers(-2, 3, size=(stages, n))
        frames = rng.integers(1, 7, size=n).cumsum().tolist()
        times = (rng.integers(1, 6, size=n).cumsum() * 500).tolist()
        shots = rng.choice([None, "a", "b"], size=n).tolist()
        span = int(rng.integers(1, 18)) * 500
        candidates = []
        for path in combinations(range(n), stages):
            if times[path[-1]] - times[path[0]] > span:
                continue
            score = float(sum(matrix[k, pos] for k, pos in enumerate(path)))
            for a, b in zip(path, path[1:]):
                score -= gap_cost * max(0, times[b] - times[a] - 1000) / 1000
                if shots[a] and shots[b] and shots[a] != shots[b]:
                    score -= shot_cost
            candidates.append((-score / stages, frames[path[-1]] - frames[path[0]], path))
        result = strict_monotonic_alignment(
            matrix,
            frames,
            timestamps_ms=times,
            shot_ids=shots,
            max_gap_ms=1000,
            gap_penalty_per_second=gap_cost,
            shot_boundary_penalty=shot_cost,
            max_span_ms=span,
        )
        if candidates:
            negative, _, expected = min(candidates)
            assert result == (expected, -negative)
        else:
            assert result is None


def test_short_event_spans_across_blocks_and_large_timestamps() -> None:
    times = [2**63 - 1000 + k for k in range(800)]
    scores = np.zeros((3, 800))
    scores[0, 565] = scores[1, 566] = scores[2, 799] = 1
    assert strict_monotonic_alignment(
        scores, timestamps_ms=times, max_span_ms=300, max_gap_ms=500, gap_penalty_per_second=1
    ) == ((565, 566, 799), 1)
    with pytest.raises(ValueError, match="timestamps_ms"):
        strict_monotonic_alignment(scores, max_span_ms=300)
    for invalid in (True, 0, -1, 1.0):
        with pytest.raises(ValueError, match="max_span_ms"):
            strict_monotonic_alignment(scores, timestamps_ms=times, max_span_ms=invalid)


def test_shot_span_matches_brute_force_without_resolving_windows(monkeypatch) -> None:
    from src.retrieval import trake_alignment

    # At frame 2 the first start dominates. Only the second is still viable at 3.
    matrix = np.array([[9, 7, 0, 0, 0], [0, 0, 9, 0, 0], [0, 0, 0, 9, 0]])
    times = (0, 1000, 1500, 2500, 3100)
    shots = ("a", "a", "b", "b", None)
    candidates = []
    for path in combinations(range(len(times)), 3):
        if times[path[-1]] - times[path[0]] > 1500:
            continue
        score = sum(matrix[i, col] for i, col in enumerate(path))
        for a, b in zip(path, path[1:]):
            if shots[a] and shots[b] and shots[a] != shots[b]:
                score -= 0.02
        candidates.append((-score / 3, path[-1] - path[0], path))

    # Keep the public call below and catch recursive calls through the module.
    def repeated_window(*args, **kwargs):
        pytest.fail("bounded alignment called the full solver again")

    monkeypatch.setattr(trake_alignment, "strict_monotonic_alignment", repeated_window)
    result = strict_monotonic_alignment(
        matrix, timestamps_ms=times, shot_ids=shots,
        shot_boundary_penalty=0.02, max_span_ms=1500,
    )
    negative, _, expected = min(candidates)
    assert result[0] == expected == (1, 2, 3)
    assert result[1] == pytest.approx(-negative)


def test_shot_span_on_two_thousand_frames_finishes_within_two_seconds() -> None:
    n = 2000
    rng = np.random.default_rng(44)
    scores = rng.uniform(-1, 0, size=(5, n))
    expected = (1499, 1570, 1619, 1670, 1799)
    scores[range(5), expected] = 1
    times = tuple(range(0, n * 100, 100))
    shots = tuple(f"shot-{i // 3}" for i in range(n))
    start = time.perf_counter()
    result = strict_monotonic_alignment(
        scores, timestamps_ms=times, shot_ids=shots, max_span_ms=30_000,
        max_gap_ms=120_000, gap_penalty_per_second=0.001, shot_boundary_penalty=0.02,
    )
    elapsed = time.perf_counter() - start
    assert result[0] == expected
    assert result[1] == pytest.approx(1 - 0.02 * 4 / 5)
    assert elapsed <= 2.0


class _Encoder:
    def encode_text(self, text: str | list[str]) -> np.ndarray:
        values = [text] if isinstance(text, str) else text
        assert len(values) == 3
        return np.array(
            [
                [1.0, 0.0],
                [1.0, 0.0],
                [0.0, 1.0],
            ],
            dtype=np.float32,
        )


class _Store:
    vector_size = 2

    def __init__(self) -> None:
        self.group_calls: list[dict[str, Any]] = []

    def search_grouped(self, query_vector: np.ndarray, **kwargs: Any) -> list[dict]:
        self.group_calls.append(kwargs)
        return [
            {"group_id": "L21_V002", "score": 0.8, "hits": []},
            {"group_id": "L21_V001", "score": 0.9, "hits": []},
        ]

    def iter_points_with_vectors(self, filters: dict, **_kwargs: Any):
        assert filters["batch_id"] == "aic25-b1-reference"
        assert set(filters["video_id"]) == {"L21_V001", "L21_V002"}
        points = [
            # Duplicate organizer ordinals for one canonical frame are merged.
            _point("L21_V001", 10, 100, [1.0, 0.0]),
            _point("L21_V001", 10, 101, [1.0, 0.0]),
            _point("L21_V001", 20, 200, [0.0, 1.0]),
            _point("L21_V002", 5, 50, [0.8, 0.2]),
            _point("L21_V002", 15, 150, [0.8, 0.2]),
            # Bad vectors and missing canonical mappings are ignored.
            _point("L21_V002", 25, 250, [np.nan, 0.0]),
            {"id": "bad", "payload": {"video_id": "L21_V002"}, "vector": [1.0, 0.0]},
        ]
        yield from points


class _SeedStore:
    vector_size = 2

    def __init__(self) -> None:
        self.group_calls: list[dict[str, Any]] = []
        self.scroll_calls = 0

    def search_grouped(self, query_vector: np.ndarray, **kwargs: Any) -> list[dict]:
        self.group_calls.append(kwargs)
        return [
            {
                "group_id": "L21_V001",
                "score": 0.95,
                "hits": [
                    {**_point("L21_V001", 10, 100, [1.0, 0.0]), "score": 0.95},
                    {**_point("L21_V001", 20, 200, [0.0, 1.0]), "score": 0.90},
                ],
            },
            {
                "group_id": "L21_V002",
                "score": 0.80,
                "hits": [
                    {**_point("L21_V002", 5, 50, [0.8, 0.2]), "score": 0.80},
                    {**_point("L21_V002", 15, 150, [0.2, 0.8]), "score": 0.75},
                ],
            },
        ]

    def iter_points_with_vectors(self, filters: dict, **_kwargs: Any):
        self.scroll_calls += 1
        raise AssertionError(f"seeded candidates must not scroll: {filters}")


class _PointFetchStore:
    vector_size = 2

    def __init__(self) -> None:
        self.group_calls: list[dict[str, Any]] = []
        self.retrieve_calls: list[tuple[list[str], dict[str, Any]]] = []
        self.scroll_calls = 0

    def search_grouped(self, query_vector: np.ndarray, **kwargs: Any) -> list[dict]:
        self.group_calls.append(kwargs)
        return [
            {
                "group_id": "L21_V001",
                "score": 0.95,
                "hits": [
                    {
                        "id": "frame-10",
                        "_point_id": "point-10",
                        "score": 0.95,
                        "payload": {"video_id": "L21_V001"},
                    },
                    {
                        "id": "frame-20",
                        "_point_id": "point-20",
                        "score": 0.90,
                        "payload": {"video_id": "L21_V001"},
                    },
                    {
                        "id": "frame-30",
                        "_point_id": "point-missing-vector",
                        "score": 0.85,
                        "payload": {"video_id": "L21_V001"},
                    },
                ],
            },
            {
                "group_id": "L21_V002",
                "score": 0.10,
                "hits": [
                    {
                        "id": "other-frame",
                        "_point_id": "other-point",
                        "score": 0.10,
                        "payload": {"video_id": "L21_V002"},
                    }
                ],
            },
        ]

    def retrieve_points_with_vectors(
        self,
        point_ids: list[str],
        **kwargs: Any,
    ) -> list[dict[str, Any]]:
        self.retrieve_calls.append((list(point_ids), kwargs))
        # Deliberately reverse chronological order and include one missing
        # vector; the alignment output must remain deterministic and valid.
        return [
            {
                **_point("L21_V001", 20, 200, [0.0, 1.0]),
                "_point_id": "point-20",
            },
            {
                "id": "frame-30",
                "_point_id": "point-missing-vector",
                "payload": {
                    "batch_id": "aic25-b1-reference",
                    "video_id": "L21_V001",
                    "source_frame_idx": 30,
                    "timestamp_ms": 300,
                },
                "vector": None,
            },
            {
                **_point("L21_V001", 10, 100, [1.0, 0.0]),
                "_point_id": "point-10",
            },
        ]

    def iter_points_with_vectors(self, filters: dict, **_kwargs: Any):
        self.scroll_calls += 1
        raise AssertionError(f"point-fetch candidates must not scroll: {filters}")


def _point(
    video_id: str,
    source_frame_idx: int,
    timestamp_ms: int,
    vector: list[float],
) -> dict[str, Any]:
    return {
        "id": f"{video_id}:{source_frame_idx}",
        "payload": {
            "batch_id": "aic25-b1-reference",
            "video_id": video_id,
            "source_frame_idx": source_frame_idx,
            "timestamp_ms": timestamp_ms,
        },
        "vector": vector,
    }


def _request() -> TRAKEQueryRequest:
    return TRAKEQueryRequest(
        query_id="trake-1",
        global_description="A person enters and then sits",
        stages=(
            TRAKEStage(stage_index=1, description="A person enters"),
            TRAKEStage(stage_index=2, description="The person sits"),
        ),
        batch_filters=("aic25-b1-reference",),
        top_k=100,
    )


def test_trake_span_is_optional_strict_and_applied_per_candidate() -> None:
    payload = _request().model_dump()
    assert "max_span_ms" not in payload
    for invalid in (True, 0, -1, 1.0, "100", 120_001):
        with pytest.raises(ValueError, match="max_span_ms"):
            TRAKEQueryRequest(**payload, max_span_ms=invalid)
    request = TRAKEQueryRequest(**payload, max_span_ms=100)
    assert request.model_dump()["max_span_ms"] == 100
    pipeline = TRAKEPipeline(encoder=_Encoder(), vector_store=_Store(), channel_name="organizer_clip")
    assert len(pipeline.search(request).results) == 2
    assert not pipeline.search(TRAKEQueryRequest(**payload, max_span_ms=98)).results


def test_span_timeout_reranks_whole_batch_unbounded_without_retrieval(monkeypatch) -> None:
    from src.api import _safe_channel_statuses, _safe_query_processing
    from src.retrieval import trake_alignment

    store = _Store()
    pipeline = TRAKEPipeline(encoder=_Encoder(), vector_store=store)
    unbounded = pipeline.search(_request())
    calls = len(store.group_calls)
    request = _request().model_copy(update={"max_span_ms": 98})
    clock = [0.0]
    monkeypatch.setattr(trake_alignment, "monotonic", lambda: clock[0], raising=False)
    original = trake_alignment._bounded_alignment

    def slow_video(*args, **kwargs):
        result = original(*args, **kwargs)
        clock[0] += 2.1  # First video is infeasible and consumes the budget.
        return result

    with monkeypatch.context() as patch:
        patch.setattr(trake_alignment, "_bounded_alignment", slow_video)
        response = pipeline.search(request)
    assert response.results == unbounded.results
    assert len(store.group_calls) == calls * 2
    statuses = _safe_channel_statuses(response.channel_statuses)
    processing = _safe_query_processing(pipeline.last_query_processing)
    assert statuses["temporal_sequence"]["reason_code"] == "trake_span_deadline_unbounded"
    assert processing["temporal_sequence"]["reason_code"] == "trake_span_deadline_unbounded"
    assert not pipeline.search(request).results
    assert "temporal_sequence" not in pipeline.last_query_processing


def test_span_deadline_interrupts_a_long_timeline_during_alignment(monkeypatch) -> None:
    from src.retrieval import trake_alignment

    ticks = iter([0.0, 1.0, 2.0])
    monkeypatch.setattr(trake_alignment, "monotonic", lambda: next(ticks, 2.0), raising=False)
    with pytest.raises(TimeoutError, match="span"):
        strict_monotonic_alignment(
            np.ones((4, 2000)), timestamps_ms=range(2000),
            shot_ids=["a", "b"] * 1000, shot_boundary_penalty=0.02,
            max_span_ms=120, deadline=2.0,
        )


def test_snapshot_group_scores_match_brute_force_across_blocks_and_ties() -> None:
    rng = np.random.default_rng(420)
    lengths = rng.integers(1, 7, size=131)
    offsets = np.cumsum([0, *lengths])
    videos = {
        f"{len(lengths)-i:05d}": slice(offsets[i], offsets[i + 1])
        for i in reversed(range(len(lengths)))
    }
    vectors = rng.integers(-2, 3, (offsets[-1], 5)).astype(np.float32)
    queries = rng.integers(-2, 3, (7, 5)).astype(np.float32)
    queries[0] = 0
    for depth in (1, 30, 300):
        results = TRAKEPipeline._snapshot_groups(queries, vectors, videos, depth)
        for query, groups in zip(queries, results, strict=True):
            best = {v: float(np.max(vectors[s] @ query)) for v, s in videos.items()}
            assert groups == [
                {"group_id": v, "score": best[v]}
                for v in sorted(best, key=lambda v: (-best[v], v))[:depth]
            ]


def test_paged_span_reuses_scores_but_rechecks_constraints_and_variants(monkeypatch) -> None:
    from dataclasses import replace

    from src.retrieval.v3c_trajectories import PagedVectors

    class Store(_Store):
        def iter_points_with_vectors(self, filters, **kwargs):
            for video in ("00002", "00007"):
                for i, tick in enumerate((100, 250, 800)):
                    vector = [1.0, 0.0] if i == 0 else [0.0, 1.0]
                    point = _point(video, 11 + i * 7, tick, vector)
                    point["payload"]["batch_id"] = "vbs-v3c"
                    yield point

    store = Store()
    cache = TRAKETrajectoryCache(store)
    cache.warm("vbs-v3c")
    entry = cache.require("vbs-v3c")
    pipeline = TRAKEPipeline(encoder=_Encoder(), vector_store=store, trajectory_cache=cache)
    request = _request().model_copy(update={"batch_filters": ("vbs-v3c",), "max_span_ms": 150})
    queries, processings = pipeline._query_embeddings(_Encoder(), request)
    variants = (queries[0], np.vstack((-queries[1], queries[1])), queries[2])
    monkeypatch.setattr(pipeline, "_query_embeddings", lambda *_: (variants, processings))
    expected = pipeline.search(request).results
    assert [r.video_id for r in expected] == ["00002", "00007"]
    paged = PagedVectors([entry.vectors[:3], entry.vectors[3:]])
    published = replace(entry, vectors=paged)
    monkeypatch.setattr(cache, "require", lambda _: published)
    assert pipeline.search(request).results == expected
    assert not pipeline.search(request.model_copy(update={"max_span_ms": 149})).results
    monkeypatch.setattr(PagedVectors, "SCORE_BUDGET_BYTES", 1)
    assert pipeline.search(request).results == expected


def test_vbs_alternative_matches_keep_primary_ranking_and_source_frames(monkeypatch) -> None:
    from src.retrieval import trake_alignment

    selections = []

    class Repeats(_Store):
        def search_grouped(self, query_vector, **kwargs):
            selections.append(kwargs["group_by"])
            return [{"group_id": "00007", "score": 0.95, "hits": []}]

        def iter_points_with_vectors(self, filters, **kwargs):
            for i, tick in enumerate((100, 200, 1300, 1400, 4300, 4400)):
                point = _point("00007", 50 + 3 * i, tick, [1.0, 0.0] if i % 2 == 0 else [0.0, 1.0])
                point["payload"]["batch_id"] = "vbs-v3c"
                yield point

    store = Repeats()
    cache = TRAKETrajectoryCache(store)
    pipeline = TRAKEPipeline(encoder=_Encoder(), vector_store=store, trajectory_cache=cache)
    cache.warm("vbs-v3c")
    data = {**_request().model_dump(), "batch_filters": ("vbs-v3c",), "max_span_ms": 500}
    standard = TRAKEQueryRequest(**data)
    assert "occurrences_per_video" not in standard.model_dump()
    pipeline.search(standard.model_copy(update={"max_span_ms": None}))
    assert selections and set(selections) == {"video_id"}
    selections.clear()
    first = pipeline.search(standard).results[0]
    assert not selections
    assert "alternative_matches" not in first.model_dump()
    full_passes = []

    def count_full_passes(matrix, *args, **kwargs):
        if matrix.shape[1] == 6:
            full_passes.append(kwargs["deadline"])
        return strict_monotonic_alignment(matrix, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(trake_alignment, "strict_monotonic_alignment", count_full_passes)
        response = pipeline.search(TRAKEQueryRequest(**data, occurrences_per_video=3))
    assert len(full_passes) == 1
    assert not selections
    assert len(response.results) == 1
    result = response.results[0]
    assert result.model_dump(exclude={"alternative_matches"}) == first.model_dump()
    assert result.source_frame_indices == (50, 53)
    assert [[step.source_frame_idx for step in group] for group in result.alternative_matches] == [
        [56, 59],
        [62, 65],
    ]
    assert (
        len(
            pipeline.search(TRAKEQueryRequest(**data, occurrences_per_video=2))
            .results[0]
            .alternative_matches
        )
        == 1
    )
    invalid = result.model_dump(exclude={"source_frame_indices"})
    invalid["alternative_matches"] = (result.stage_matches,)
    with pytest.raises(ValueError, match="separate"):
        type(result).model_validate(invalid)
    invalid["alternative_matches"] = (result.alternative_matches[0][:1],)
    with pytest.raises(ValueError, match="contiguous"):
        type(result).model_validate(invalid)
    with pytest.raises(ValueError, match="VBS"):
        pipeline.search(
            TRAKEQueryRequest(**_request().model_dump(), max_span_ms=500, occurrences_per_video=2)
        )
    with pytest.raises(ValueError, match="max_span_ms"):
        TRAKEQueryRequest(**_request().model_dump(), occurrences_per_video=2)
    for invalid_limit in (0, 4, False, 1.5, "3"):
        with pytest.raises(ValueError, match="occurrences_per_video"):
            TRAKEQueryRequest(**data, occurrences_per_video=invalid_limit)


def test_pipeline_ranks_one_alignment_per_video_with_canonical_frames() -> None:
    store = _Store()
    pipeline = TRAKEPipeline(
        encoder=_Encoder(),
        vector_store=store,
        channel_name="organizer_clip",
    )

    response = pipeline.search(_request())

    assert [item.video_id for item in response.results] == ["L21_V001", "L21_V002"]
    assert response.results[0].source_frame_indices == (10, 20)
    assert response.results[0].rank == 1
    assert response.results[0].confidence_score == pytest.approx(1.0)
    assert response.channel_statuses["organizer_clip"]["state"] == "ready"
    assert len(store.group_calls) == 3
    assert all(call["top_k_groups"] == 300 for call in store.group_calls)
    assert all(call["group_size"] == 4 for call in store.group_calls)
    assert all(call["with_vectors"] is True for call in store.group_calls)


def test_fallback_canonicalizer_requires_frame_and_timestamp_monotonicity() -> None:
    pipeline = TRAKEPipeline(
        encoder=_Encoder(),
        vector_store=_Store(),
        channel_name="organizer_clip",
    )
    points = (
        _point("L21_V001", 10, 100, [1.0, 0.0]),
        _point("L21_V001", 20, 100, [0.0, 1.0]),
        _point("L21_V001", 30, 300, [0.0, 1.0]),
        _point("L21_V002", 20, 100, [1.0, 0.0]),
        _point("L21_V002", 10, 200, [0.0, 1.0]),
        _point("L21_V002", 30, 300, [0.0, 1.0]),
    )

    frames = pipeline._canonical_frames(
        "aic25-b1-reference",
        ("L21_V001", "L21_V002"),
        2,
        points,
    )

    assert [item.source_frame_idx for item in frames["L21_V001"]] == [10, 30]
    assert [item.timestamp_ms for item in frames["L21_V001"]] == [100, 300]
    assert [item.source_frame_idx for item in frames["L21_V002"]] == [20, 30]
    assert [item.timestamp_ms for item in frames["L21_V002"]] == [100, 300]


def test_fallback_pipeline_never_emits_equal_timestamps() -> None:
    class EqualTimestampStore(_Store):
        def iter_points_with_vectors(self, filters: dict, **_kwargs: Any):
            assert filters["batch_id"] == "aic25-b1-reference"
            yield _point("L21_V001", 10, 100, [1.0, 0.0])
            yield _point("L21_V001", 20, 100, [0.0, 1.0])

    response = TRAKEPipeline(
        encoder=_Encoder(),
        vector_store=EqualTimestampStore(),
        channel_name="organizer_clip",
    ).search(_request())

    assert response.results == ()


def test_pipeline_uses_bounded_grouped_vectors_without_full_scroll() -> None:
    store = _SeedStore()
    pipeline = TRAKEPipeline(
        encoder=_Encoder(),
        vector_store=store,
        channel_name="organizer_clip",
        seed_frames_per_prompt=2,
    )

    response = pipeline.search(_request())

    assert [item.video_id for item in response.results] == ["L21_V001", "L21_V002"]
    assert response.results[0].source_frame_indices == (10, 20)
    assert store.scroll_calls == 0
    assert all(call["group_size"] == 2 for call in store.group_calls)
    assert all(call["with_vectors"] is True for call in store.group_calls)


def test_pipeline_fetches_only_deduplicated_points_from_selected_videos() -> None:
    store = _PointFetchStore()
    pipeline = TRAKEPipeline(
        encoder=_Encoder(),
        vector_store=store,
        channel_name="organizer_clip",
        top_k_videos=1,
    )

    first = pipeline.search(_request())
    second = pipeline.search(_request())

    assert first.model_dump() == second.model_dump()
    assert first.results[0].source_frame_indices == (10, 20)
    assert store.scroll_calls == 0
    assert all(call["with_vectors"] is False for call in store.group_calls)
    assert store.retrieve_calls[0][0] == [
        "point-10",
        "point-20",
        "point-missing-vector",
    ]
    assert "other-point" not in store.retrieve_calls[0][0]
    assert store.retrieve_calls[0][1]["filters"] == {
        "batch_id": "aic25-b1-reference"
    }


def test_exact_cache_aligns_frames_outside_grouped_top_seeds() -> None:
    class ExactTimelineStore:
        vector_size = 2

        def __init__(self) -> None:
            self.group_calls: list[dict[str, Any]] = []
            self.stream_calls = 0
            self.retrieve_calls = 0

        @staticmethod
        def count(_filters: dict[str, Any]) -> int:
            return 4

        def search_grouped(self, _query: np.ndarray, **kwargs: Any) -> list[dict]:
            self.group_calls.append(kwargs)
            return [
                {
                    "group_id": "L21_V001",
                    "score": 0.8,
                    "hits": [
                        {
                            "id": "seed-10",
                            "_point_id": "seed-10",
                            "score": 0.8,
                            "payload": {"video_id": "L21_V001"},
                        },
                        {
                            "id": "seed-20",
                            "_point_id": "seed-20",
                            "score": 0.7,
                            "payload": {"video_id": "L21_V001"},
                        },
                    ],
                }
            ]

        def retrieve_points_with_vectors(self, *_args: Any, **_kwargs: Any):
            self.retrieve_calls += 1
            raise AssertionError("exact cache must not fetch only grouped seed points")

        def iter_points_with_vectors(self, filters: dict, **_kwargs: Any):
            assert filters == {"batch_id": "aic25-b1-reference"}
            self.stream_calls += 1
            yield _point("L21_V001", 10, 100, [0.7, 0.7])
            # Both exact optima are absent from grouped top seeds.
            yield _point("L21_V001", 15, 150, [1.0, 0.0])
            yield _point("L21_V001", 20, 200, [0.7, 0.7])
            yield _point("L21_V001", 30, 300, [0.0, 1.0])

    store = ExactTimelineStore()
    cache = TRAKETrajectoryCache(store)
    pipeline = TRAKEPipeline(
        encoder=_Encoder(),
        vector_store=store,
        channel_name="organizer_clip",
        trajectory_cache=cache,
    )

    cache.warm("aic25-b1-reference")
    first = pipeline.search(_request())
    second = pipeline.search(_request())

    assert first.results[0].source_frame_indices == (15, 30)
    assert first.model_dump() == second.model_dump()
    assert store.stream_calls == 1
    assert store.retrieve_calls == 0
    assert all(call["with_vectors"] is False for call in store.group_calls)
    assert all(call["with_payload"] is False for call in store.group_calls)
    assert all(call["group_size"] == 1 for call in store.group_calls)


def test_pipeline_falls_back_for_grouped_backend_without_vectors() -> None:
    class OldGroupedStore(_Store):
        def search_grouped(
            self,
            query_vector: np.ndarray,
            *,
            group_by: str,
            top_k_groups: int,
            group_size: int,
            filters: dict[str, Any],
        ) -> list[dict]:
            self.group_calls.append(
                {
                    "group_by": group_by,
                    "top_k_groups": top_k_groups,
                    "group_size": group_size,
                    "filters": filters,
                }
            )
            return [
                {"group_id": "L21_V002", "score": 0.8, "hits": []},
                {"group_id": "L21_V001", "score": 0.9, "hits": []},
            ]

    response = TRAKEPipeline(
        encoder=_Encoder(),
        vector_store=OldGroupedStore(),
    ).search(_request())

    assert [item.video_id for item in response.results] == ["L21_V001", "L21_V002"]


def test_grouped_prompt_search_is_parallel_and_keeps_prompt_order() -> None:
    class ParallelStore:
        vector_size = 3

        def __init__(self) -> None:
            self.active = 0
            self.max_active = 0
            self.lock = threading.Lock()

        def search_grouped(self, query_vector: np.ndarray, **_kwargs: Any) -> list[dict[str, Any]]:
            prompt_index = int(np.argmax(query_vector))
            with self.lock:
                self.active += 1
                self.max_active = max(self.max_active, self.active)
            time.sleep((3 - prompt_index) * 0.01)
            with self.lock:
                self.active -= 1
            scores = (
                {"A": 0.9, "B": 0.0},
                {"A": 0.0, "B": 0.4},
                {"A": 0.0, "B": 0.4},
            )[prompt_index]
            return [
                {"group_id": video_id, "score": score, "hits": []}
                for video_id, score in scores.items()
            ]

        def iter_points_with_vectors(self, filters: dict, **_kwargs: Any):
            return iter(())

    store = ParallelStore()
    pipeline = TRAKEPipeline(
        encoder=_Encoder(),
        vector_store=store,
        grouped_search_workers=3,
    )

    scores, _ = pipeline._candidate_scores(np.eye(3, dtype=np.float32), "batch")

    assert list(scores) == ["B", "A"]
    assert store.max_active >= 2


def test_pipeline_rejects_cross_space_dimension_mismatch() -> None:
    store = _Store()
    store.vector_size = 512
    pipeline = TRAKEPipeline(encoder=_Encoder(), vector_store=store)

    with pytest.raises(ValueError, match="dimension"):
        pipeline.search(_request())


def test_compatibility_constructor_and_alignment_name() -> None:
    pipeline = TRAKEPipeline(
        top_k_videos=5,
        global_weight=0.4,
        max_stage_gap_ms=120_000,
        temporal_gap_penalty_per_second=0.001,
        shot_boundary_penalty=0.02,
    )

    assert pipeline.top_k_videos == 5
    assert pipeline.global_weight == 0.4
    assert pipeline.max_stage_gap_ms == 120_000
    assert pipeline.temporal_gap_penalty_per_second == 0.001
    assert pipeline.shot_boundary_penalty == 0.02
    positions, score = pipeline._dtw_align(
        np.eye(2, dtype=np.float32),
        np.eye(2, dtype=np.float32),
    )
    assert positions == [0, 1]
    assert score == pytest.approx(1.0)

    with pytest.raises(ValueError, match="grouped_search_workers"):
        TRAKEPipeline(grouped_search_workers=13)
    with pytest.raises(ValueError, match="global_weight"):
        TRAKEPipeline(global_weight=1.1)
    with pytest.raises(ValueError, match="max_stage_gap_ms is required"):
        TRAKEPipeline(temporal_gap_penalty_per_second=0.1)
    with pytest.raises(ValueError, match="shot_boundary_penalty"):
        TRAKEPipeline(shot_boundary_penalty=-0.1)
