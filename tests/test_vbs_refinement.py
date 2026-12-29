"""CPU-only checks for alternative TRAKE occurrences, context and motion evidence."""

from itertools import combinations

import numpy as np
import pytest

from src.retrieval.vbs_refinement import distinct_sequences, residual_motion, temporal_scores


def test_distinct_sequences_matches_exhaustive_greedy_with_ties() -> None:
    rng = np.random.default_rng(2026)
    for _ in range(100):
        n = int(rng.integers(4, 13))
        stages = int(rng.integers(2, 5))
        ticks = rng.integers(1, 10, n).cumsum() * 250
        matrix = rng.integers(-3, 3, (stages, n))
        span = int(rng.integers(2, 28)) * 250
        candidates = []
        for path in combinations(range(n), stages):
            if ticks[path[-1]] - ticks[path[0]] <= span:
                score = sum(matrix[k, t] for k, t in enumerate(path)) / stages
                candidates.append((-score, path[-1] - path[0], path))
        expected = []
        for negative, _, path in sorted(candidates):
            if all(
                ticks[path[-1]] + 1000 <= ticks[other[0]]
                or ticks[other[-1]] + 1000 <= ticks[path[0]]
                for other, _ in expected
            ):
                expected.append((path, -negative))
        assert distinct_sequences(matrix, ticks, max_span_ms=span) == expected[:3]


def test_alternatives_never_bridge_a_selected_segment() -> None:
    scores = np.array([[5, 10, 0, 0], [0, 0, 10, 5]])
    assert distinct_sequences(scores, [0, 1000, 2000, 3000], max_span_ms=5000) == [((1, 2), 10)]
    assert not distinct_sequences(scores, [0, 1000, 2000, 3000], max_span_ms=999)
    with pytest.raises(ValueError, match="timestamp"):
        distinct_sequences(scores, [1, 2], max_span_ms=5000)
    for count in [0, 4, True, 1.5]:
        with pytest.raises(ValueError, match="limit"):
            distinct_sequences(scores, [1, 2, 3, 4], max_span_ms=100, limit=count)


def test_context_uses_correct_neighbor_direction_and_only_uniform_samples() -> None:
    ticks = np.array([500, 1500, 2500, 3500], dtype=np.uint32)
    visual = np.array([[1.0, 0, 0, 0], [0.0, 0, 1, 0]])
    results = temporal_scores(visual, ticks, ticks, max_span_ms=1000)
    assert results[0, 1] > results[0, 2]
    assert results[1, 1] > results[1, 3]
    assert results[0, -1] == 0 and results[1, 0] == 0
    # Extra shot boundaries between samples cannot dominate the context average.
    extended = temporal_scores(
        np.insert(visual, 1, 30.0, axis=1), [500, 600, 1500, 2500, 3500], ticks, max_span_ms=1000
    )
    np.testing.assert_allclose(extended[:, [0, 2, 3, 4]], results)
    np.testing.assert_array_equal(visual, [[1, 0, 0, 0], [0, 0, 1, 0]])


def test_motion_bonus_is_bounded_and_rejects_invalid_input() -> None:
    visual = np.array([[0.0, 0, 1, 1], [1.0, 1, 0, 0]])
    ticks = [0, 1000, 2000, 3000]
    base = temporal_scores(visual, ticks, ticks, max_span_ms=2500)
    scored = temporal_scores(visual, ticks, ticks, max_span_ms=2500, motion=[0, 1, 1, 1])
    np.testing.assert_allclose(scored - base, [[0, 0.075, 0.075, 0]] * 2)
    for invalid in [[1], [0, 0, 0, np.nan], [0, 2, 0, 0]]:
        with pytest.raises(ValueError, match="motion"):
            temporal_scores(visual, ticks, ticks, max_span_ms=2500, motion=invalid)
    with pytest.raises(ValueError, match="belong"):
        temporal_scores(visual, ticks, [0, 500], max_span_ms=2500)
    with pytest.raises(ValueError, match="incompatible"):
        temporal_scores(visual[:, :0], np.array([], dtype=int), ticks, max_span_ms=2500)


def test_motion_rejects_flat_frames_and_compensates_for_translation() -> None:
    flat = np.zeros((90, 160), dtype=np.uint8)
    assert residual_motion(flat, flat) == 0
    image = np.random.default_rng(20).integers(0, 256, flat.shape, dtype=np.uint8)
    whole = np.roll(image, 2, axis=1)
    regional = image.copy()
    regional[:, 80:] = np.roll(regional[:, 80:], 2, axis=1)
    assert residual_motion(image, whole) < 0.05
    assert residual_motion(image, regional) > 0.15
    with pytest.raises(ValueError, match="grayscale"):
        residual_motion(image, image.astype(float))


def test_fill_preserves_msb_and_uses_real_pts_and_earlier_ties() -> None:
    from src.retrieval.vbs_refinement import gap_fill_samples

    assert gap_fill_samples([0, 2000], [0, 1000, 2000]) == []
    assert gap_fill_samples([0, 3000], [1000, 2000]) == [1000]
    assert gap_fill_samples([2000], [1000, 3000]) == []
    assert gap_fill_samples([2000], [999, 3001]) == [999, 3001]
    assert gap_fill_samples([0, 8000], [500, 1511, 2600, 3500, 4500, 5512, 6500, 7531]) == [
        1511,
        3500,
        4500,
        5512,
        6500,
    ]
    assert gap_fill_samples([0, 3000], [0, 3000]) == []
    assert gap_fill_samples(np.array([1001], dtype="uint32"), [0, 1001]) == [0]


@pytest.mark.parametrize("bad", [[], [3, 3], [2, 1], [-1], [False], [0.5]])
def test_fill_rejects_invalid_clocks(bad) -> None:
    from src.retrieval.vbs_refinement import gap_fill_samples

    for a, b in ((bad, [1]), ([1], bad)):
        with pytest.raises(ValueError):
            gap_fill_samples(a, b)


def test_state_contrast_matches_pairwise_objective_and_reversal() -> None:
    from src.retrieval.vbs_refinement import state_scores

    visual = np.array([[3, 1, 1, 0], [2, 3, 4, 1], [0, 1, 2, 5]])
    original = visual.copy()
    scores = state_scores(visual)
    for path in combinations(range(4), 3):
        assigned = sum(visual[k, t] for k, t in enumerate(path))
        contrast = sum(
            visual[k, t] + visual[k + 1, u] - visual[k, u] - visual[k + 1, t]
            for k, (t, u) in enumerate(zip(path, path[1:]))
        )
        assert sum(scores[k, t] for k, t in enumerate(path)) == assigned + 0.25 * contrast
    np.testing.assert_array_equal(visual, original)
    np.testing.assert_array_equal(state_scores(visual[::-1, ::-1]), scores[::-1, ::-1])
    for invalid in (visual[:1], visual[:, :0], np.array([[0], [np.nan]])):
        with pytest.raises(ValueError):
            state_scores(invalid)
