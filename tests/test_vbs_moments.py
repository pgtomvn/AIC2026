"""Offline contracts for the VBS moment experiments."""

import numpy as np
import pytest

from src.retrieval.vbs_adaptive import _nearby_maxima, adaptive_moments, split_sentences
from src.retrieval.vbs_moments import rank_moments


def timeline(times, video="v", batch="b"):
    return [(batch, video, n + 1, ms) for n, ms in enumerate(times)]


def test_keep_video_peaks_and_distinguish_image_budget():
    keys = [k for v in range(12) for k in timeline([5, 6000, 11000], f"{v:02d}")]
    scores = (np.arange(36, dtype=float) / 36)[:, None]
    original = scores.copy()
    result = rank_moments(keys, scores)
    assert result.single == tuple(range(35, 7, -3))
    assert result.videos == tuple(("b", f"{i:02d}") for i in range(11, 1, -1))
    assert result.ranked == tuple(range(35, 25, -1))
    assert result.groups[0] == (35, 34, 33)
    np.testing.assert_array_equal(scores, original)


def test_exact_ties_do_not_depend_on_prefix_sum_order():
    keys = timeline(range(0, 25000, 5000))
    ranking = rank_moments(keys, np.array([[0], [0], [0], [0], [1]]))
    assert ranking.groups == ((4, 0, 1),)
    assert ranking.ranked == (4, 0, 1)


def test_near_duplicate_time_and_closed_spacing_threshold():
    keys = timeline([0, 0, 4999, 5000, 9999, 10000])
    scores = np.array([[1], [0.99], [0.98], [0.95], [0.2], [0.3]])
    assert rank_moments(keys, scores).groups == ((0, 3, 5),)


def test_same_video_id_different_collection_does_not_share_support():
    keys = timeline([1000, 1100], batch="a") + timeline([500, 1200], batch="b")
    scores = np.array([[0.8, 0.4], [0.7, 0.2], [0.7, 0.9], [0.1, 0.2]])
    assert rank_moments(keys, scores).groups == ((2,), (0,))
    assert adaptive_moments(keys, scores, scores).videos == (("b", "v"), ("a", "v"))


@pytest.mark.parametrize(
    "keys",
    [
        timeline([2, 1]),
        timeline([-1]),
        timeline([True]),
        timeline([2**63]),
        timeline([1]) * 2,
        timeline([1], "z") + timeline([1], "a"),
        [(" ", "v", 1, 0)],
        [("b", "v", False, 4)],
    ],
)
def test_invalid_timeline(keys):
    with pytest.raises(ValueError):
        rank_moments(keys, np.zeros((len(keys), 1)))


@pytest.mark.parametrize(
    "bad", [np.ones(1), np.zeros((0, 1)), np.zeros((1, 0)), [[np.nan]], [[np.inf]]]
)
def test_score_validation(bad):
    with pytest.raises(ValueError):
        rank_moments(timeline([0]), bad)
    with pytest.raises(ValueError):
        adaptive_moments(timeline([0]), [[1]], bad)


def test_empty_input():
    scores = np.zeros((0, 1))
    assert not rank_moments([], scores).ranked
    assert adaptive_moments([], scores, scores) == rank_moments([], scores)


def test_window_max_matches_naive_on_irregular_clocks():
    rng = np.random.default_rng(2050)
    for n in (1, 10, 100):
        times = np.cumsum(rng.choice([0, 13, 5000, 5001, 30000], n))
        col = rng.normal(size=n)
        expected = [col[abs(times - t) <= 5000].max() for t in times]
        np.testing.assert_array_equal(_nearby_maxima(times.tolist(), col), expected)


def test_adaptive_requires_an_outlier_before_expanding():
    keys = [k for v in range(10) for k in timeline([10, 5100, 10100], str(v))]
    raw = np.zeros((len(keys), 1))
    alt = np.zeros((len(keys), 2))
    alt[2] = 0.9
    equal = adaptive_moments(keys, raw, alt)
    assert equal.ranked == equal.single
    raw[0] = 0.8
    result = adaptive_moments(keys, raw, alt)
    assert result.ranked == (0, 2, 1, 3, 6, 9, 12, 15, 18, 21)
    assert result.single == equal.single
    assert len(result.videos) == 10


def test_sentences():
    assert split_sentences("  Look.  Near 1.5 m?\nYes!  ") == ["Look.", "Near 1.5 m?", "Yes!"]
    with pytest.raises(ValueError):
        split_sentences("  ")
