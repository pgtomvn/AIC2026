"""CPU-only checks for event boundaries, ranking and verified LHE sampling."""

import hashlib
from pathlib import Path

import numpy as np
import pytest

from scripts.prepare_lhe_keyframes import _persist, prepare, sample_indices
from src.retrieval.vbs_events import _events, event_moments, visual_changes


def test_adjacent_changes_and_boundaries() -> None:
    changes = visual_changes(np.array([[1, 0], [1, 0], [0, 1], [0, 1], [0, -1]], float))
    assert changes.tolist() == [0, 0, 1, 0, 2]
    assert _events([0, 50, 100, 120, 200], changes).tolist() == [0, 0, 2, 2, 4]
    assert _events([0, 0, 5000, 10_000, 15_001], np.zeros(5)).tolist() == [0, 0, 0, 3, 4]
    with pytest.raises(ValueError):
        visual_changes(np.zeros((1, 3)))


def test_event_finds_nearby_cut_without_duplicate_timestamps() -> None:
    keys = [("x", "v", i, t) for i, t in enumerate([100, 100, 800, 1200, 1350])]
    x = np.array([[0.8], [0.9], [0.7], [0.3], [0.2]])
    result = event_moments(keys, x, x, np.array([0, 0, 1, 0, 2]))
    assert result.groups == ((1, 2, 4),)
    assert result.ranked == (1, 0, 2, 3, 4)


def test_outlier_policy_only_allocates_extra_images_for_multi_sentence() -> None:
    keys = [("x", f"v{i}", k, 6000 * k) for i in range(10) for k in range(3)]
    scores = np.full((30, 1), 0.1)
    scores[0] = 1
    result = event_moments(keys, scores, np.repeat(scores, 2, axis=1), np.zeros(30))
    assert result.single == tuple(range(0, 30, 3))
    assert result.ranked == (0, 1, 2, 3, 6, 9, 12, 15, 18, 21)
    assert len(result.videos) == 10
    single = event_moments(keys, scores, scores, np.zeros(30))
    assert single.ranked == tuple(range(10))
    assert all(g[0] == p for g, p in zip(single.groups, single.single, strict=True))


@pytest.mark.parametrize("bad", [[np.inf], [np.nan], [-0.1], [2.1], [0, 0], [[1]]])
def test_invalid_event_distances_fail(bad: list) -> None:
    with pytest.raises(ValueError):
        event_moments([("x", "v", 0, 0)], np.ones((1, 1)), np.ones((1, 2)), np.array(bad))


def test_preserve_retains_top_eight_when_adding_two_slots() -> None:
    keys = [("x", str(i), k, k * 6000) for i in range(10) for k in range(3)]
    x = np.tile([0.5, 0.1, 0.2], 10)[:, None]
    x[0] = 0.9
    result = event_moments(keys, x, x.repeat(2, axis=1), np.zeros(30), preserve=True)
    assert result.ranked == (0, 3, 6, 9, 12, 15, 18, 21, 2, 1)
    x[1] = 0.7
    result = event_moments(keys, x, x.repeat(2, axis=1), np.zeros(30), preserve=True)
    assert result.ranked == (0, 1, 3, 6, 9, 12, 15, 18, 21, 2)
    x[0] = x[1] = 0.5
    result = event_moments(keys, x, x.repeat(2, axis=1), np.zeros(30), preserve=True)
    assert result.ranked == tuple(np.argsort(-x[:, 0], kind="stable")[:10])


def test_empty_and_invalid_sentence_input() -> None:
    x = np.ones((0, 1))
    assert event_moments([], x, x, np.zeros(0)).ranked == ()
    with pytest.raises(ValueError):
        event_moments([], x, np.zeros((0, 0)), np.zeros(0))


def test_lhe_midpoints_and_budget() -> None:
    assert sample_indices(100, 4) == [12, 37, 62, 87]
    assert sample_indices(7, 3) == [1, 3, 5]
    for n, k in [(10, 11), (30, 0), (300, 129), (2_000_001, 100)]:
        with pytest.raises(ValueError):
            sample_indices(n, k)


def test_lhe_no_overwrite(tmp_path: Path) -> None:
    dest = tmp_path / "file"
    _persist(dest, b"old")
    _persist(dest, b"old")
    with pytest.raises(ValueError, match="conflicting"):
        _persist(dest, b"new")
    assert dest.read_bytes() == b"old"


def test_lhe_hash_and_identity_checked_before_decode(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="LHE01"):
        prepare(tmp_path, "../LHE01", 3)
    folder = tmp_path / "small/LHE"
    folder.mkdir(parents=True)
    (folder / "LHE01.mp4").write_bytes(b"bad")
    (folder / "vbslhe-SHA256.txt").write_text("LHE01.mp4 " + hashlib.sha256(b"ok").hexdigest())
    with pytest.raises(ValueError, match="hash mismatch"):
        prepare(tmp_path, "LHE01", 3)
    assert not (tmp_path / "keyframes").exists()
