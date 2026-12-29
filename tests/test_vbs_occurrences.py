"""Offline checks for repeat-aware scoring and candidate coverage."""

import numpy as np
import pytest

from scripts import refine_vbs_sequence as cli
from src.evaluation.vbs_occurrences import evaluate_occurrences
from src.retrieval import vbs_refinement as vr


def test_global_matching_handles_ambiguous_hits_and_mixed_cycles():
    labels = [[(10, 10), (20, 20)], [(30, 30), (40, 40)]]
    # First hit can use either annotation. Second has to use the first.
    paths = [[20, 30], [10, 20], [10, 20], [10, 40], [100, 101]]
    report = evaluate_occurrences(paths, labels, tolerance_ms=10)
    assert report.matched == 2 and report.first_correct_rank == 1
    assert report.duplicates == report.mixed == report.outside == report.boundary_misses == 1
    strict = evaluate_occurrences(paths, labels, tolerance_ms=0)
    assert strict.matched == 1 and strict.first_correct_rank == 2
    assert evaluate_occurrences([], labels).first_correct_rank is None


@pytest.mark.parametrize("path", [[1], [1, 1], [10, 1], [-1, 0], [True, 1], [1, 1.5]])
def test_invalid_path(path):
    with pytest.raises(ValueError):
        evaluate_occurrences([path], [[(0, 1), (2, 4)]])


def test_transition_uses_direction_and_elapsed_time():
    cue = np.eye(2)
    assert np.allclose(vr.transition_scores(cue, [1000, 2000]), cue * 1.5)
    assert np.array_equal(vr.transition_scores(cue[::-1], [0, 500]), cue[::-1])
    for t in [199, 2001]:
        assert np.array_equal(vr.transition_scores(cue, [0, t]), cue)
    for clock in [[0, 0], [0], [-1, 1]]:
        with pytest.raises(ValueError):
            vr.transition_scores(cue, clock)


def test_short_review_does_not_duplicate_the_same_cycle():
    ticks = [0, 2000, 9000, 11_000, 20_000]
    cue = np.array([[1, 0, 0, 1, 0], [0, 0.8, 1, 0, 1]])
    paths = vr.repeat_sequences(cue, ticks, max_span_ms=10_000)
    assert {p for p, _ in paths} == {(0, 1), (3, 4)}


class _Encoder:
    fingerprint = "synthetic"

    def encode_text(self, texts):
        return np.eye(len(texts), 768, dtype=np.float32)


def test_repeat_interval_bounds_sparse_and_sampled_frames(monkeypatch, tmp_path):
    video = tmp_path / "00001.mp4"
    video.touch()
    matrix = np.eye(2, 768, dtype=np.float32)
    monkeypatch.setattr(cli, "_matrix", lambda *_: (matrix, [0, 18000]))

    def features(*args):
        assert args[-3:] == ([(3000, 5000)], None, True)
        return [3000, 5000], matrix, []

    monkeypatch.setattr(cli, "_features", features)
    kwargs = dict(encoder=_Encoder(), matrices=tmp_path, sampling="local", candidates=3, seek=True)
    result = cli.refine(video, ["open", "close"], repeat_ms=(3000, 5000), **kwargs)
    assert [s["timestamp_ms"] for s in result["steps"]] == [3000, 5000]
    assert result["scoring"] == "transition"
    for invalid in [(2, 1), (0, 0), (True, 5), (-2, 5)]:
        with pytest.raises(ValueError, match="repeat-ms"):
            cli.refine(video, ["a", "b"], repeat_ms=invalid, **kwargs)
    with pytest.raises(ValueError, match="seek"):
        cli.refine(video, ["a", "b"], **dict(kwargs, sampling="indexed"))
