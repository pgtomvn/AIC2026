"""Window selection and video-clock tests without a decoder, service or model."""

from itertools import combinations

import numpy as np
import pytest
from PIL import Image

from scripts import refine_vbs_sequence as tool
from src.retrieval.vbs_refinement import local_motion_scores, local_windows


def test_weakest_stage_selects_disjoint_windows_with_ties_broken_by_time():
    ticks = [0, 500, 3000, 5000, 6000, 9000]
    scores = np.array([[9, 4, 5, 6, 4, 2], [1, 4, 5, 5, 4, 2]])
    assert local_windows(scores, ticks, max_span_ms=1000) == [(0, 1500), (2000, 4000), (5000, 7000)]
    assert local_windows(scores, ticks, max_span_ms=30000) == [(0, 15000)]
    for invalid in [ticks[::-1], ticks[:-1], [-1, *ticks[1:]]]:
        with pytest.raises(ValueError):
            local_windows(scores, invalid, max_span_ms=1000)
    with pytest.raises(ValueError):
        local_windows(scores, ticks, max_span_ms=0)


def test_motion_does_not_interpolate_between_windows():
    vis = np.array([[0.1, 0.0, -0.1], [0.2, 0.2, 0.2]])
    scores = local_motion_scores(vis, [1, 5000, 10000], [1, 10000], [0.8, 0.6])
    assert scores[0, 0] > vis[0, 0] and scores[0, 2] > vis[0, 2]
    assert scores[0, 1] == vis[0, 1] and np.allclose(scores[1], vis[1])
    assert np.array_equal(local_motion_scores(vis, [1, 2, 3], [], []), vis)
    for samples, motion in [
        ([0], [0.2]),
        ([2], [1.1]),
        ([2, 2], [0, 1]),
        ([2], [np.nan]),
        ([2], []),
    ]:
        with pytest.raises(ValueError):
            local_motion_scores(vis, [1, 2, 3], samples, motion)


def test_local_sampling_skips_unselected_images_and_resets_motion(monkeypatch, tmp_path):
    seen = []

    class Frame:
        def __init__(self, t):
            self.t = t

        def to_image(self):
            seen.append(self.t)
            return Image.new("L", (5, 5), self.t // 1000)

    class Encoder:
        fingerprint = "fake"

        def encode_images(self, imgs):
            return np.ones((len(imgs), 768), dtype=np.float32)

    def frames(path, *, interval_ms):
        assert interval_ms == 250
        for t in [250, 500, 750, 1000, 1250, 1500, 1750]:
            yield t, Frame(t)

    monkeypatch.setattr(tool, "_sample_frames", frames)
    monkeypatch.setattr(tool, "residual_motion", lambda *_: 0.7)
    p = tmp_path / "12345.mp4"
    p.touch()

    def encode(windows):
        return tool._features(p, Encoder(), [500, 1750], "local-4hz", True, tmp_path, windows)

    windows = [(0, 500), (1500, 1750)]
    times, _, motion = encode(windows)
    assert seen == times == [250, 500, 1500, 1750] and motion == [0, 0.7, 0, 0.7]
    assert encode(windows)[0] == times and seen == times
    assert encode([(750, 1000)])[0] == [750, 1000] and seen[-2:] == [750, 1000]


def test_local_compare_preserves_indexed_path_and_can_fill_an_empty_result(monkeypatch, tmp_path):
    class Encoder:
        fingerprint = "fake"

        def encode_text(self, _):
            return np.eye(2, 768, dtype=np.float32)

    matrix = np.eye(2, 768, dtype=np.float32)[::-1]
    p = tmp_path / "12345.mp4"
    p.touch()

    def run(times, spread=False):
        monkeypatch.setattr(tool, "_matrix", lambda *_: (matrix, times))
        monkeypatch.setattr(tool, "_features", lambda *_: ([1000, 1500], matrix[::-1], []))
        return tool.refine(
            p,
            ["start", "end"],
            encoder=Encoder(),
            matrices=tmp_path,
            max_span_ms=2000,
            candidates=3,
            sampling="local-compare",
            spread=spread,
        )

    result = run([500, 2000])
    assert result["review_only"] and result["windows_ms"] == [[0, 2500]]
    assert [r["sampling"] for r in result["review_options"]] == ["indexed", "local"]
    assert [s["timestamp_ms"] for s in result["steps"]] == [500, 2000]
    assert run([500, 4000])["review_options"][0]["sampling"] == "local"
    spaced = run([500, 2000], spread=True)
    assert spaced["spread_min_gap_ms"] == 1000
    assert spaced["review_options"][0] == result["review_options"][0]
    assert spaced["review_options"][2]["sampling"] == "local-spaced"
    with pytest.raises(ValueError, match="spread"):
        tool.refine(p, ["a", "b"], encoder=Encoder(), matrices=tmp_path, spread=True)


def test_spaced_review_agrees_with_exhaustive_paths():
    rng = np.random.default_rng(23)
    for _ in range(200):
        n, steps = int(rng.integers(2, 13)), int(rng.integers(2, 6))
        ticks = np.cumsum(rng.integers(1, 20, n)).tolist()
        span = int(rng.integers(1, 100))
        scores = rng.integers(-5, 5, (steps, n))
        path = tool.spaced_sequence(scores, ticks, max_span_ms=span)
        valid = [
            p
            for p in combinations(range(n), steps)
            if ticks[p[-1]] - ticks[p[0]] <= span
            and all(steps * (ticks[b] - ticks[a]) >= span for a, b in zip(p, p[1:]))
        ]
        if not valid:
            assert path is None
            continue

        def value(p):
            return sum(scores[i, j] for i, j in enumerate(p))

        assert path in valid
        assert value(path) == max(map(value, valid))
    with pytest.raises(ValueError, match="Invalid"):
        tool.spaced_sequence(np.ones((2, 2)), [2, 1], max_span_ms=10)
