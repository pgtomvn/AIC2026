"""Exercise local sequence review with CPU-only synthetic features and video clocks."""

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from scripts import refine_vbs_sequence as tool
from scripts import vbs_sequence_review as gallery


class _Frame:
    def __init__(self, ms: int):
        self.ms = ms

    def to_image(self):
        return Image.new("RGB", (4, 3), (self.ms // 100, 0, 0))


class _Encoder:
    fingerprint = "test-model"

    def encode_images(self, images):
        return np.stack([np.eye(1, 768, im.getpixel((0, 0))[0])[0] for im in images])

    def encode_text(self, texts):
        return np.eye(len(texts), 768, dtype=np.float32)


@pytest.fixture
def video(tmp_path: Path) -> Path:
    path = tmp_path / "12345.mp4"
    path.touch()
    return path


def test_compact_option_limits_only_the_short_path_and_keeps_existing_steps(video, monkeypatch):
    matrix = np.eye(2, 768, dtype=np.float32)
    # Indexed 0 → 12000, local 0 → 9000, compact 7000 → 9000.
    matrix[1, 1] = 0.4
    matrix[1, 2] = 0.916515
    local = np.eye(2, 768, dtype=np.float32)
    local[0, 0] = 0.8
    local[0, 2] = 0.6
    monkeypatch.setattr(tool, "_matrix", lambda *_: (matrix, [0, 12_000]))
    monkeypatch.setattr(tool, "_features", lambda *_: ([7000, 9000], local, []))
    args = dict(encoder=_Encoder(), matrices=video.parent, candidates=3, sampling="local-compare")
    base = tool.refine(video, ["open", "close"], **args)
    result = tool.refine(video, ["open", "close"], compact=True, max_span_ms=12_001, **args)
    assert result["steps"] == base["steps"]
    assert result["review_options"][:2] == base["review_options"][:2]
    assert result["compact_max_span_ms"] == 6000
    last = result["review_options"][2]
    assert last["sampling"] == "local-compact"
    assert [s["timestamp_ms"] for s in last["steps"]] == [7000, 9000]
    combined = tool.refine(video, ["open", "close"], compact=True, spread=True, **args)
    assert combined["review_options"] == result["review_options"]


def test_shorter_path_unavailable_or_duplicate_keeps_existing_option(video, monkeypatch):
    matrix = np.eye(2, 768, dtype=np.float32)
    monkeypatch.setattr(tool, "_matrix", lambda *_: (matrix, [0, 1]))
    monkeypatch.setattr(tool, "_features", lambda *_: ([], np.empty((0, 768)), []))
    for span in (1, 2):
        result = tool.refine(
            video,
            ["a", "b"],
            encoder=_Encoder(),
            matrices=video.parent,
            candidates=3,
            compact=True,
            sampling="local-compare",
            max_span_ms=span,
        )
        assert result["review_options"] == [{"sampling": "indexed", "steps": result["steps"]}]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"sample_budget": 0, "sampling": "local"},
        {"sample_budget": True, "sampling": "local"},
        {"sample_budget": 1.2, "sampling": "local"},
        {"sample_budget": 3, "sampling": "indexed"},
        {"compact": True, "sampling": "local-compare", "candidates": 2},
        {"compact": True, "sampling": "compare", "candidates": 3},
    ],
)
def test_invalid_options_fail_before_reading_matrices(video, kwargs):
    with pytest.raises(ValueError, match="sample-budget|compact"):
        tool.refine(video, ["a", "b"], encoder=_Encoder(), matrices=video.parent, **kwargs)


def test_local_budget_counts_only_extra_pts_and_separates_cache(video, monkeypatch):
    calls = []
    ticks = [500, 1510, 2510, 3500, 4520, 5530, 6500, 7500, 8500]

    def sample(path, *, interval_ms):
        calls.append(interval_ms)
        return ((ms, _Frame(ms)) for ms in ticks)

    monkeypatch.setattr(tool, "_sample_frames", sample)
    cache = video.parent / "cache"

    def run(n):
        return tool._features(
            video, _Encoder(), [500, 3500], "local", False, cache, [(0, 3500), (5500, 7500)], n
        )

    chosen, vectors, _ = run(3)
    assert chosen == [1510, 5530, 7500]
    assert list(np.argmax(vectors, axis=1)) == [15, 55, 75]
    assert run(3)[0] == chosen and calls == [1000, 1000]
    (archive,) = cache.glob("*.npz")
    with np.load(archive) as data:
        values = dict(data)
    values["ticks"][0] = 500
    np.savez(archive, **values)
    with pytest.raises(ValueError, match="budget"):
        run(3)
    assert run(2)[0] == [1510, 7500]
    assert run(99)[0] == [1510, 2510, 5530, 6500, 7500]
    assert run(None)[0] == [500, 1510, 2510, 3500, 5530, 6500, 7500]


def test_budget_rejects_missing_selected_times_and_handles_no_extra_frames(video, monkeypatch):
    passes = iter([[500, 1500], [500, 1501], [500], [500]])
    monkeypatch.setattr(
        tool, "_sample_frames", lambda *a, **kw: ((t, _Frame(t)) for t in next(passes))
    )
    with pytest.raises(ValueError, match="clock changed"):
        list(tool._local(video, [500], [(0, 2000)], 1000, 3))
    assert not list(tool._local(video, [500], [(0, 2000)], 1000, 3))


def test_review_embeds_exact_clock_and_escapes_text_without_overwriting(video, monkeypatch):
    times = [0, 530, 1000, 1650]
    monkeypatch.setattr(gallery, "_decode", lambda _: ((t, _Frame(t)) for t in times))
    result = dict(
        video_id=video.stem,
        review_only=True,
        steps=[
            dict(stage_index=i, timestamp_ms=t, source="sample") for i, t in enumerate([0, 1000], 1)
        ],
    )
    output = video.with_suffix(".html")
    stages = ["áo đỏ", "</div><script>run()</script>"]
    gallery.write_review(video, stages, result, output)
    html = output.read_text(encoding="utf-8")
    assert "áo đỏ" in html and "&lt;script&gt;" in html and "<script>" not in html
    assert "00:00.530" in html and "00:01.650" not in html
    assert "Frame unavailable" in html and "data:image/jpeg;base64," in html
    assert "default-src 'none'" in html and str(video.parent) not in html
    with pytest.raises(ValueError, match="new .html"):
        gallery.write_review(video, stages, result, output)
    assert output.read_text(encoding="utf-8") == html
    with pytest.raises(ValueError, match="selected video"):
        gallery.write_review(
            video, stages, dict(result, video_id="00000"), output.with_name("x.html")
        )


def test_preview_never_substitutes_a_nearby_frame_for_the_actual_match():
    with pytest.raises(ValueError, match="missing"):
        gallery._previews([(1001, _Frame(1001))], {1000})
