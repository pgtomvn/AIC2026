"""Offline checks for the selected-video review tool. No model or video decoder needed."""

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from scripts import refine_vbs_sequence as review


def _unit(index: int) -> np.ndarray:
    vector = np.zeros(768, dtype=np.float32)
    vector[index] = 1
    return vector


class _Encoder:
    fingerprint = "test"

    def encode_text(self, texts):
        assert texts == ["open", "pour", "close"]
        return np.stack([_unit(i) for i in range(3)])

    def encode_images(self, images):
        assert 1 <= len(images) <= 4
        return np.stack([_unit(image.getpixel((0, 0))) for image in images])


@pytest.fixture
def video(tmp_path: Path) -> Path:
    path = tmp_path / "01234.mp4"
    path.touch()
    payload = dict(batch_id="vbs-v3c", video_id=path.stem)
    metadata = dict(
        **payload,
        vector_dimension=768,
        model_fingerprint="test",
        frames=[dict(**payload, timestamp_ms=t) for t in (500, 2400)],
    )
    path.with_suffix(".json").write_text(json.dumps(metadata), encoding="utf-8")
    np.save(path.with_suffix(".npy"), np.stack([_unit(0), _unit(2)]))
    return path


def _run(path: Path, span: int = 1900) -> dict:
    return review.refine(
        path, ["open", "pour", "close"], encoder=_Encoder(), matrices=path.parent, max_span_ms=span
    )


def test_refine_uses_true_timestamps_and_prefers_indexed_ties(video, monkeypatch):
    def samples(source):
        assert source == video
        for t, i in [(500, 2), (1512, 1), (2500, 3), (3500, 3), (4500, 3)]:
            yield t, Image.new("L", (1, 1), i)

    monkeypatch.setattr(review, "_samples", samples)
    result = _run(video)
    assert result["video_id"] == "01234"
    assert result["review_only"] and result["sample_count"] == 5
    assert result["steps"] == [
        dict(stage_index=1, timestamp_ms=500, source="indexed"),
        dict(stage_index=2, timestamp_ms=1512, source="sample"),
        dict(stage_index=3, timestamp_ms=2400, source="indexed"),
    ]
    with pytest.raises(ValueError, match="No ordered chain"):
        _run(video, span=900)


def test_refine_returns_separate_occurrences_and_uses_english_queries(video, monkeypatch):
    class Variants(_Encoder):
        def encode_text(self, texts):
            assert texts[0] == "open, pour, close"
            return np.stack([_unit({"open": 0, "pour": 1, "close": 2}.get(t, 3)) for t in texts])

    def samples(_source):
        for position in (500, 5500, 10500):
            for i in range(3):
                yield position + i * 1000, Image.new("L", (2, 2), i)

    monkeypatch.setattr(review, "_samples", samples)
    result = review.refine(
        video,
        ["open", "pour", "close"],
        encoder=Variants(),
        matrices=video.parent,
        max_span_ms=2500,
        candidates=3,
        scoring="motion",
        trake_english=True,
    )
    assert result["review_only"] and result["trake_english"]
    assert result["steps"] == result["candidates"][0]["steps"]
    assert [c["rank"] for c in result["candidates"]] == [1, 2, 3]
    assert {c["steps"][0]["timestamp_ms"] for c in result["candidates"]} == {500, 5500, 10500}
    assert all("source_frame_idx" not in s for c in result["candidates"] for s in c["steps"])


def test_refine_rejects_duplicate_decode_times(video, monkeypatch):
    monkeypatch.setattr(
        review, "_samples", lambda _: ((500, Image.new("L", (1, 1))) for _ in range(3))
    )
    with pytest.raises(ValueError, match="increase"):
        _run(video)


def test_refine_rejects_bad_sources_before_decoding(video, monkeypatch):
    monkeypatch.setattr(review, "_samples", lambda _: pytest.fail("unexpected decode"))
    with pytest.raises(ValueError, match="MP4"):
        _run(video.with_suffix(".json"))
    with pytest.raises(ValueError, match="max_span_ms"):
        _run(video, span=0)
    metadata = json.loads(video.with_suffix(".json").read_bytes())
    metadata["model_fingerprint"] = "unrelated"
    video.with_suffix(".json").write_text(json.dumps(metadata), encoding="utf-8")
    with pytest.raises(ValueError, match="metadata"):
        _run(video)


@pytest.mark.parametrize("times", [[], [500]])
def test_refine_rejects_empty_or_truncated_video(video, times, monkeypatch):
    monkeypatch.setattr(review, "_samples", lambda _: ((t, Image.new("L", (1, 1))) for t in times))
    with pytest.raises(ValueError, match="coverage"):
        _run(video)


def test_fill_decodes_only_selected_rgb_and_reuses_video_cache(video, monkeypatch, tmp_path):
    calls = []

    class Frame:
        def __init__(self, t):
            self.t = t

        def to_image(self):
            calls.append(self.t)
            return Image.new("L", (2, 2), 1)

    def stream(_path):
        for t in [500, 1511, 2512, 3520, 4510]:
            yield t, Frame(t)

    monkeypatch.setattr(review, "_sample_frames", stream)
    cache = tmp_path / "features"
    params = dict(encoder=_Encoder(), matrices=video.parent, cache_dir=cache, sampling="gap-fill")
    first = review.refine(video, ["open", "pour", "close"], **params)
    assert calls == [3520, 4510]
    assert first["sample_count"] == 2
    assert first["review_only"] and first["sampling"] == "gap-fill"
    assert review.refine(video, ["open", "pour", "close"], **params) == first
    assert calls == [3520, 4510]
    video.write_bytes(b"changed")
    review.refine(video, ["open", "pour", "close"], scoring="state", **params)
    assert calls == [3520, 4510] * 2
    assert len(list(cache.glob("*.npz"))) == 2
    with pytest.raises(ValueError, match="uniform"):
        review.refine(video, ["open", "pour", "close"], scoring="motion", **params)


def test_fill_handles_fully_covered_and_changing_clocks(video, monkeypatch):
    passes = iter(([500, 1512, 2500], [500, 1512, 2500, 3512], [500, 1512, 2500]))
    monkeypatch.setattr(review, "_sample_frames", lambda _: ((t, None) for t in next(passes)))
    assert list(review._fill(video, [500, 2400])) == []
    with pytest.raises(ValueError, match="changed"):
        list(review._fill(video, [500, 2400]))


def test_indexed_mode_never_decodes_and_cannot_invent_steps(video, monkeypatch):
    monkeypatch.setattr(review, "_sample_frames", lambda _: pytest.fail("unexpected decode"))
    with pytest.raises(ValueError, match="No ordered chain"):
        review.refine(
            video,
            ["open", "pour", "close"],
            encoder=_Encoder(),
            matrices=video.parent,
            sampling="indexed",
        )


def test_compare_keeps_indexed_first_and_separates_overlapping_timings(video, monkeypatch):
    def stream(_path):
        for ms in (500, 1500, 2500, 3500, 4500):
            yield ms, type("Frame", (), {"to_image": lambda self: Image.new("L", (1, 1), 1)})()

    monkeypatch.setattr(review, "_sample_frames", stream)
    raw = json.loads(video.with_suffix(".json").read_text(encoding="utf-8"))
    last = raw["frames"][-1]
    last["timestamp_ms"] = 4500
    raw["frames"].insert(1, dict(last, timestamp_ms=700))
    video.with_suffix(".json").write_text(json.dumps(raw), encoding="utf-8")
    np.save(video.with_suffix(".npy"), np.stack([_unit(0), _unit(3), _unit(2)]))
    params = dict(encoder=_Encoder(), matrices=video.parent, candidates=3)
    stages = ["open", "pour", "close"]
    result = review.refine(video, stages, sampling="compare", **params)
    assert result["steps"] == review.refine(video, stages, sampling="indexed", **params)["steps"]
    assert result["sample_count"] > 0 and "candidates" not in result
    assert [o["sampling"] for o in result["review_options"]] == ["indexed", "gap-fill"]
    assert result["review_options"][1]["steps"][1]["source"] == "sample"
    assert result["review_options"][0]["steps"] == result["steps"]


def test_compare_deduplicates_whole_sequences_and_can_recover_an_empty_baseline():
    a, b, c = (1, 2), (3, 4), (4, 6)
    assert review.review_options([a, b], [a, c], limit=3) == [
        ("indexed", a),
        ("indexed", b),
        ("gap-fill", c),
    ]
    assert review.review_options([], [a, b], limit=1) == [("gap-fill", a)]
    with pytest.raises(ValueError):
        review.review_options([a], [b], limit=4)


def test_uniform_cache_detects_invalid_vectors(video, monkeypatch, tmp_path):
    def stream(_path):
        for ms, i in [(500, 0), (1500, 1), (2500, 2)]:
            yield ms, Image.new("L", (1, 1), i)

    monkeypatch.setattr(review, "_samples", stream)
    params = dict(encoder=_Encoder(), matrices=video.parent, cache_dir=tmp_path / "cache")
    stages = ["open", "pour", "close"]
    result = review.refine(video, stages, **params)
    monkeypatch.setattr(review, "_samples", lambda _: pytest.fail("unexpected decode"))
    assert review.refine(video, stages, **params) == result
    cache = next(params["cache_dir"].glob("*.npz"))
    with np.load(cache, allow_pickle=False) as data:
        records = dict(data)
    records["vectors"][0] = np.nan
    np.savez(cache, **records)
    with pytest.raises(ValueError, match="cached"):
        review.refine(video, stages, **params)


def test_variable_rate_clock_samples_true_pts_and_rejects_skipped_seconds(video, monkeypatch):
    import sys
    from contextlib import nullcontext
    from fractions import Fraction
    from types import SimpleNamespace

    ticks = [None, 0, 499, 511, 538, 1499, 1537, 2508]
    track = SimpleNamespace(thread_count=0)
    media = SimpleNamespace(
        streams=SimpleNamespace(video=[track]),
        decode=lambda stream: (SimpleNamespace(pts=t, time_base=Fraction(1, 1000)) for t in ticks),
    )
    decoder = SimpleNamespace(open=lambda *args, **kwargs: nullcontext(media))
    monkeypatch.setitem(sys.modules, "av", decoder)
    assert [t for t, _ in review._sample_frames(video)] == [511, 1537, 2508]
    ticks.append(4500)
    with pytest.raises(ValueError, match="missing timestamps"):
        list(review._sample_frames(video))
