"""Offline parity and cooperative wall-clock bounds for KIS verification."""

from __future__ import annotations

import io
import threading
from copy import deepcopy
from dataclasses import replace
from itertools import product
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from src.contracts import FrameRecord
from src.query.translator import QueryTextAdapter
from src.retrieval import color_filter
from src.retrieval.color_filter import AdvancedKISReranker, HSVColorVerifier
from src.retrieval.qa_media import CanonicalImageError, CanonicalImageResolver
from src.retrieval.spatial_rerank import ObjectDetection, ObjectEvidence, OrganizerObjectArchive


def _frame(index: int) -> FrameRecord:
    return FrameRecord(
        batch_id="vbs-v3c",
        video_id="00006",
        keyframe_ordinal=index + 1,
        source_frame_idx=index,
        pts=index,
        time_base="1/25",
        timestamp_ms=index * 40,
        fps_num=25,
        fps_den=1,
        shot_id="test",
        sampling_reasons=("reference",),
        image_uri=f"memory://frame/{index}",
        video_uri="memory://video",
        source_sha256="a" * 64,
        extractor_version="test:v1",
    )


def _reference(hsv: np.ndarray) -> dict[str, float]:
    # Independent scalar oracle including the neutral and pink exceptions.
    counts = dict.fromkeys(
        ("red", "blue", "green", "yellow", "purple", "black", "white", "pink"), 0
    )
    pixels = hsv.reshape(-1, 3).tolist()
    for hue, sat, val in pixels:
        if sat >= 70 and val >= 45:
            counts["red"] += hue <= 12 or hue >= 244
            counts["blue"] += 125 <= hue <= 180
            counts["green"] += 50 <= hue <= 112
            counts["yellow"] += 24 <= hue <= 48
            counts["purple"] += 181 <= hue <= 220
        counts["pink"] += sat >= 45 and val >= 90 and 221 <= hue <= 243
        counts["black"] += val <= 55
        counts["white"] += val >= 205 and sat <= 50
    return {name: count / len(pixels) for name, count in counts.items()}


@pytest.mark.parametrize("color", [False, True])
def test_mixed_prefetch_keeps_all_object_rows_and_possible_color_promotions(tmp_path, color):
    # A dog demotes MVK1 below three V3C frames tied on score. Source order is
    # deliberately reversed to expose taking the first two instead of sorting.
    frames = [
        replace(_frame(i), batch_id="vbs-mvk1" if i == 0 else "vbs-v3c")
        for i in range(5)
    ]
    candidates = [
        dict(batch_id=f.batch_id, video_id=f.video_id, source_frame_idx=f.source_frame_idx,
             score=1.0 if f.source_frame_idx == 0 else 0.8)
        for f in (frames[0], *reversed(frames[1:]))
    ]
    requested = []

    def get_frames(batch, keys):
        requested.extend((batch, i) for _, i in keys)
        return {k: frames[k[1]] for k in keys}

    repository = SimpleNamespace(get_frames=get_frames)
    archive = OrganizerObjectArchive(
        tmp_path / "test.zip", allowed_root=tmp_path, batch_id="vbs-mvk1"
    )
    dog = ObjectEvidence("ready", (ObjectDetection("dog", .9, (.1, .1, .6, .6)),))
    archive.get = lambda f: dog if f.batch_id == "vbs-mvk1" else ObjectEvidence("not_applicable")
    query = QueryTextAdapter().prepare("a red car without a dog" if color else "a car without a dog")
    colors = SimpleNamespace(ratio=lambda f, color, box: (0.65, False), diagnostics={})

    def run(objects):
        rerank = AdvancedKISReranker(
            repository, objects, colors, spatial_depth=5, color_depth=2, verification_budget_ms=500
        )
        result = rerank(query, candidates)
        assert rerank.last_diagnostics["state"] == "ready"
        assert result[-1]["negation_penalty_applied"] is True
        if color:
            assert [f["source_frame_idx"] for f in result[:2]] == [1, 2]
            assert all(f["color_score"] == 0.65 for f in result[:2])
        return result

    # A custom provider can serve any batch. It must use the general path.
    reference = run(SimpleNamespace(get=archive.get, diagnostics={}))
    assert len(requested) == len(candidates)
    requested.clear()
    assert run(archive) == reference
    expected = [("vbs-mvk1", 0)]
    if color:
        expected += [("vbs-v3c", 1), ("vbs-v3c", 2)]
    assert sorted(requested) == expected


def test_missing_color_row_falls_back_once_without_looking_up_the_tail(tmp_path):
    calls = []
    archive = OrganizerObjectArchive(
        tmp_path / "test.zip", allowed_root=tmp_path, batch_id="vbs-mvk1"
    )

    def missing(batch, video, frame):
        calls.append((batch, video, frame))
        return None

    rerank = AdvancedKISReranker(
        SimpleNamespace(get_frames=lambda batch, keys: {}, get_frame=missing),
        archive,
        SimpleNamespace(diagnostics={}),
        spatial_depth=2,
        color_depth=1,
        verification_budget_ms=500,
    )
    source = [
        dict(batch_id="vbs-v3c", video_id="00006", source_frame_idx=i, score=1.0 - i / 10)
        for i in range(2)
    ]
    result = rerank(QueryTextAdapter().prepare("a red car"), source)
    assert calls == [("vbs-v3c", "00006", 0)]
    assert result[0]["color_rerank_state"] == "inconclusive"
    assert [v["score"] for v in result] == [1.0, 0.9]


def test_all_hue_bins_and_saturation_value_boundaries() -> None:
    hsv = np.array(
        list(
            product(
                range(256),
                [0, 44, 45, 50, 51, 69, 70, 255],
                [0, 44, 45, 55, 56, 89, 90, 204, 205, 255],
            )
        ),
        dtype=np.uint8,
    ).reshape(256, -1, 3)
    # Check individual hues so moving the edges of a band cannot cancel out.
    for row in hsv:
        region = row[None, ...]
        assert HSVColorVerifier._descriptor(region) == _reference(region)


def test_color_job_reuses_only_the_current_approved_path(tmp_path, monkeypatch):
    path = tmp_path / "frame.png"
    Image.new("RGB", (33, 24), "red").save(path)
    frame = replace(_frame(0), image_uri=str(path))
    resolver = CanonicalImageResolver((tmp_path,))
    approved = resolver._approved_path
    calls = []

    def checked(uri):
        calls.append(uri)
        return approved(uri)

    monkeypatch.setattr(resolver, "_approved_path", checked)
    verifier = HSVColorVerifier(resolver)
    assert verifier._load(frame, None)[None][0]["red"] == 1.0
    assert calls == [frame.image_uri]
    # A second source revision at the same URI still requires root validation.
    Image.new("RGB", (40, 26), "blue").save(path)
    changed = replace(frame, extractor_version="test:v2")
    assert verifier._load(changed, None)[None][0]["blue"] == 1.0
    assert calls == [frame.image_uri] * 2


def test_local_replacement_during_probe_cannot_poison_normalized_cache(tmp_path, monkeypatch):
    path = tmp_path / "frame.png"
    original = tmp_path / "original.png"
    alternate = tmp_path / "alternate.png"
    Image.new("RGB", (33, 24), "red").save(path)
    Image.new("RGB", (40, 26), "blue").save(alternate)
    frame = replace(_frame(0), image_uri=str(path))
    resolver = CanonicalImageResolver((tmp_path,))
    cached = resolver._cached_image

    def swap(key):
        if alternate.exists():
            path.rename(original)
            alternate.rename(path)
        return cached(key)

    monkeypatch.setattr(resolver, "_cached_image", swap)
    with pytest.raises(CanonicalImageError, match="changed"):
        resolver.resolve(frame)
    assert not resolver._images
    assert resolver.resolve(frame).width == 40


def test_twelve_frames_reuse_center_pixels_with_bounded_request_storage() -> None:
    rng = np.random.default_rng(37)
    pixels = rng.integers(0, 256, size=(33, 45, 3), dtype=np.uint8)
    encoded = io.BytesIO()
    Image.fromarray(pixels).save(encoded, "PNG")
    calls = []

    def resolve(frame: FrameRecord) -> SimpleNamespace:
        calls.append(frame.source_frame_idx)
        return SimpleNamespace(data=encoded.getvalue())

    verifier = HSVColorVerifier(SimpleNamespace(resolve=resolve))
    verifier.begin_request()
    center = (2 / 7, 2 / 7, 5 / 7, 5 / 7)
    # Crop RGB first as in the previous implementation, including ceil rounding.
    crop = Image.fromarray(pixels).crop((12, 9, 33, 24))
    expected = _reference(np.asarray(crop.convert("HSV")))
    for index in range(12):
        frame = _frame(index)
        verifier.ratios(frame, box=None)
        assert verifier.ratios(frame, box=center) == (expected, False)
        assert len(verifier._request.images) <= 8
    assert calls == list(range(12))
    verifier.ratios(_frame(0), box=(0, 0, 0.3, 0.3))
    assert calls[-1] == 0  # An evicted image is resolved for a fresh ROI.


@pytest.mark.parametrize(
    "elapsed,diagnostics_delay,phase,calls",
    [
        (0.019999, 0.0, None, 2),
        (0.020000, 0.0, None, 2),
        (0.020001, 0.0, "color_verification", 1),
        (0.005, 0.015001, "finalize", 2),
    ],
)
def test_verification_budget_across_regions_and_final_diagnostics(
    monkeypatch: pytest.MonkeyPatch,
    elapsed: float,
    diagnostics_delay: float,
    phase: str | None,
    calls: int,
) -> None:
    frame = _frame(0)
    clock = SimpleNamespace(now=0.0)
    monkeypatch.setattr(color_filter, "time", SimpleNamespace(perf_counter=lambda: clock.now))

    class Repository:
        def get_frames(self, batch, identities):
            assert batch == frame.batch_id and identities == [(frame.video_id, 0)]
            return {identities[0]: frame}

    class Colors:
        count = 0

        def ratio(self, frame, color, *, box):
            self.count += 1
            if box is None:
                clock.now += elapsed
            return 0.7, False

        @property
        def diagnostics(self):
            clock.now += diagnostics_delay
            return {}

    colors = Colors()
    rerank = AdvancedKISReranker(
        Repository(),
        SimpleNamespace(get=lambda frame: ObjectEvidence("not_applicable"), diagnostics={}),
        colors,
        spatial_depth=1,
        color_depth=1,
        verification_budget_ms=20,
    )
    source = [
        {
            "video_id": frame.video_id,
            "source_frame_idx": index,
            "batch_id": frame.batch_id,
            "score": 1 - index / 10,
            "evidence": [{"channel": "text"}],
        }
        for index in range(3)
    ]
    snapshot = deepcopy(source)
    result = rerank(QueryTextAdapter().prepare("a red car on the left"), source)
    assert colors.count == calls
    assert source == snapshot
    if phase is None:
        assert rerank.last_diagnostics["state"] == "ready"
        assert result[0]["color_rerank_state"] == "verified"
        assert result[0]["color_score"] == 0.7
    else:
        assert result == snapshot
        assert rerank.last_diagnostics["state"] == "deadline_exceeded"
        assert rerank.last_diagnostics["deadline_phase"] == phase


def test_failed_resolver_delay_is_included_and_reset_between_batches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = SimpleNamespace(now=0.0)
    monkeypatch.setattr(color_filter, "time", SimpleNamespace(perf_counter=lambda: clock.now))
    frame = _frame(0)
    calls = []

    def resolve(frame: FrameRecord) -> SimpleNamespace:
        calls.append(frame.source_frame_idx)
        clock.now += 0.024 if len(calls) == 1 else 0.003
        raise OSError("unavailable")

    rerank = AdvancedKISReranker(
        SimpleNamespace(get_frames=lambda batch, keys: {keys[0]: frame}),
        SimpleNamespace(get=lambda frame: ObjectEvidence("not_applicable"), diagnostics={}),
        HSVColorVerifier(SimpleNamespace(resolve=resolve)),
    )
    query = QueryTextAdapter().prepare("a red car on the left")
    candidates = [
        dict(batch_id=frame.batch_id, video_id=frame.video_id, source_frame_idx=0, score=1.0)
    ]
    assert rerank(query, candidates) == candidates
    assert rerank.last_diagnostics["state"] == "deadline_exceeded"
    times = rerank.last_diagnostics["stage_timings_ms"]
    assert times["color_resolve"] == pytest.approx(24.0)
    assert times["color"] >= times["color_resolve"]
    result = rerank(query, candidates)
    assert result[0]["color_rerank_state"] == "inconclusive"
    assert result[0]["score"] == 1.0
    assert rerank.last_diagnostics["stage_timings_ms"]["color_resolve"] == pytest.approx(3.0)
    assert calls == [0, 0]


@pytest.mark.parametrize("localized", [False, True])
def test_vbs_slow_image_never_blocks_search_or_leaks_partial_scores(tmp_path, localized):
    started, release, read_returned = threading.Event(), threading.Event(), threading.Event()
    calls = []
    frame = replace(_frame(0), image_uri=str(tmp_path / "red.png"))
    Image.new("RGB", (55, 42), (255, 0, 0)).save(frame.image_uri)

    class SlowMedia(CanonicalImageResolver):
        def resolve(self, value):
            calls.append(value)
            started.set()
            release.wait(3)
            image = super().resolve(value)
            read_returned.set()
            return image

    repo = SimpleNamespace(get_frames=lambda batch, keys: {keys[0]: frame})
    evidence = ObjectEvidence("not_applicable")
    if localized:
        evidence = ObjectEvidence("ready", (ObjectDetection("car", .9, (.2, .1, .8, .6)),))
    objects = SimpleNamespace(get=lambda frame: evidence, diagnostics={})
    colors = HSVColorVerifier(SlowMedia((tmp_path,)))
    rerank = AdvancedKISReranker(repo, objects, colors, spatial_depth=1, color_depth=1)
    query = QueryTextAdapter().prepare("a red car on the left")
    source = [dict(batch_id=frame.batch_id, video_id=frame.video_id, source_frame_idx=0, score=.5)]
    original = deepcopy(source)
    try:
        assert rerank(query, source) == original
        assert started.wait(1) and not read_returned.is_set()
        assert rerank.last_diagnostics["state"] == "deadline_exceeded"
        # Identical requests share one read even while the first is still blocked.
        assert rerank(query, source) == original
        assert calls == [frame]
        release.set()
        assert read_returned.wait(1)
        rerank.verification_budget_ms = 1000  # avoid using scheduler speed as a correctness oracle
        result = rerank(query, source)
        assert result[0]["color_rerank_state"] == "verified"
        assert result[0]["score"] > original[0]["score"]
        assert source == original and calls == [frame]
    finally:
        release.set()
        colors.close(wait=True)


@pytest.mark.parametrize("background", [False, True])
def test_vbs_cold_head_warms_all_frames_concurrently_and_bounds_pending_work(tmp_path, background):
    blocked, release = threading.Event(), threading.Event()
    frames = [replace(_frame(i), image_uri=str(tmp_path / f"{i}.png")) for i in range(3)]
    for frame in frames:
        Image.new("RGB", (16, 16), (255, 0, 0)).save(frame.image_uri)
    calls = []

    class Media(CanonicalImageResolver):
        def resolve(self, frame):
            calls.append(frame.source_frame_idx)
            if len(calls) == 2:
                blocked.set()
            release.wait(2)
            return super().resolve(frame)

    colors = HSVColorVerifier(Media((tmp_path,)))
    evidence = ObjectEvidence("not_applicable")
    if background:
        evidence = ObjectEvidence("ready", (ObjectDetection("tree", .95, (.2, .1, .8, .6)),))
    rerank = AdvancedKISReranker(
        SimpleNamespace(get_frames=lambda batch, keys: {k: frames[k[1]] for k in keys}),
        SimpleNamespace(get=lambda frame: evidence, diagnostics={}),
        colors,
        spatial_depth=2,
        color_depth=2,
        color_workers=2,
    )
    source = [
        dict(batch_id=f.batch_id, video_id=f.video_id, source_frame_idx=i, score=1 - i / 5)
        for i, f in enumerate(frames)
    ]
    query = QueryTextAdapter().prepare("a red car")
    try:
        assert rerank(query, source) == source
        assert blocked.wait(1)
        assert rerank(query, source[2:]) == source[2:]
        assert rerank.last_diagnostics["reason_code"] == "color_busy"
        assert sorted(calls) == [0, 1]
    finally:
        release.set()
        colors.close(wait=True)


def test_local_timeout_from_resolver_is_inconclusive_and_not_cached(tmp_path):
    frame = replace(_frame(0), image_uri=str(tmp_path / "frame.png"))
    Image.new("RGB", (24, 24), (255, 0, 0)).save(frame.image_uri)
    calls = []

    class FlakyMedia(CanonicalImageResolver):
        def resolve(self, frame):
            calls.append(frame)
            if len(calls) == 1:
                raise TimeoutError("image unavailable")
            return super().resolve(frame)

    colors = HSVColorVerifier(FlakyMedia((tmp_path,)))
    rerank = AdvancedKISReranker(
        SimpleNamespace(get_frames=lambda batch, keys: {keys[0]: frame}),
        SimpleNamespace(get=lambda frame: ObjectEvidence("not_applicable"), diagnostics={}),
        colors,
        verification_budget_ms=1000,
    )
    source = [dict(batch_id=frame.batch_id, video_id=frame.video_id, source_frame_idx=0, score=.5)]
    query = QueryTextAdapter().prepare("a red car")
    try:
        # No box for a neutral color. Never queue a background read in this case.
        rerank(QueryTextAdapter().prepare("a white car"), source)
        assert not calls
        result = rerank(query, source)
        assert result[0]["color_rerank_state"] == "inconclusive"
        assert result[0]["score"] == .5
        assert rerank(query, source)[0]["color_rerank_state"] == "verified"
        assert rerank(query, source)[0]["color_rerank_state"] == "verified"
        assert calls == [frame, frame]
    finally:
        colors.close(wait=True)
