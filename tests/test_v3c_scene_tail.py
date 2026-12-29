"""CPU-only coverage for the optional V3C Scene second pass."""

from types import SimpleNamespace

from src.retrieval.frame_trace import FrameTrace
from src.retrieval.fusion import ChannelRanking
from src.retrieval.textual_kis import TextualKISPipeline
from src.retrieval.v3c_scene_tail import revisit

V3C = "vbs-v3c"


def _frame(video, ms, batch=V3C):
    return dict(
        video_id=video,
        source_frame_idx=ms + 1,
        timestamp_ms=ms,
        keyframe_ordinal=ms + 1,
        batch_id=batch,
        shot_id=f"shot:{ms + 1}:{ms}-{ms + 900}",
        channel_ranks={"visual": 1},
    )


def _selection():
    return (
        [_frame("a", 10000), _frame("a", 20000)]
        + [_frame(str(i), 1000) for i in range(18)]
        + [_frame("a", 40000)]
        + [_frame(str(i), 1000) for i in range(20, 49)]
    )


def _crowded():
    selected = _selection()
    selected[1] = _frame("other", 0)
    selected[22:25] = [_frame("a", t) for t in (41000, 57000, 69000)]
    return selected


def test_moment_recovery_expands_speech_only_with_a_strong_anchor():
    baseline = _crowded()
    query = "a person discussing winter"
    assert revisit(query, [], baseline, _Repository()) is baseline
    hits = revisit(query, [], baseline, _Repository(), recover=True)
    assert hits[24]["evidence"][0]["channel"] == "asr"
    assert hits[:24] == baseline[:24]
    assert revisit(query, [], baseline, recover=True) is baseline
    baseline[0], baseline[-1] = baseline[-1], baseline[0]
    assert revisit(query, [], baseline, _Repository(), recover=True) is baseline


def test_recovery_repairs_close_pair_and_limits_total_changes():
    baseline = _crowded()
    baseline[-4:] = [_frame("c", i * 10000) for i in range(4)]
    candidates = [
        _frame("a", 42000), _frame("a", 80000, "vbs-mvk1"), _frame("a", 80000),
        *[_frame("new", t) for t in (0, 1000, 3000)],
    ]
    hits = revisit("an outdoor scene", candidates, baseline, recover=True)
    assert [i for i in range(50) if hits[i] != baseline[i]] == [22, 49]
    assert hits[22] == dict(candidates[2], rank=23)
    assert hits[49] == dict(candidates[3], rank=50)
    assert baseline[22]["timestamp_ms"] == 41000
    assert hits[:20] == baseline[:20]


def test_cluster_needs_three_distinct_visual_shots_and_a_redundant_slot():
    group = [_frame("new", t) for t in (2000, 3000, 4000)]
    selected = _selection()
    assert revisit("a scene", group, selected, recover=True) is selected
    full = _crowded()
    for last in (
        dict(group[2], shot_id=group[0]["shot_id"]), _frame("new", 9000), group[0],
        _frame("new", 4000, "vbs-lhe"), dict(group[2], channel_ranks={"asr": 1}),
    ):
        assert revisit("a scene", [*group[:2], last], full, recover=True) is full


def test_spatial_query_cannot_promote_unchecked_or_penalized_anchors():
    selected = _crowded()
    group = [_frame("new", t) for t in (2000, 3000, 4000)]
    assert revisit("left", group, selected, recover=True, spatial=True) is selected
    group[0]["spatial_rerank_state"] = "verified"
    hits = revisit("left", group, selected, recover=True, spatial=True)
    assert hits[24]["video_id"] == "new"
    group[0]["negation_penalty_applied"] = True
    assert revisit("left", group, selected, recover=True, spatial=True) is selected


def test_recovery_flag_affects_pipeline_fingerprint_only_when_enabled():
    def build(**kw):
        return TextualKISPipeline(interactive=kw, temporal_windows_ms=()).fingerprint

    assert build() == build(v3c_moment_recovery=True)
    assert build(v3c_scene_tail=True) == build(v3c_scene_tail=True, v3c_moment_recovery=False)
    assert build(v3c_scene_tail=True) != build(v3c_scene_tail=True, v3c_moment_recovery=True)


def test_late_slot_only_with_distinct_time_and_batch():
    baseline = _selection()
    candidates = [_frame("a", 29000, "vbs-lhe"), _frame("a", 32001), _frame("a", 27999)]
    assert revisit("a bicycle", candidates, baseline) is baseline
    candidates.extend([_frame("a", 28000), _frame("a", 50000)])
    hits = revisit("a bicycle", candidates, baseline)
    assert hits[:20] == baseline[:20] and hits[21:] == baseline[21:]
    assert hits[20] == dict(candidates[3], rank=21)
    assert baseline[20]["timestamp_ms"] == 40000
    assert revisit("a bicycle", candidates, baseline[:30]) == baseline[:30]


def test_swap_limit_and_no_unrelated_displacement():
    baseline = _selection()
    candidates = []
    for i, video in enumerate("bcd"):
        baseline[2 + 2 * i : 4 + 2 * i] = [_frame(video, 0), _frame(video, 10000)]
        baseline[40 + i] = _frame(video, 50000)
        candidates.append(_frame(video, 20000))
    hits = revisit("a bicycle", candidates, baseline)
    assert [i for i, (a, b) in enumerate(zip(baseline, hits)) if a != b] == [40, 41]


class _Repository:
    def iter_text_segments(self, *, kind, **kw):
        assert kind == "asr" and kw == dict(batch_id=V3C, video_id="a", index_ready_only=True)
        yield SimpleNamespace(
            kind=kind,
            batch_id=V3C,
            video_id="a",
            text_nfc="The winter sports.",
            start_ms=0,
            end_ms=4000,
            segment_id="speech-1",
        )

    def iter_frames(self, **kw):
        assert kw == dict(batch_id=V3C, video_id="a", index_ready_only=True)
        for shot in ("shot:1:-67-999", "shot:7:0-4000", "shot:1:-67-4200"):
            yield SimpleNamespace(**dict(_frame("a", 0), shot_id=shot))


def test_speech_uses_diversified_anchors_and_real_shot_overlap():
    baseline = _selection()
    # The first 20 inputs can come entirely from other videos.
    candidates = [_frame("z", i * 1000) for i in range(20)] + baseline
    query = "a person discussing winter, by a hill"
    hits = revisit(query, candidates, baseline, _Repository())
    assert hits[20]["shot_id"] == "shot:1:-67-4200"
    assert hits[20]["evidence"] == [
        dict(channel="asr", segment_id="speech-1", identity_method="shot_overlap")
    ]
    assert hits[20]["channel_ranks"] == {} and hits[20]["score"] == 0
    assert revisit(query, candidates, baseline) is baseline
    assert revisit(query, candidates + [_frame("a", 0)], baseline, _Repository()) is baseline
    assert revisit("a person explaining autumn", candidates, baseline, _Repository()) is baseline
    assert revisit("a person in winter", candidates, baseline, _Repository()) is baseline


def _pipeline(monkeypatch, enabled):
    p = TextualKISPipeline(interactive={"v3c_scene_tail": enabled}, temporal_windows_ms=())
    baseline = _selection()

    def collect(*args, frame_trace=None, **kw):
        hits = baseline[:2] + [_frame("a", 30000)] + baseline[2:]
        result = [ChannelRanking("visual", tuple(hits), 1.0)]
        if frame_trace:
            frame_trace.retrieved(result)
        return result

    monkeypatch.setattr(p, "_collect_rankings", collect)
    return p


def test_pipeline_preserves_original_trace_and_request_scope(monkeypatch):
    p = _pipeline(monkeypatch, True)
    old = _pipeline(monkeypatch, False)
    assert p.fingerprint != old.fingerprint
    request = dict(original_text="a bicycle", batch_filters=(V3C,))
    original = old.search(request, limit=50)
    trace = FrameTrace()
    hits = p.search(request, limit=50, frame_trace=trace)
    assert hits[:20] == original[:20] and hits[21:] == original[21:]
    assert hits[20]["timestamp_ms"] == 30000 and original[20]["timestamp_ms"] == 40000
    entry = trace.frames[V3C, "a", 30001]
    assert entry["decisions"][0]["reason"] == "video_quota"
    assert entry["stages"]["scene_tail"]["rank"] == 21
    for overrides in (
        dict(batch_filters=("vbs-lhe",)),
        dict(mode="visual_only"),
        dict(original_text='a bicycle "sale"'),
        dict(feedback_text="outside"),
        dict(temporal_mode="manual"),
    ):
        constrained = {**request, **overrides}
        assert p.search(constrained, limit=50) == old.search(constrained, limit=50)


def test_unavailable_asr_cannot_break_scene(monkeypatch):
    p = _pipeline(monkeypatch, True)

    def offline(**kw):
        raise OSError("unavailable")

    p.frame_resolver = SimpleNamespace(repository=SimpleNamespace(iter_text_segments=offline))
    request = dict(original_text="a person discussing winter", batch_filters=(V3C,))
    assert p.search(request, limit=50) == _pipeline(monkeypatch, False).search(request, limit=50)
    assert p.last_channel_errors["scene_tail"] == "OSError"


def test_quota_retry_cannot_bypass_constraint_verification(monkeypatch):
    p = _pipeline(monkeypatch, True)
    p.frame_resolver = SimpleNamespace(repository=_Repository())
    monkeypatch.setattr(p, "_verification_requested", lambda processing: True)

    def verify(processing, candidates, **kwargs):
        return [dict(row, checked=True) for row in candidates]

    monkeypatch.setattr(p, "_run_advanced_reranker", verify)
    request = dict(original_text="a person discussing winter", batch_filters=(V3C,))
    hits = p.search(request, limit=50)
    assert hits[20]["timestamp_ms"] == 30000
    assert all(row["checked"] for row in hits)


def test_moment_recovery_gated_by_verification_and_default(monkeypatch):
    p = _pipeline(monkeypatch, True)
    routed = []

    def capture(query, candidates, selected, repository, *, recover, spatial):
        routed.append((recover, spatial))
        return selected

    monkeypatch.setattr("src.retrieval.textual_kis.revisit_v3c", capture)
    request = dict(original_text="a bicycle", batch_filters=(V3C,))
    p.search(request, limit=50)
    p.interactive = {**p.interactive, "v3c_moment_recovery": True}
    p.search(request, limit=50)
    monkeypatch.setattr(p, "_verification_requested", lambda processing: True)
    p.search(request, limit=50)
    assert routed == [(False, False), (True, False), (False, True)]


def test_original_quota_swaps_consume_the_shared_budget():
    selected = _selection()
    selected[2:4] = [_frame("b", 0), _frame("b", 10000)]
    selected[21] = _frame("b", 40000)
    selected[-4:] = [_frame("c", i * 10000) for i in range(4)]
    candidates = [_frame("a", 30000), _frame("b", 20000)]
    candidates.extend(_frame("new", i * 1000) for i in range(3))
    hits = revisit("a bicycle", candidates, selected, recover=True)
    assert [i for i in range(50) if hits[i] != selected[i]] == [20, 21]
