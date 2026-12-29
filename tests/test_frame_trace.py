"""Offline diagnostics must explain decisions without changing retrieval."""

import json
from collections import Counter

import numpy as np
import pytest

from scripts.replay_vbs_diversity import replay_trace
from src.retrieval.batch_scope import B01, B02, BATCHES
from src.retrieval.frame_trace import FrameTrace
from src.retrieval.fusion import diversify, frame_identity_key
from src.retrieval.textual_kis import DenseChannel, LexicalChannel, TextualKISPipeline


def _frame(i, video="v", *, ms=None, shot=None, batch="vbs-v3c"):
    return dict(
        batch_id=batch, video_id=video, source_frame_idx=i, timestamp_ms=ms, shot_id=shot, score=0.1
    )


class _Store:
    def __init__(self, items):
        self.items = items

    def search(self, query, *, top_k, filters=None):
        return [dict(item) for item in self.items[:top_k]]


def test_federated_trace_preserves_local_ranks_and_b02_ordinal_collisions():
    class Scoped:
        def search(self, query, *, top_k, filters):
            (batch,) = filters["batch_id"]
            return [
                dict(_frame(10, ms=100, batch=batch), keyframe_ordinal=ordinal)
                for ordinal in ([1, 2] if batch == B02 else [1])
            ]

    pipeline = TextualKISPipeline(dense_channels=[DenseChannel("organizer_clip", None, Scoped())])
    trace = FrameTrace()
    hits = pipeline.search(
        {"original_text": "bicycle", "batch_filters": BATCHES},
        limit=2,
        query_vectors={"organizer_clip": np.array([1.0, 0.0])},
        frame_trace=trace,
    )
    assert [h["batch_id"] for h in hits] == [B01, B02]
    assert len(trace.frames) == trace.input_count == 3 and trace.policy["limit"] == 2
    assert trace.frames[("v", 10)]["stages"]["batch_merge"]["rank"] == 1
    assert trace.frames[(B02, "v", 1)]["stages"]["batch_merge"]["rank"] == 2
    assert trace.frames[(B02, "v", 2)]["stages"]["diversity"]["rank"] == 2
    assert "batch_merge" not in trace.frames[(B02, "v", 2)]["stages"]


def test_complete_trace_is_opt_in_and_reconciles_weighted_channels():
    frames = [_frame(0), _frame(1), _frame(1), _frame(2), _frame(3)]
    frames.extend(_frame(i, str(i)) for i in range(4, 44))
    pipeline = TextualKISPipeline(
        dense_channels=[DenseChannel("visual", None, _Store(frames))],
        lexical_channels=[
            LexicalChannel("ocr", _Store([_frame(1)])),
            LexicalChannel("metadata", _Store([{"video_id": "4", "batch_id": "vbs-v3c"}])),
        ],
        temporal_windows_ms=(),
    )
    request = {"original_text": "yellow bicycle", "batch_filters": ["vbs-v3c"]}
    args = {"query_vectors": {"visual": np.array([1.0, 0.0])}, "limit": 26}
    plain = pipeline.search(request, **args)
    bounded = pipeline.last_rank_trace
    trace = FrameTrace()
    hits = pipeline.search(request, frame_trace=trace, **args)
    assert not pipeline.last_channel_errors
    assert hits == plain and pipeline.last_rank_trace == bounded
    assert len(bounded["diversity"]) == 20 and len(trace.frames) == 44
    assert "frame_trace" not in pipeline.last_query_processing
    zero = trace.frames[("vbs-v3c", "v", 0)]
    assert zero["channels"]["visual"]["retrieved_rank"] == 1 and not zero["stages"]
    one = trace.frames[("vbs-v3c", "v", 1)]
    assert set(one["channels"]) == {"visual", "ocr"}
    assert one["channels"]["visual"]["rrf_rank"] == 1
    assert one["channels"]["visual"]["retrieved_rank"] == 2
    assert trace.frames[("vbs-v3c", "v", 2)]["channels"]["visual"]["rrf_rank"] == 3
    assert trace.frames[("vbs-v3c", "v", 3)]["decisions"][0]["reason"] == "video_quota"
    boosted = trace.frames[("vbs-v3c", "4", 4)]["stages"]
    assert boosted["metadata"]["score"] == pytest.approx(boosted["rrf"]["score"] * 1.15)
    assert boosted["metadata"]["boost"] == 1.15
    assert trace.frames[("vbs-v3c", "43", 43)]["decisions"][0]["reason"] == "limit"
    for row in trace.frames.values():
        if "rrf" in row["stages"]:
            expected = sum(c["weight"] / (c["k"] + c["rrf_rank"]) for c in row["channels"].values())
            assert row["stages"]["rrf"]["score"] == pytest.approx(expected)
    for i, hit in enumerate(hits, 1):
        assert trace.frames[frame_identity_key(hit)]["stages"]["diversity"]["rank"] == i
    exported = json.dumps(list(trace.frames.values()), allow_nan=False)
    assert "yellow bicycle" not in exported
    with pytest.raises(ValueError, match="fresh"):
        pipeline.search(request, frame_trace=trace, **args)


@pytest.mark.parametrize(
    ("ms", "shot", "expected"),
    [
        (2999, "a", "temporal_gap"),
        (3000, "a", "selected"),
        (2999, None, "temporal_gap"),
        (2999, "b", "selected"),
        (None, "a", "selected"),
    ],
)
def test_gap_is_strict_and_shot_aware(ms, shot, expected):
    frames = [_frame(1, ms=0, shot="a"), _frame(2, ms=ms, shot=shot)]
    decisions = []
    assert diversify(frames, decisions=decisions) == diversify(frames)
    assert decisions[1]["reason"] == expected
    if expected == "temporal_gap":
        assert decisions[1] == dict(reason=expected, gap_ms=2999, minimum_ms=3000, conflict_rank=1)


def test_decisions_include_early_rejections_late_quota_duplicates_and_unvisited_tail():
    frames = [_frame(1), _frame(1), _frame(2), _frame(3), _frame(1, batch="vbs-mvk1")]
    frames += [_frame(1, video=str(i)) for i in range(17)]
    frames += [_frame(i) for i in range(4, 8)] + [_frame(1, "w"), _frame(1, "u")]
    log = []
    hits = diversify(frames, limit=24, decisions=log)
    assert len(log) == len(frames)
    assert [d["reason"] for d in log[:5]] == [
        "selected",
        "duplicate",
        "selected",
        "video_quota",
        "selected",
    ]
    assert log[3]["quota"] == 2 and log[-3] == {"reason": "video_quota", "quota": 5}
    assert log[-1] == {"reason": "limit"}
    assert Counter((h["batch_id"], h["video_id"]) for h in hits[:20]).most_common(1)[0][1] == 2
    assert [
        h["source_frame_idx"] for h in hits if (h["batch_id"], h["video_id"]) == ("vbs-v3c", "v")
    ] == [1, 2, 4, 5, 6]
    trace = FrameTrace()
    trace.diversity(frames, log)
    assert len(trace.frames[("vbs-v3c", "v", 1)]["decisions"]) == 2
    assert len(trace.frames[("vbs-mvk1", "v", 1)]["decisions"]) == 1


def test_full_replay_keeps_cutoff_tail_and_checks_all_decisions():
    rows = [_frame(i, ms=900 * i, shot=str(i)) for i in range(1, 5)]
    rows.extend(_frame(1, video=str(i), ms=0) for i in range(19))
    rows += [_frame(5, ms=4900), _frame(6, ms=5900), _frame(1, video="tail", ms=5)]
    log = []
    hits = diversify(rows, limit=22, decisions=log)
    trace = FrameTrace(
        policy=dict(
            limit=22, min_separation_ms=3000, early_cutoff=20, early_per_video=2, late_per_video=5
        )
    )
    trace.diversity(rows, log)
    trace.stage("diversity", hits)
    exported = json.loads(json.dumps(trace.export()))
    arms = replay_trace(exported)
    assert arms["baseline"] == arms["no_gap"]
    assert arms["baseline"][1]["source_frame_idx"] == 2
    assert arms["gap_all_shots"][1]["video_id"] == "0"
    assert arms["quota3"][2]["source_frame_idx"] == 3
    assert arms["baseline"][-1]["video_id"] == "v"
    assert arms["quota2_all"][-1]["video_id"] == "tail"
    exported["frames"][2]["decisions"][0]["reason"] = "limit"
    with pytest.raises(ValueError, match="disagrees"):
        replay_trace(exported)
    exported["frames"].pop()
    with pytest.raises(ValueError, match="Missing"):
        replay_trace(exported)
