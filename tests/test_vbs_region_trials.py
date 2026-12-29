"""Counterfactual KIS replay must preserve the protected prefix and video coverage."""
from collections import Counter
from copy import deepcopy

import pytest

from scripts.replay_vbs_diversity import replay_trace
from src.retrieval.frame_trace import FrameTrace
from src.retrieval.fusion import diversify, frame_identity_key


def _row(video, ms=0, batch="vbs-v3c"):
    return dict(
        batch_id=batch, video_id=str(video), source_frame_idx=ms,
        timestamp_ms=ms, shot_id=f"shot-{ms}", score=1.0,
    )


def _trace(rows, limit=50):
    trace = FrameTrace()
    trace.policy = dict(
        limit=limit, early_cutoff=20, min_separation_ms=3000,
        early_per_video=2, late_per_video=5,
    )
    log = []
    after = diversify(rows, decisions=log, **trace.policy)
    trace.diversity(rows, log)
    trace.stage("diversity", after)
    return trace.export()


def _videos(rows):
    return Counter((r["batch_id"], r["video_id"]) for r in rows)


def _arms(rows):
    trace = _trace(rows)
    before = deepcopy(trace)
    assert "second_region" not in replay_trace(trace)
    arms = replay_trace(trace, regions=True)
    assert trace == before
    a, b, c = (arms[k] for k in ("baseline", "second_region", "retry_quota"))
    for arm in (b, c):
        assert len(arm) == len(set(map(frame_identity_key, arm))) == 50
        assert arm[:20] == a[:20]
        assert _videos(arm).keys() == _videos(a).keys()
    assert _videos(c) == _videos(a)
    return a, b, c


def test_second_region_uses_video_order_batch_and_distinct_tail_slots():
    rows = [_row(i) for i in range(48)] + [_row(47, 5000), _row(47, 9000)]
    rows += [
        _row(0, 9000, "vbs-mvk1"), _row(0, 7999), _row(2, 9000),
        _row(1, 11000), _row(0, 8000), _row(0, 13000),
    ]
    a, b, c = _arms(rows)
    assert [(r["video_id"], r["timestamp_ms"]) for r in b[-2:]] == [("0", 8000), ("1", 11000)]
    assert a[:48] == b[:48] and c == a


def test_second_region_never_drops_unique_video_or_uses_301st_candidate():
    rows = [_row(i) for i in range(50)]
    a, b, _ = _arms(rows + [_row(1, 15000)])
    assert a == b
    rows[-1] = _row(46, 20000)
    a, b, _ = _arms(rows + [_row(50+i) for i in range(250)] + [_row(1, 15000)])
    assert a == b


@pytest.mark.parametrize("gap,should_retry", [(7999, False), (8000, True)])
def test_retry_replaces_last_occurrence_only_if_far_from_all(gap, should_retry):
    rows = [_row(0), _row(0, 10000), _row(0, 30000)]
    rows += [_row(i) for i in range(1, 20)] + [_row(0, 30000+gap)] + [_row(i) for i in range(20, 48)]
    a, b, c = _arms(rows)
    assert b == a
    if should_retry:
        assert c[20]["timestamp_ms"] == 30000
        assert c[21] == a[20] and c[22:] == a[22:]
    else:
        assert c == a


def test_retry_skips_when_no_later_occurrence_and_never_uses_late_quota():
    rows = [_row(0), _row(0, 10000), _row(0, 20000)]
    rows += [_row(i) for i in range(1, 19)] + [_row(1, i * 10000) for i in range(1, 6)]
    rows += [_row(i) for i in range(19, 45)]
    a, _, c = _arms(rows)
    assert a == c


def test_regions_require_complete_baseline():
    with pytest.raises(ValueError, match="top 50"):
        replay_trace(_trace([_row(0)]), regions=True)
    with pytest.raises(ValueError, match="limit 50"):
        replay_trace(_trace([_row(i) for i in range(60)], limit=20), regions=True)
