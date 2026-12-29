"""Model-free replay of a bounded KIS trace against an in-memory frame ledger."""

import random
import sqlite3

import pytest

from scripts.replay_vbs_diversity import replay
from src.retrieval.fusion import diversify


@pytest.fixture
def ledger():
    db = sqlite3.connect(":memory:")
    db.execute(
        "create table canonical_frames(batch_id,video_id,source_frame_idx,keyframe_ordinal,timestamp_ms,shot_id,index_ready)"
    )
    yield db
    db.close()


def _response(db, videos):
    stream = []
    for n, v in enumerate([*videos, *range(100, 132)]):
        row = dict(
            batch_id="vbs-v3c",
            video_id=str(v),
            source_frame_idx=n,
            keyframe_ordinal=n + 1,
            timestamp_ms=100 * n,
            shot_id=f"s{n}",
        )
        db.execute("insert into canonical_frames values(?,?,?,?,?,?,1)", tuple(row.values()))
        stream.append(row)

    def trace(rows):
        return [
            dict(rank=i + 1, video_id=row["video_id"], source_frame_idx=row["source_frame_idx"])
            for i, row in enumerate(rows[:20])
        ]

    hits = diversify(stream, limit=50)
    payload = dict(
        hits=hits,
        query_processing=dict(rank_trace=dict(raw_refinement=trace(stream), diversity=trace(hits))),
    )
    return payload, stream


def _indices(arm):
    return [row["source_frame_idx"] for row in arm["hits"]]


def test_replays_saturated_prefix_and_its_unseen_tail(ledger):
    payload, _ = _response(ledger, [1] * 20)
    result = replay(payload, ledger)
    assert _indices(result["baseline"]) == [0, 1, *range(20, 28)]
    assert _indices(result["quota3_gap3000"]) == [0, 1, 2, *range(20, 27)]
    assert result["quota3_gap3000"] == result["quota3_gap0"]
    assert result["keep_first_three"] == result["quota3_gap3000"]
    assert result["retain_videos"] == result["baseline"]


def test_replacement_never_hides_a_video(ledger):
    payload, _ = _response(ledger, [1, 1, 1, 2, 3, 4, 5, 6, 7, 2, 8, *range(10, 19)])
    result = replay(payload, ledger)
    assert _indices(result["retain_videos"]) == [0, 1, 3, 4, 5, 6, 7, 8, 2, 10]
    assert result["retain_videos"]["videos"] == result["baseline"]["videos"]


def test_prefix_counterfactuals_match_an_unbounded_reference(ledger):
    rng = random.Random(32)
    for _ in range(25):
        ledger.execute("delete from canonical_frames")
        payload, stream = _response(ledger, [rng.randrange(6) for _ in range(48)])
        result = replay(payload, ledger)
        for quota in [2, 3, 5, 10]:
            counts = {}
            selected = []
            for i, r in enumerate(stream):
                v = r["video_id"]
                if counts.get(v, 0) < (quota if i < 20 else 2):
                    selected.append(r["source_frame_idx"])
                    counts[v] = counts.get(v, 0) + 1
                if len(selected) == 10:
                    break
            assert _indices(result[f"quota{quota}_gap3000"]) == selected

        def videos(arm):
            return {r["video_id"] for r in result[arm]["hits"]}

        assert videos("baseline") == videos("retain_videos")
        assert _indices(result["baseline"])[:8] == _indices(result["retain_videos"])[:8]


@pytest.mark.parametrize(
    "fault",
    [
        "tuple",
        "payload",
        "ambiguous",
        "mismatched",
        "clock",
        "repeat",
        "sequence",
        "prefix",
        "absent",
    ],
)
def test_rejects_untrustworthy_evidence(ledger, fault):
    payload, _ = _response(ledger, [1, 1, 1, *range(2, 19)])
    tr = payload["query_processing"]["rank_trace"]["raw_refinement"]
    if fault == "tuple":
        tr[0]["source_frame_idx"] = False
    elif fault == "payload":
        tr[0]["payload"] = dict(video_id="1", source_frame_idx=2)
        tr[0]["video_id"] = "other"
    elif fault == "ambiguous":
        ledger.execute("insert into canonical_frames values('vbs-mvk1','1',2,3,200,'s2',1)")
    elif fault == "mismatched":
        payload["hits"][0]["batch_id"] = "vbs-mvk1"
    elif fault == "clock":
        payload["hits"][0]["timestamp_ms"] = 8
    elif fault == "repeat":
        ledger.execute("update canonical_frames set shot_id='s1' where source_frame_idx=2")
    elif fault == "sequence":
        payload["hits"][0]["channel_ranks"] = {"temporal_sequence": 1}
    elif fault == "prefix":
        tr[0]["source_frame_idx"], tr[1]["source_frame_idx"] = 1, 0
    else:
        ledger.execute("delete from canonical_frames where source_frame_idx=2")
    with pytest.raises(ValueError):
        replay(payload, ledger)
