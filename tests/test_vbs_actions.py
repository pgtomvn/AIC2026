"""Offline checks for the separate CLIP space and per-action KIST review."""

from __future__ import annotations

import json

import numpy as np
import pytest

from scripts.prepare_visione_kist import align, sample_ids
from src.evaluation.vbs_actions import read_actions, score_actions
from src.evaluation.vbs_archive import ReplayTask
from src.evaluation.vbs_replay import evaluate
from src.evaluation.vbs_search import Rankings, interleave_visual, visual_rankings
from src.evaluation.vbs_visione import VisioneTextEncoder
from src.query.vbs_decomposition import Decomposition
from src.retrieval.vbs_hints import VideoMatch

VID = "00001"
TEXT = "run then jump then land"
PHRASES = ("run", "jump", "land")
TASK = ReplayTask(2026, "name", "KIST", True, ((0, TEXT),), frozenset({VID}), (100, 4000))


def _raw():
    return {
        "cases": [
            {
                "task": "name",
                "video_id": VID,
                "actions": [
                    {"phrase": "run", "times_ms": [200, 300]},
                    {"phrase": "jump", "times_ms": []},
                    {"phrase": "land", "times_ms": [3500]},
                ],
            }
        ]
    }


def test_join_visione_subshots_and_lexical_order():
    lines = "id_visione\tmiddletime\n1\t0.456\n2_1\t1.1\n10\t3.000\n"
    ids = ["00001_1", "00001_10", "00001_2_1"]
    features = np.repeat(np.array([[1], [10], [2]], dtype=np.float32), 1024, axis=1)
    frames, mat = align(VID, lines, ids, features)
    assert [f["timestamp_ms"] for f in frames] == [456, 1100, 3000]
    assert list(mat[:, 0]) == [1, 2, 10]
    for bad in (ids[:2] + ids[:1], ids[:2] + ["00002_2_1"]):
        with pytest.raises(ValueError):
            align(VID, lines, bad, features)
    for bad in (lines.replace("1.1", "0.1"), lines.split("10")[0]):
        with pytest.raises(ValueError):
            align(VID, bad, ids, features)
    with pytest.raises(ValueError):
        align(VID, lines, ids, features[:, :768])


def test_sample_reproducible_and_local_model_is_lazy(tmp_path):
    sample = sample_ids({"00001", "16000"}, 12)
    assert len(sample) == 12 and {"00001", "16000"} <= sample
    assert sample == sample_ids({"16000", "00001"}, 12)
    with pytest.raises(ValueError):
        sample_ids({"22148"}, 12)
    model = VisioneTextEncoder(tmp_path)
    assert not list(tmp_path.iterdir())
    (tmp_path / "config.json").write_text("{}", encoding="utf8")
    with pytest.raises(ValueError, match="checkpoint"):
        model.encode_text_with_diagnostics("A boat")


@pytest.mark.parametrize(
    "field,value",
    [
        ("times_ms", [True]),
        ("times_ms", [5000]),
        ("times_ms", [300, 200]),
        ("phrase", "not revealed"),
    ],
)
def test_action_review_rejects_wrong_labels(field, value):
    data = _raw()
    data["cases"][0]["actions"][0][field] = value
    with pytest.raises(ValueError):
        read_actions(data, [TASK])


def test_action_review_requires_a_possible_chronological_alignment():
    data = _raw()
    data["cases"][0]["actions"][-1]["times_ms"] = [100, 200]
    with pytest.raises(ValueError, match="chronological"):
        read_actions(data, [TASK])
    data["cases"][0]["actions"][-1]["times_ms"] = [100, 300]
    assert read_actions(data, [TASK])[0].times[-1] == (100, 300)
    data["cases"][0]["video_id"] = [VID]
    with pytest.raises(ValueError, match="mismatched"):
        read_actions(data, [TASK])


def test_action_review_rejects_unmatched_timeline_and_duplicate_tasks():
    data = _raw()
    cases = read_actions(data, [TASK])
    data["cases"] *= 2
    with pytest.raises(ValueError):
        read_actions(data, [TASK])
    rankings = Rankings({VID}, {}, timelines={VID: np.array([200, 3500])})
    with pytest.raises(ValueError, match="timeline"):
        score_actions(cases, rankings)


def test_missing_predictions_are_misses_and_reversed_times_follow_action():
    cases = read_actions(_raw(), [TASK])
    empty = VideoMatch("00002", (10, 20, 30))
    by_text = {"run": [VideoMatch(VID, (300,))], "jump": [], "land": []}
    r = Rankings(
        {VID},
        by_text,
        timelines={VID: np.array([200, 300, 2000, 3500])},
        pair_rankings={
            PHRASES: [empty, VideoMatch(VID, (200, 2000, 3500))],
            PHRASES[::-1]: [VideoMatch(VID, (300, 2000, 3500))],
        },
    )
    report = score_actions(cases, r)
    m = report["metrics"]
    assert report["unobservable"] == 1 and m["independent"]["scorable"] == 2
    assert m["independent"]["returned"] == m["independent"]["exact"] == 1
    assert m["full"]["within_1000ms"] == 2 and m["full"]["top1_within_1000ms"] == 0
    assert m["full_reversed"]["within_1000ms"] == 0
    assert report["rows"][0]["results"]["full_reversed"]["time_ms"] == 3500
    seq = report["sequences"]
    assert seq["full"]["all_visible_within_1000ms"] == 1
    assert seq["full"]["fully_labelled"] == seq["full"]["all_steps_within_1000ms"] == 0
    assert seq["independent"]["all_visible_within_1000ms"] == 0
    assert seq["full_reversed"]["all_visible_within_1000ms"] == 0
    raw = _raw()
    raw["cases"][0]["actions"][1]["times_ms"] = [2000]
    complete = score_actions(read_actions(raw, [TASK]), r)["sequences"]
    assert complete["full"]["fully_labelled"] == complete["full"]["all_steps_within_1000ms"] == 1


def test_visual_search_does_not_use_temporal_annotations(tmp_path):
    class Encoder:
        fingerprint = "test"

        def encode_text_with_diagnostics(self, text):
            return (np.eye(3)[[PHRASES.index(text)]] if text in PHRASES else np.ones((1, 3))), None

    for video in (VID, "00002"):
        item = {"video_id": video, "batch_id": "vbs-v3c"}
        meta = {
            **item,
            "model_fingerprint": "test",
            "vector_dimension": 3,
            "frames": [{**item, "timestamp_ms": t} for t in (200, 300, 2000, 3500)],
        }
        (tmp_path / (video + ".json")).write_text(json.dumps(meta), encoding="utf8")
        m = np.eye(3)[[0, 1, 1, 2]]
        np.save(tmp_path / (video + ".npy"), m if video == VID else m[::-1])
    decisions = {TEXT: Decomposition("ordered", ("run", "land"))}
    r = visual_rankings(
        [tmp_path], [TEXT], 10, Encoder(), decompositions=decisions, action_steps=[PHRASES]
    )
    assert r.pair_rankings[PHRASES][0].video_id == VID
    assert r.pair_rankings[PHRASES[::-1]][0].video_id == "00002"
    assert score_actions(read_actions(_raw(), [TASK]), r)["metrics"]["llm_pair"]["exact"] == 2


def test_federation_uses_ranks_and_preserves_sampling_gaps():
    left = Rankings(
        {VID, "00002"},
        {TEXT: [VideoMatch(VID, (10,)), VideoMatch("00002", (200,))]},
        timelines={VID: np.array([10, 5000]), "00002": np.array([200])},
    )
    right = Rankings(
        {"07602"}, {TEXT: [VideoMatch("07602", (600,))]}, timelines={"07602": np.array([600])}
    )
    both = interleave_visual(left, right, 3)
    assert [m.video_id for m in both.by_text[TEXT]] == [VID, "07602", "00002"]
    assert both.timelines["07602"].tolist() == [600]
    assert evaluate([TASK], both, 3)["tasks"][0]["frames_in_interval"] == 0
    assert evaluate([TASK], right, 3)["tasks"][0]["frames_in_interval"] is None
    with pytest.raises(ValueError, match="disjoint"):
        interleave_visual(left, left, 3)
    with pytest.raises(ValueError, match="queries"):
        interleave_visual(left, Rankings({"07602"}, {"other": []}), 3)
