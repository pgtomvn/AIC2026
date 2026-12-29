"""No model, services or real images needed to exercise the paired reranker."""

from __future__ import annotations

import json

import numpy as np
import pytest

from scripts.evaluate_siglip_relations import blind_cards, frozen, grade, paired
from src.graph.fusion import FusionWeights


@pytest.fixture
def sample():
    rows = [
        dict(video_id=f"v{i}", keyframe_ordinal=1, source_frame_idx=100, timestamp_ms=500)
        for i in range(7)
    ]
    boxes = []
    for i in (5, 6):
        boxes.extend(
            [
                [f"v{i}", 1, 100, "Fish", 0.9, 0.0, 0.0, 0.2, 0.2],
                [f"v{i}", 1, 100, "Person", 0.8, 0.4, 0.4, 0.6, 0.6],
            ]
        )
    texts = ["fish left of person", "fish right of person"]
    scores = np.column_stack([np.linspace(0.9, 0.3, 7), np.linspace(0.4, 1.0, 7)])
    return rows, boxes, scores, texts, FusionWeights()


def test_only_siglip_candidates_vote_and_queries_have_independent_cosine_ranks(sample):
    left, right = paired(*sample, limit=6)
    assert left["baseline"] == list(range(6))
    assert left["votes"] == [5]  # no leakage of another perfect match outside top six
    assert left["graph"] == [5, 0, 1, 2, 3, 4]
    assert right["baseline"] == right["graph"] == list(range(6, 0, -1))
    assert right["votes"] == []
    assert not left["conflicting"]


def test_distinguish_two_fish_from_an_invalid_inverse_match(sample):
    sample[1].append(["v5", 1, 100, "Fish", 0.96, 0.8, 0.8, 1.0, 1.0])
    left, right = paired(*sample, limit=6)
    assert left["conflicting"] == right["conflicting"] == [5]


def test_blind_union_labels_axis_errors_and_missing_judgements(sample):
    rows = sample[0]
    runs = paired(*sample, limit=6)
    cards = blind_cards(rows, runs)
    assert cards == blind_cards(rows, runs[::-1])
    assert len(cards) == 7
    assert not any({"votes", "baseline", "graph", "direction", "query"} & c.keys() for c in cards)
    xy = [("R", "N"), ("N", "A"), ("X", "X"), ("?", "?"), ("N", "N"), ("L", "B"), ("X", "X")]
    labels = [dict(id=c["id"], x=xy[c["frame"]][0], y=xy[c["frame"]][1]) for c in cards]
    score = grade(runs, cards, labels)
    assert score["totals"]["improved"] == 1 and score["totals"]["worse"] == 0
    assert score["totals"]["baseline"]["correct5"] == 0
    assert score["totals"]["graph"]["correct5"] == 1
    assert score["queries"][0]["graph"]["opposite5"] == 1
    assert score["queries"][0]["graph"]["uncertain5"] == 1
    with pytest.raises(ValueError, match="Incomplete"):
        grade(runs, cards[1:], labels[1:])
    with pytest.raises(ValueError, match="exactly one"):
        grade(runs, cards, labels[1:])
    with pytest.raises(ValueError, match="Duplicate"):
        grade(runs, cards, labels + labels[:1])


@pytest.mark.parametrize("value", [float("nan"), float("inf"), 1.1])
def test_invalid_cosine_matrix(sample, value):
    sample[2][0, 0] = value
    with pytest.raises(ValueError, match="matrix"):
        paired(*sample, limit=6)


def test_duplicate_and_stale_frame_identity(sample):
    sample[0][0] = sample[0][1]
    with pytest.raises(ValueError, match="Duplicate image"):
        paired(*sample, limit=6)
    sample[0][0] = dict(sample[0][1], video_id="v0")
    sample[1][0][2] = 99
    with pytest.raises(ValueError, match="Unknown detection"):
        paired(*sample, limit=6)


def test_reject_tampered_inputs_before_loading_scores(tmp_path):
    (tmp_path / "lock.json").write_text(json.dumps({"frames.json": "0" * 64}))
    (tmp_path / "frames.json").write_text("[]")
    with pytest.raises(ValueError, match="Frozen input changed"):
        frozen(tmp_path)
