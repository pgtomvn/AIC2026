"""Pure offline checks for the T-35 paired policy experiment."""

import numpy as np
import pytest

from scripts.evaluate_graph_policies import (
    ARMS,
    evaluate,
    experiment,
    prominent_vote,
    rerank,
    union,
)
from scripts.evaluate_siglip_relations import _index, paired
from src.graph.fusion import FusionWeights


@pytest.fixture
def trial():
    rows = [dict(video_id=f"v{i}", keyframe_ordinal=1, source_frame_idx=3) for i in range(7)]
    # A smaller but more confident fish above-left, a large one below-right.
    boxes = [
        ["v5", 1, 3, "Fish", 0.99, 0.1, 0.1, 0.2, 0.2],
        ["v5", 1, 3, "Person", 0.8, 0.4, 0.4, 0.6, 0.6],
        ["v5", 1, 3, "Fish", 0.7, 0.65, 0.65, 0.95, 0.95],
        ["v5", 1, 3, "Fish", 0.1, 0.0, 0.0, 0.5, 0.5],
        ["v6", 1, 3, "Fish", 0.9, 0.1, 0.1, 0.2, 0.2],
        ["v6", 1, 3, "Person", 0.9, 0.6, 0.6, 0.8, 0.8],
    ]
    graph = _index(rows, boxes)
    texts = ["fish left of person", "fish right of person"]
    prompts = [
        "fish swimming to the left of the person",
        "fish swimming to the right of the person",
    ]
    scores = np.tile(np.linspace(0.8, 0.2, 7)[:, None], (1, 2))
    weights = FusionWeights()
    runs = paired(rows, boxes, scores, texts, weights, limit=6)
    return rows, graph, runs, prompts, weights


def test_bidirectional_and_large_pair_are_different_controls(trial):
    rows, g, runs, phrases, weights = trial
    left, right = experiment(g, runs, phrases, weights)
    for run in (left, right):
        assert run["votes"] == run["conflicting"] == [5]
        assert run["suppress"] == run["baseline"]
        assert all(sorted(run[arm]) == list(range(6)) for arm in ARMS)
    assert left["prominent_votes"] == []
    assert right["prominent_votes"] == [5]
    assert right["prominent"][0] == 5
    assert not prominent_vote(g, 1, "Person", "L")
    assert prominent_vote(g, 5, "Person", "B")
    assert not prominent_vote(g, 5, "Person", "A")
    with pytest.raises(ValueError, match="membership"):
        rerank(g, left["baseline"], [6], weights)


def test_drift_and_wrong_phrasing_rejected(trial):
    _, graph, runs, phrases, weights = trial
    with pytest.raises(ValueError, match="Prompt relation"):
        experiment(graph, runs, phrases[::-1], weights)
    runs[0]["graph"].reverse()
    with pytest.raises(ValueError, match="reference rank"):
        experiment(graph, runs, phrases, weights)


def test_near_alignment_does_not_support_either_direction():
    boxes = [
        ["v", 1, 3, "Fish", 0.98, 0.1, 0.36, 0.2, 0.56],
        ["v", 1, 3, "Person", 0.9, 0.4, 0.4, 0.6, 0.6],
    ]
    g = _index([dict(video_id="v", keyframe_ordinal=1, source_frame_idx=3)], boxes)
    assert not prominent_vote(g, 0, "Person", "L") and not prominent_vote(g, 0, "Person", "R")


def test_one_label_per_card_and_joint_uncertainty_bounds(trial):
    rows, g, runs, phrases, weights = trial
    runs = experiment(g, runs, phrases, weights)
    cards = union(rows, runs)
    assert {c["frame"] for c in cards} == set(range(6))
    assert cards == union(rows, runs[::-1])
    labels = [
        dict(id=c["id"], x="?", y="?") if c["frame"] == 5 else dict(id=c["id"], x="X", y="X")
        for c in cards
    ]
    metrics = evaluate(runs, cards, labels)
    # A single unknown can only count once on the horizontal axis.
    assert metrics["graph"]["versus"]["baseline"] == dict(delta=0, lower=0, upper=1)
    assert metrics["prominent"]["versus"]["graph"] == dict(delta=0, lower=-1, upper=0)
    assert metrics["suppress"]["versus"]["graph"] == dict(delta=0, lower=-1, upper=0)
    with pytest.raises(ValueError, match="exactly one"):
        evaluate(runs, cards, labels[:-1])
    for row in labels:
        if row["x"] == "?":
            row.update(x="R", y="B")
    metrics = evaluate(runs, cards, labels)
    assert metrics["graph"]["opposite5"] == metrics["prominent"]["correct5"] == 1
    assert metrics["prominent"]["opposite5"] == 0
    assert metrics["suppress"]["correct5"] == 0
