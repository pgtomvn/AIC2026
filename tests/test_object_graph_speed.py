"""Offline equivalence tests for the frame-local overlap filter."""

import numpy as np
import pytest

from src.graph.object_graph import (
    FrameRef,
    ObjectGraphIndex,
    _area,
    _distinct_detections,
    _intersection,
)


def _reference(order, boxes):
    kept = []
    for detection in order:
        for k in kept:
            intersection = _intersection(boxes[detection], boxes[k])
            union = _area(boxes[detection]) + _area(boxes[k]) - intersection
            if union > 0 and intersection / union >= 0.5:
                break
        else:
            kept.append(detection)
    return kept


@pytest.mark.parametrize("count", [0, 1, 2, 6, 7, 12, 31, 127, 128, 129, 150])
def test_overlap_matches_scalar_including_fallback_bounds(count):
    random = np.random.default_rng(35)
    for _ in range(4):
        corners = random.random((count, 2, 2), dtype=np.float32)
        boxes = np.sort(corners, axis=1).reshape(count, 4)
        order = random.permutation(count).tolist()
        assert _distinct_detections(order, boxes) == _reference(order, boxes)


def test_half_overlap_rounding_and_greedy_order():
    for extent, expected in (
        (np.nextafter(np.float32(0.5), np.float32(0)), True),
        (0.5, False),
        (0.500001, False),
    ):
        # B is suppressed by A. C overlaps B but not A and must survive.
        boxes = np.array(
            [
                [0, 0, 0.25, 0.5],
                [0, 0.15, 0.25, 0.65],
                [0, 0.3, 0.25, 0.8],
                [0.5, 0, 1, 1],
                [0.5, 0, 1, extent],
                [0, 0, 0, 0],
                [0, 0, 0, 0],
            ],
            dtype=np.float32,
        )
        order = list(range(len(boxes)))
        kept = _distinct_detections(order, boxes)
        assert kept == _reference(order, boxes)
        assert (4 in kept) == expected
        assert kept[:3] == [0, 2, 3]


def test_repeated_class_keeps_count_and_injective_assignments_local():
    graph = ObjectGraphIndex(
        "example",
        ["Fish"],
        [FrameRef("v", 1, 1), FrameRef("v", 2, 2)],
        np.array([0] * 8 + [1]),
        np.zeros(9),
        np.array([0.7] * 9),
        np.array([[0, x / 10, 0.1, (x + 1) / 10] for x in range(8)] + [[0, 0, 0.1, 0.1]]),
    )
    q = graph.parse("fish left of fish")
    a, b = graph.evaluate(0, q), graph.evaluate(1, q)
    assert a["score"] == 1 and b["score"] < 1
    assert len({n["detection_id"] for n in a["evidence"]["nodes"]}) == 2
    assert [n["count"] for n in a["evidence"]["nodes"]] == [8, 8]
    assert [n["count"] for n in b["evidence"]["nodes"]] == [1, 1]
