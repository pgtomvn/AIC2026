"""Offline invariants for the VBS temporal graph experiment."""

import pytest

from src.evaluation.vbs_temporal_graph import Candidate, build_speech_graph
from src.graph.topic_graph import AsrSegment


def test_next_and_reverse_discriminate_identical_bags_of_words():
    segments = [
        AsrSegment(v, i * 1000, (i + 1) * 1000, text)
        for v, words in (("b", ("dog", "cat")), ("a", ("cat", "dog")))
        for i, text in enumerate(words)
    ]
    graph = build_speech_graph(reversed(segments), {"b": [2000, 0], "a": [0, 2000]})
    assert graph.edges == {(0, 1), (2, 3)}
    candidates = [Candidate(v, (1, 2)) for v in ("b", "a", "missing")]

    def order(mode):
        results = graph.rerank(["cat", "dog"], candidates, mode)
        assert results[-1].candidate == candidates[-1]
        assert results[0].candidate.times_ms == (0, 2000)
        return [r.candidate.video_id for r in results[:2]]

    assert order("forward") == order("time") == ["a", "b"]
    assert order("nodes") == order("reverse") == order("undirected") == ["b", "a"]
    assert graph.rerank(["dog", "cat"], candidates, "forward")[0].bonus == pytest.approx(0.25)


def test_invalid_intervals_ignored_but_unmapped_utterances_break_adjacency():
    segments = [
        AsrSegment("a", t, t + 100, s) for t, s in ((0, "café"), (5000, "pause"), (10000, "garden"))
    ]
    segments += [AsrSegment("a", 0, 0, "zero"), AsrSegment("a", 2, 4, " ")]
    g = build_speech_graph(segments, {"a": [10000, 0, 0]})
    assert g.frames_ms == (0, None, 10000)
    assert not g.edges
    candidates = [Candidate("a", (1, 2))]
    assert g.rerank(["CAFE\u0301", "garden"], candidates, "forward")[0].bonus == 0
    assert g.rerank(["café", "garden"], candidates, "time")[0].bonus == 0.25
    assert g.rerank(["café", "garden"], candidates, "time")[0].segments == (0, 2)


@pytest.mark.parametrize(
    ("ticks", "connected"), [([0], False), ([0, 30000], True), ([0, 30001], False)]
)
def test_frames_and_window_are_strict(ticks, connected):
    g = build_speech_graph(
        [AsrSegment("v", t, t + 10, "repeat") for t in [0, ticks[-1]]], {"v": ticks}
    )
    assert bool(g.edges) == connected
    path = g.rerank(["repeat", "repeat"], [Candidate("v", (12, 13))], "forward")[0]
    assert bool(path.support) == connected


def test_single_phrase_does_not_receive_edge_bonus_or_add_candidates():
    g = build_speech_graph(
        [AsrSegment("a", 0, 2000, "ice"), AsrSegment("b", 0, 100, "cream")],
        {"a": [2000, 0], "b": [0]},
    )
    candidates = [Candidate("a", (10,))]
    result = g.rerank(["ice"], candidates, "forward")
    assert result == g.rerank(["ice"], candidates, "reverse")
    assert result[0].candidate.times_ms == (0,)
    for q in ("cream", "the", "ice cherry chocolate vanilla"):
        assert g.rerank([q], candidates, "nodes")[0].candidate == candidates[0]
    with pytest.raises(ValueError):
        g.rerank(["cream"], candidates * 2, "nodes")
    with pytest.raises(ValueError):
        g.rerank(["cream", "ice"], candidates, "forward")
    with pytest.raises(ValueError):
        g.rerank(["cream"], candidates, "wrong")
