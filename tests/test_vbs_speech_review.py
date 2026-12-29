"""Offline checks of phrase order, timestamps and the read-only CLI boundary."""

import sqlite3
from itertools import permutations

import pytest

from scripts.review_vbs_speech import review
from src.evaluation.vbs_temporal_graph import build_speech_graph, estimated_term_ms
from src.graph.topic_graph import AsrSegment


def test_timestamp_match_does_not_need_a_nearby_keyframe():
    segments = [
        AsrSegment("a", 1000, 3000, "large red bus"),
        AsrSegment("a", 4000, 6000, "blue sky"),
        AsrSegment("b", 1000, 3000, "blue sky"),
        AsrSegment("b", 4000, 6000, "large red bus"),
    ]
    g = build_speech_graph(reversed(segments), {"a": [2000]})
    parts = ("red bus", "blue sky")
    assert not g.speech_pairs(*parts, use_frames=True)
    (hit,) = g.speech_pairs(*parts, max_span_ms=3000)
    assert hit.candidate.times_ms == (2000, 5000)
    assert hit.candidate.video_id == "a"
    assert hit.bonus == 0
    assert g.speech_pairs(*parts, mode="next")[0].bonus == pytest.approx(0.25)
    assert not g.speech_pairs(*parts, max_span_ms=2999)
    assert not g.speech_pairs(*parts, videos=["b"])
    assert not g.speech_pairs(*parts, videos=[])
    assert g.speech_pairs(*parts[::-1])[0].candidate.video_id == "b"
    result = g.speech_pairs(*parts, videos=["b", "a", "b"], mode="independent")
    assert [r.candidate.video_id for r in result] == ["b", "a"]


def test_strict_evidence_rejects_single_word_and_shared_segment():
    g = build_speech_graph(
        [AsrSegment("a", 1, 50, "lake water blue sky"), AsrSegment("a", 51, 90, "sky")],
        {},
    )
    assert not g.speech_pairs("lake water", "blue sky")
    assert not g.speech_pairs("lake water", "sky sky sky")
    assert not g.speech_pairs("the", "sky", conservative=False)
    assert len(g.speech_pairs("lake water", "sky", conservative=False)) == 1
    assert not g.speech_pairs("lake water", "no match here")
    with pytest.raises(ValueError):
        g.speech_pairs("", "more")
    with pytest.raises(ValueError):
        g.speech_pairs("one", "two", max_span_ms=True)
    with pytest.raises(ValueError):
        g.speech_pairs("one", "two", mode="mistake")
    with pytest.raises(ValueError):
        g.speech_pairs("one", "two", videos="v")


def test_ordered_search_matches_exhaustive_pairs_with_repetition_and_ties():
    left, right = "green lake", "blue sky"
    for seq in set(permutations([left, left, right, "other"])):
        ticks = (10, 50, 90, 150)
        g = build_speech_graph(
            [AsrSegment("v", t - 1, t + 1, text) for t, text in zip(ticks, seq)], {}
        )
        for mode in ["ordered", "next"]:
            pairs = [
                (i, j)
                for i, j in permutations(range(4), 2)
                if seq[i] == left and seq[j] == right and 0 < ticks[j] - ticks[i] <= 80
            ]
            matches = g.speech_pairs(left, right, max_span_ms=80, mode=mode)
            if pairs:
                expected = min(pairs, key=lambda ij: (mode == "next" and ij[1] != ij[0] + 1, ij))
                assert matches[0].segments == expected
            else:
                assert not matches


def test_word_estimate_uses_all_positions_and_is_distinct_from_midpoint():
    cue = AsrSegment("a", 100, 1100, "A red red car stops")
    assert estimated_term_ms(cue, "RED") == 500
    assert estimated_term_ms(cue, "the car stops") == 900
    assert estimated_term_ms(cue, "absent") is None
    assert estimated_term_ms(AsrSegment("a", 0, 0, "red"), "red") is None


def test_review_reads_only_ready_v3c_asr_and_never_creates_a_database(tmp_path):
    file = tmp_path / "test.sqlite"
    with pytest.raises(sqlite3.OperationalError):
        review(file, "green lake", "blue sky")
    assert not file.exists()
    conn = sqlite3.connect(file)
    conn.execute(
        "create table canonical_text_segments "
        "(video_id, start_ms, end_ms, text_nfc, batch_id, kind, index_ready, segment_id)"
    )
    conn.executemany(
        "insert into canonical_text_segments values ('a', 0, 1000, 'green lake', ?, ?, ?, 1)",
        [("vbs-v3c", "ocr", 1), ("other", "asr", 1), ("vbs-v3c", "asr", 0)],
    )
    conn.commit()
    with pytest.raises(ValueError, match="No indexed"):
        review(file, "green lake", "blue sky")
    conn.executemany(
        "insert into canonical_text_segments values ('a', ?, ?, ?, 'vbs-v3c', 'asr', 1, ?)",
        [(0, 1000, "green lake and trees", 1), (1000, 2000, "birds in blue sky", 2)],
    )
    conn.commit()
    conn.close()
    original = file.read_bytes()
    result = review(file, "green lake", "blue sky")
    assert result["review_only"] and result["matches"] == 1
    hit = result["results"][0]
    assert hit["estimated_term_times_ms"] == [250, 1750]
    assert [s["midpoint_ms"] for s in hit["steps"]] == [500, 1500]
    assert (
        review(file, "green lake", "blue sky", max_span_ms=1000)["results"][0][
            "estimated_term_times_ms"
        ]
        is None
    )
    assert review(file, "blue sky", "green lake")["results"] == []
    assert file.read_bytes() == original
