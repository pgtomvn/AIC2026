"""Offline fixtures for the paired KIS audit."""

import json

import pytest

from scripts.compare_kis_recall import compare, main


def sample(name="q", frames=(1, 2), hits=(2, 3)):
    def frame(i):
        return ["vbs-v3c", "07551", i]

    return {
        "query_id": name,
        "snapshot": "frozen",
        "request_hash": "query-and-scope",
        "targets": [frame(1), frame(3)],
        "searches": [
            {
                "vector_hash": "vector",
                "filter_hash": "filters",
                "limit": 2,
                "frames": [frame(i) for i in frames],
            }
        ],
        "hits": [frame(i) for i in hits],
    }


def test_recall_is_distinct_from_final_hit_and_video_match():
    exact = sample(frames=(1, 2), hits=(2, 4))
    baseline = sample(frames=(2, 4), hits=(2, 3))
    candidate = sample(frames=(1, 2), hits=(2, 4))
    candidate["searches"][0]["frames"][0][0] = "vbs-mvk1"
    result = compare([exact], [baseline], [candidate])
    assert result["candidate"]["recall"] == 0.5
    assert result["candidate"]["video_hits"] == 1
    assert result["candidate"]["target_hits"] == 0
    assert result["baseline"]["mrr"] == 0.5
    assert result["lost"] == ["q"]
    assert result["overlap"] == 0.5


def test_pair_by_id_and_average_searches_within_query():
    a, b = sample("a"), sample("b")
    c, d = sample("a", hits=(4, 5)), sample("b", hits=(1, 2))
    a["searches"].append(dict(a["searches"][0], vector_hash="other"))
    c["searches"].append(dict(c["searches"][0], vector_hash="other", frames=d["hits"]))
    c["searches"][0]["frames"] = c["hits"]
    result = compare([a, b], [c, b], [d, a])
    assert result["baseline"]["recall"] == 0.75
    assert result["candidate"]["recall"] == 1.0
    assert result["gained"] == ["a"]


@pytest.mark.parametrize(
    "mismatch",
    [
        "snapshot",
        "request_hash",
        "targets",
        "query_id",
        "vector_hash",
        "filter_hash",
        "limit",
        "hits",
        "frames",
        "duplicate",
        "empty",
        "short",
        "missing_search",
    ],
)
def test_reject_unpaired_or_incomplete_inputs(mismatch):
    c = sample()
    s = c["searches"][0]
    if mismatch in ("snapshot", "request_hash", "query_id"):
        c[mismatch] = "changed"
    elif mismatch in ("vector_hash", "filter_hash", "limit"):
        s[mismatch] = 3 if mismatch == "limit" else "changed"
    elif mismatch in ("hits", "targets", "frames"):
        (s if mismatch == "frames" else c)[mismatch] = [c["hits"][0]] * 2
    elif mismatch == "short":
        s["frames"].pop()
    elif mismatch == "missing_search":
        c["searches"].clear()
    rows = [c, c] if mismatch == "duplicate" else [] if mismatch == "empty" else [c]
    with pytest.raises(ValueError):
        compare([sample()], [sample()], rows)


def test_cli_reads_json_lines(tmp_path, capsys):
    path = tmp_path / "records.jsonl"
    path.write_text(json.dumps(sample()) + "\n", encoding="utf-8")
    assert main([str(path)] * 3) == 0
    assert json.loads(capsys.readouterr().out)["overlap"] == 1.0


def test_reject_different_lexical_evidence():
    with pytest.raises(ValueError, match="Unpaired input"):
        compare([sample()], [sample()], [dict(sample(), lexical_digest="changed")])
