import json

import pytest

from scripts.measure_search_latency import compare, main, parse_server_timing, summarise


def test_parse_server_timing_reads_every_stage():
    header = "kis;dur=2956.1, qdrant;dur=2126, sqlite;dur=12.5, total;dur=3860"
    assert parse_server_timing(header) == {
        "kis": 2956.1,
        "qdrant": 2126.0,
        "sqlite": 12.5,
        "total": 3860,
    }


def test_summary_reports_p50_p95_per_stage(tmp_path):
    rows = [{"stages": {"qdrant": v}} for v in (100, 200, 300, 400, 1000)]
    assert summarise(rows)["qdrant"] == {"p50": 300.0, "p95": 880.0, "n": 5}


def test_compare_by_identity_and_round_flags_loss_despite_other_round_hit():
    hit = ["vbs-v3c", "00001", 4]
    old = {"query_id": "a", "hits": [hit, ["vbs-v3c", "00002", 2]], "target_hit": True}
    new = dict(old, hits=[hit, ["vbs-mvk1", "00002", 2]], target_hit=False)
    out = compare([old, old], [old, new])
    assert out["overlap"] == 0.75
    assert out["min_overlap"] == 0.5
    assert out["lost_targets"] == ["a"]
    with pytest.raises(ValueError):
        compare([old], [old, old])


def test_measures_only_warm_rounds_and_scores_targets_without_proxy(tmp_path, monkeypatch):
    queries = tmp_path / "queries.jsonl"
    queries.write_text(json.dumps({"query_id": "a", "query": "blue", "batch_filters": []}))
    target = {"batch_id": "vbs-v3c", "video_id": "00001", "start_ms": 30, "end_ms": 31}
    (tmp_path / "targets.json").write_text(json.dumps({"a": target}))
    calls = []

    def post(self, url, *, json, timeout, allow_redirects):
        from requests import Response

        assert not self.trust_env and not allow_redirects and json["top_k"] == 50
        calls.append(url)
        response = Response()
        response.status_code = 200
        response.headers["Server-Timing"] = f"total;dur=8, qdrant;dur={len(calls)}"
        if len(calls) > 2:
            response.headers["Server-Timing"] += ", sqlite;dur=1"
        response._content = (
            '{"hits":[{"video_id":"00001","batch_id":"vbs-v3c",'
            '"timestamp_ms":31,"source_frame_idx":5}],'
            '"evidence":{"conventional_available":true,"unavailable_channels":["asr"]}}'
        ).encode()
        return response

    monkeypatch.setattr("requests.Session.post", post)
    path = tmp_path / "results.json"
    assert main(["--queries", str(queries), "--out", str(path)]) == 0
    doc = json.loads(path.read_text())
    assert calls == ["http://127.0.0.1:8081/v1/search"] * 4
    assert doc["summary"]["qdrant"] == {"p50": 3, "p95": 3.9, "n": 3}
    assert doc["summary"]["wall_ms"]["n"] == 3
    assert doc["summary"]["sqlite"]["n"] == 2
    assert doc["rows"][0]["target_hit"] is True
    assert doc["rows"][0]["unavailable_channels"] == ["asr"]
    assert doc["degraded_rows"] == 3
    assert doc["incomplete_rows"] == 3
    assert doc["rows"][0]["hits"] == [["vbs-v3c", "00001", 5]]


def test_refuse_external_url(tmp_path):
    with pytest.raises(SystemExit):
        main(["--base-url", "https://example.org", "--queries", "q", "--out", "r"])


def test_compare_preserves_known_losses_with_partial_labels():
    known = {"query_id": "known", "hits": [["vbs-v3c", "00001", 1]], "target_hit": True}
    other = dict(known, query_id="unlabelled", target_hit=None)
    result = compare([known, other], [dict(known, target_hit=False), other])
    assert result["lost_targets"] == ["known"]
    assert result["unlabelled"] == ["unlabelled"]
