"""Offline transport and safety checks for the explicit VBS nearest-neighbor probe."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from scripts import warm_vbs_qdrant as cli


@pytest.fixture
def options():
    return {
        "url": "http://127.0.0.1:6333",
        "grpc_port": 6334,
        "vbs_http_port": 6343,
        "api_key": "test-secret",
        "collections": {"native_frames": cli._TEMPLATE},
    }


def answer(points):
    return json.dumps({"status": "ok", "result": {"points": points}}).encode()


@pytest.fixture
def server(monkeypatch, tmp_path):
    class Local:
        clock = 0.0
        delay = 0.0
        step = 0.0
        replies = []
        calls = []
        closed = 0

        def __init__(self, host, port, *, timeout):
            assert host == "127.0.0.1" and port == 6343
            assert 1 <= timeout <= 5
            self.timeout = timeout

        def request(self, method, path, raw, headers):
            assert method == "POST"
            assert headers == {"Content-Type": "application/json", "api-key": "test-secret"}
            assert path.endswith(f"?timeout={int(self.timeout)}")
            self.calls.append((path.split("?")[0], json.loads(raw), self.timeout))

        def getresponse(self):
            Local.clock += Local.delay
            Local.delay += Local.step
            response = self.replies.pop(0)
            if isinstance(response, Exception):
                raise response
            return SimpleNamespace(
                status=response if isinstance(response, int) else 200,
                read=lambda n: response[:n],
            )

        def close(self):
            Local.closed += 1

    monkeypatch.setattr(cli, "_LOCKS", tmp_path)
    monkeypatch.setattr(cli, "HTTPConnection", Local)
    monkeypatch.setattr(cli, "time", SimpleNamespace(perf_counter=lambda: Local.clock))
    return Local


def test_all_batches_once_no_payload_or_vectors(options, server):
    seeds = [0, 2**64 - 1, "7b7cf196-82cc-4eb1-bab9-0ab87753936a", 24]
    for seed in seeds:
        server.replies.extend([answer([{"id": seed}]), answer([{"id": seed, "score": 1.0}])])
    result = cli.warm(options, (*cli.VBS_BATCHES, "vbs-v3c", "vbs-lhe"))
    assert result["completed"]
    assert [r["batch"] for r in result["batches"]] == list(cli.VBS_BATCHES)
    assert len(server.calls) == server.closed == 8
    for i, (batch, seed) in enumerate(zip(cli.VBS_BATCHES, seeds, strict=True)):
        prefix = "/collections/" + cli._TEMPLATE.format(batch=batch) + "/points/"
        assert server.calls[2 * i] == (
            prefix + "scroll",
            {"limit": 1, "with_payload": False, "with_vector": False},
            5,
        )
        assert server.calls[2 * i + 1] == (
            prefix + "query",
            {"limit": 32, "query": seed, "with_payload": False, "with_vector": False},
            5,
        )
    assert "test-secret" not in json.dumps(result) and seeds[2] not in json.dumps(result)


@pytest.mark.parametrize(
    "patch",
    [
        {"vbs_http_port": None},
        {"vbs_http_port": 6333},
        {"vbs_http_port": 7543},
        {"url": "https://example.org"},
        {"url": "http://localhost:6333/path"},
        {"url": "http://user:secret@127.0.0.1:6333"},
        {"url": "http://localhost:6333?key=secret"},
        {"collections": {"native_frames": "aic_{batch}"}},
    ],
)
def test_fail_closed_outside_vbs(options, server, patch):
    with pytest.raises(ValueError):
        cli.warm({**options, **patch})
    assert not server.calls


@pytest.mark.parametrize(
    "batches,budget",
    [((), 15), (("invalid",), 15), (("vbs-v3c",), 1), (("vbs-v3c",), 31), (("vbs-v3c",), 2.0)],
)
def test_bad_input_sends_no_requests(options, server, batches, budget):
    with pytest.raises(ValueError):
        cli.warm(options, batches, budget_seconds=budget)
    assert not server.calls


@pytest.mark.parametrize(
    "failure,status",
    [
        (301, "service_error"),
        (401, "service_error"),
        (503, "service_error"),
        (TimeoutError(), "timeout"),
        (504, "timeout"),
        (OSError("secret"), "service_error"),
        (b"<html>login</html>", "invalid_response"),
        (b"", "invalid_response"),
        (b'{"status":"ok"}', "invalid_response"),
        (answer([{"id": True}]), "invalid_response"),
        (answer([{"id": "bad"}]), "invalid_response"),
        (answer([{"id": 2**64}]), "invalid_response"),
        (answer([{"id": 0}, {"id": 1}]), "invalid_response"),
        pytest.param(answer([{"id": 1}]) + b" " * 65536, "invalid_response", id="oversized"),
    ],
)
def test_bad_service_stops_without_leak_or_retry(server, options, failure, status):
    server.replies.append(failure)
    result = cli.warm(options)
    assert not result["completed"] and "secret" not in json.dumps(result)
    assert [r["status"] for r in result["batches"]] == [status] + ["skipped"] * 3
    assert len(server.calls) == server.closed == 1


@pytest.mark.parametrize(
    "points",
    [
        [{"id": 7}],
        [{"id": 7, "score": float("nan")}],
        [{"id": 7, "score": "ok"}],
        [{"id": 7, "score": 1.0}] * 2,
        [{"id": i, "score": 1.0} for i in range(33)],
    ],
)
def test_bad_result_fails_without_retry(server, options, points):
    server.replies.extend([answer([{"id": 7}]), answer(points)])
    result = cli.warm(options)
    assert not result["completed"] and result["batches"][0]["status"] == "invalid_response"
    assert len(server.calls) == server.closed == 2


def test_empty_collection_and_no_match_not_reported_as_warm(options, server):
    server.replies.extend([answer([]), answer([{"id": 0}]), answer([])])
    result = cli.warm(options, ("vbs-v3c", "vbs-lhe"))
    assert not result["completed"]
    assert [r["status"] for r in result["batches"]] == ["empty", "no_match"]
    assert len(server.calls) == server.closed == 3


def test_remaining_time_applies_to_every_request(options, server):
    server.delay = 1.25
    server.step = 0.5
    server.replies.extend([answer([{"id": 7}]), answer([{"id": 7, "score": 1.0}])])
    result = cli.warm(options, budget_seconds=3)
    assert not result["completed"] and result["elapsed_ms"] == 3000
    assert [t for _, _, t in server.calls] == [3, 1.75]
    assert [r["status"] for r in result["batches"]] == [
        "completed",
        "budget_exhausted",
        "skipped",
        "skipped",
    ]


def test_finished_request_past_budget_is_not_a_success(options, server):
    server.delay = 0.75
    server.step = 0.75
    server.replies.extend([answer([{"id": 7}]), answer([{"id": 7, "score": 1.0}])])
    result = cli.warm(options, ("vbs-mvk1",), budget_seconds=2)
    assert result["over_budget"] and not result["completed"] and result["elapsed_ms"] == 2250
    assert len(server.calls) == server.closed == 2


def test_budget_exhausted_after_scroll(options, server):
    server.delay = 1.5
    server.replies.append(answer([{"id": 10}]))
    result = cli.warm(options, budget_seconds=2)
    assert not result["completed"] and result["batches"][0]["status"] == "budget_exhausted"
    assert len(server.calls) == server.closed == 1


def test_cli_exclusive_lock_and_exit_status(options, server, monkeypatch, capsys):
    monkeypatch.setattr(cli, "load_config", lambda: {"services": {"qdrant": options}})
    monkeypatch.setattr(cli.sys, "argv", ["warm", "--batch", "vbs-lhe"])
    with cli.BatchIngestLock(cli._LOCKS, "vbs-qdrant-warmup"):
        assert cli.main() == 1
        assert json.loads(capsys.readouterr().out) == dict(
            completed=False, status="already_running"
        )
    assert not server.calls
    server.replies.extend([answer([{"id": 7}]), answer([{"id": 7, "score": 1.0}])])
    assert cli.main() == 0
    assert json.loads(capsys.readouterr().out)["completed"]
    assert len(server.calls) == server.closed == 2
