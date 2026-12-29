"""Exercise the VBS HNSW command with the real SDK and offline REST responses."""

from __future__ import annotations

import json
from types import SimpleNamespace

import httpx
import pytest
from qdrant_client import QdrantClient

from scripts import tune_vbs_qdrant as cli

TEMPLATE = "aic_native_{batch}_siglip2_b16_224_r75de2d55_768d_v1"
V3C, MVK1, MVK2, LHE = [
    TEMPLATE.format(batch=batch) for batch in ("vbs-v3c", "vbs-mvk1", "vbs-mvk2", "vbs-lhe")
]


def _info(on_disk=True, status="green", optimizer="ok"):
    return {
        "status": status, "optimizer_status": optimizer, "segments_count": 2, "payload_schema": {},
        "config": {
            "params": {"vectors": {"size": 768, "distance": "Cosine", "on_disk": True}},
            "hnsw_config": {"m": 16, "ef_construct": 100, "full_scan_threshold": 10000,
                            "on_disk": on_disk},
            "optimizer_config": {"default_segment_number": 0, "flush_interval_sec": 5},
        },
    }


@pytest.fixture
def server(monkeypatch):
    local = SimpleNamespace(
        now=0.0, requests=[], updates=[], accepted=True,
        states={name: [_info()] for name in (V3C, MVK1, MVK2, LHE, "unrelated")},
        options={
            "url": "http://127.0.0.1:6333", "grpc_port": 6334, "vbs_http_port": 6343,
            "collections": {"native_frames": TEMPLATE}, "api_key": "test-secret",
        },
    )

    def handle(request):
        local.requests.append(request)
        assert request.url.host == "127.0.0.1" and request.url.port == 6343
        assert request.headers["api-key"] == "test-secret"
        name = request.url.path.split("/")[-1]
        if request.method == "GET" and request.url.path == "/collections":
            result = {"collections": [{"name": n} for n in local.states]}
        elif request.method == "GET":
            replies = local.states[name]
            result = replies.pop(0) if len(replies) > 1 else replies[0]
        else:
            assert request.method == "PATCH"
            local.updates.append((name, json.loads(request.content)))
            if isinstance(local.accepted, Exception):
                raise local.accepted
            result = local.accepted
        return httpx.Response(200, json={"result": result, "status": "ok", "time": 0.001})

    def connect(**kwargs):
        assert kwargs["trust_env"] is False and kwargs["check_compatibility"] is False
        assert kwargs["timeout"] > 0
        return QdrantClient(**kwargs, transport=httpx.MockTransport(handle))

    def sleep(seconds):
        local.now += seconds

    monkeypatch.setattr(cli, "time", SimpleNamespace(monotonic=lambda: local.now, sleep=sleep))
    monkeypatch.setattr(cli, "load_config", lambda: {"services": {"qdrant": local.options}})
    monkeypatch.setattr(cli, "QdrantClient", connect)
    return local


def test_dry_run_reads_only_four_vbs_collections_and_reports_current_and_target(server, capsys):
    assert cli.main(["--hnsw-in-ram", "--dry-run"]) == 0
    assert all(request.method == "GET" for request in server.requests)
    captured = capsys.readouterr()
    assert "test-secret" not in captured.out + captured.err
    rows = [json.loads(line) for line in captured.out.splitlines()]
    assert [row["collection"] for row in rows] == [V3C, MVK1, MVK2, LHE]
    assert all(row["current_on_disk"] and not row["target_on_disk"] for row in rows)


@pytest.mark.parametrize("flag, target", [("--hnsw-in-ram", False), ("--hnsw-on-disk", True)])
def test_updates_only_hnsw_and_waits_for_green_before_return(server, flag, target):
    server.states[V3C] = [_info(not target), _info(target, "yellow"), _info(target)]
    server.states[MVK1] = [_info(target)]
    assert cli.main([flag, "--collections", "vbs-v3c", V3C, MVK1]) == 0
    assert server.updates == [(V3C, {"hnsw_config": {"on_disk": target}})]
    assert server.now > 0
    assert sum(r.method == "GET" and r.url.path.endswith(V3C) for r in server.requests) >= 3


@pytest.mark.parametrize(
    "args",
    [
        [], ["--hnsw-in-ram", "--hnsw-on-disk"],
        ["--hnsw-in-ram", "--collections", "vbs-v3c", "unrelated"],
        ["--hnsw-on-disk", "--collections", "vbs-pilot"],
        ["--hnsw-in-ram", "--timeout-seconds", "0"],
    ],
)
def test_bad_arguments_make_no_requests(server, args):
    with pytest.raises(SystemExit) as exc:
        cli.main(args)
    assert exc.value.code == 2 and not server.requests


@pytest.mark.parametrize(
    "options",
    [
        {"vbs_http_port": None}, {"vbs_http_port": 6333}, {"vbs_http_port": 7543},
        {"url": "https://remote.example"}, {"collections": {"native_frames": "other_{batch}"}},
    ],
)
def test_refuses_unexpected_endpoint_or_collection_template(server, options):
    server.options.update(options)
    assert cli.main(["--hnsw-in-ram"]) == 1
    assert not server.requests


@pytest.mark.parametrize("state", [None, _info(None), _info(status="yellow"), _info(status="red")])
def test_prechecks_entire_selection_before_first_change(server, state):
    if state is None:
        del server.states[LHE]
    else:
        server.states[LHE] = [state]
    assert cli.main(["--hnsw-in-ram"]) == 1
    assert not server.updates


@pytest.mark.parametrize("accepted", [False, httpx.ReadTimeout("test-secret")])
def test_failure_does_not_leak_credentials_retry_or_update_more_collections(server, capsys, accepted):
    server.accepted = accepted
    assert cli.main(["--hnsw-in-ram"]) == 1
    assert len(server.updates) == 1
    captured = capsys.readouterr()
    assert captured.err and "test-secret" not in captured.out + captured.err


@pytest.mark.parametrize(
    "after", [_info(False, "red"), _info(False, optimizer={"error": "test-secret"}),
              _info(False, "yellow"), _info(True)],
)
def test_non_green_or_unapplied_change_stops_before_next_collection(server, capsys, after):
    server.states[V3C] = [_info(), after]
    assert cli.main(["--hnsw-in-ram", "--timeout-seconds", "4"]) == 1
    assert len(server.updates) == 1 and server.now <= 4
    if after["status"] == "yellow":
        assert server.now == 4
    captured = capsys.readouterr()
    assert captured.err and "test-secret" not in captured.out + captured.err
