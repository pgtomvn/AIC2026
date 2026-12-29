"""Competition advisories with offline probes and the existing launch-gate fixture."""

import json

import pytest

from scripts import preflight_vbs_competition as gate
from tests.test_vbs_competition import SECRET, local


@pytest.mark.parametrize(
    ("available", "worker", "collection", "expected"),
    [
        (3 * 2**30 - 1, "absent", "green", [{"code": "low_ram", "available_bytes": 3 * 2**30 - 1}]),
        (4 * 2**30, "matched", "green", [{"code": "active_workers", "pids": [42]}]),
        (
            4 * 2**30,
            "reused_pid",
            "yellow",
            [{"code": "qdrant_not_green", "batch_id": "vbs-lhe", "status": "yellow"}],
        ),
        (3 * 2**30, "different_command", "green", []),
    ],
    ids=["low-ram", "active-worker", "optimizing-collection", "ok-at-threshold"],
)
def test_competition_advisories_keep_local_launch_available(
    local, available, worker, collection, expected
):
    def worker_probe(root):
        assert root == gate.ROOT / "data/state"
        row = {"process": worker, "pid": 42, "checkpoint": "running", "reason": SECRET}
        return {"workers": {"caption_mvk1": row, "caption_mvk2": row}}

    def collection_probe(q, name):
        info = gate._http(q, f"/collections/{name}")["result"]
        if "vbs-lhe" in name:
            info["status"] = collection
        return info

    report = gate.preflight(
        memory_probe=lambda: available,
        worker_probe=worker_probe,
        collection_probe=collection_probe,
    )
    assert report["status"] == "passed" and report["local_ready"]
    assert report["competition_status"] == ("warning" if expected else "ok")
    assert report["warnings"] == expected
    assert SECRET not in json.dumps(report)
    infos = [p for p in local.probes if p.startswith("/collections/") and "/points/" not in p]
    assert len(infos) == len(set(infos)) == 4


def test_unavailable_resource_probes_warn_without_exposing_exceptions(local):
    def unavailable(*args):
        raise RuntimeError(SECRET)

    report = gate.preflight(memory_probe=unavailable, worker_probe=unavailable)
    assert report["status"] == "passed" and report["competition_status"] == "warning"
    assert report["warnings"] == [
        {"code": "memory_probe_unavailable"},
        {"code": "worker_probe_unavailable"},
    ]
    assert SECRET not in json.dumps(report)


def test_unreadable_checkpoint_does_not_hide_live_workers(local):
    workers = {
        "ingest": {"process": "matched", "pid": 10},
        "ocr": {"process": "unknown", "pid": 22},
        "caption_v3c": {"error": SECRET},
    }
    report = gate.preflight(
        memory_probe=lambda: 4 * 2**30, worker_probe=lambda root: {"workers": workers}
    )
    assert report["warnings"] == [
        {"code": "active_workers", "pids": [10]},
        {"code": "worker_probe_unavailable"},
    ]


@pytest.mark.parametrize(("status", "safe_status"), [("red", "red"), (SECRET, "unknown")])
def test_unhealthy_collection_still_blocks_without_disclosing_server_values(
    local, monkeypatch, capsys, status, safe_status
):
    original = gate._http

    def unhealthy(service, path, search=None):
        reply = original(service, path, search)
        if path.startswith("/collections/") and "/points/" not in path:
            reply["result"]["status"] = status
        return reply

    monkeypatch.setattr(gate, "_http", unhealthy)
    assert gate.main([]) == 1
    output = capsys.readouterr().out
    assert SECRET not in output
    result = json.loads(output)
    assert result["status"] == "blocked" and result["reason_code"] == "vbs-v3c.qdrant"
    assert result["competition_status"] == "blocked"
    alert = {"code": "qdrant_not_green", "batch_id": "vbs-v3c", "status": safe_status}
    assert alert in result["warnings"]
