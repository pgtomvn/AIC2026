"""Offline launch contract tests. No runtime, services, downloaded models or DRES."""

from __future__ import annotations

import json
import os
import sqlite3
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from scripts import preflight_vbs_competition as gate
from src.ingest import vbs_state

SECRET = "synthetic-do-not-echo"


def sample(batch):
    return {"batch_id": batch, "video_id": "example", "source_frame_idx": 7, "timestamp_ms": 250}


@pytest.fixture
def local(tmp_path, monkeypatch):
    config = {
        "profile": "laptop",
        "runtime": {"default_batch_id": "vbs-v3c"},
        "retrieval": {"vbs_all_batches": {"enabled": True, "include_lhe": True}},
        "models": {"visual": {}},
        "data": {
            "catalog_db": "data/state/jobs.sqlite3",
            "artifact_db": "data/state/artifacts.sqlite3",
        },
        "services": {
            "dres": {"profile": "vbs2027", "url": ""},
            "qdrant": {
                "url": "http://127.0.0.1:6333",
                "grpc_port": 6334,
                "vbs_http_port": 6343,
                "api_key": SECRET,
                "prefer_grpc": True,
                "collections": {"native_frames": gate._COLLECTION},
                "distance": "Cosine",
            },
            "meilisearch": {
                "url": "http://localhost:7700",
                "api_key": SECRET,
                "indexes": {"metadata": "meta", "asr": "asr"},
            },
        },
    }
    monkeypatch.setattr(gate, "load_config", lambda: config)
    monkeypatch.setattr(gate, "_secret", lambda k: "")
    monkeypatch.setattr(gate, "_runtime", lambda: None)
    monkeypatch.setattr(gate, "_model", lambda visual: None)
    monkeypatch.setattr(gate, "_api_port", lambda port: None)
    monkeypatch.setattr(vbs_state, "PROJECT_ROOT", tmp_path)
    base = tmp_path / "local"
    selected = base / "state/vbs-20261217"
    marker = tmp_path / "data/state/vbs-corpus/active.json"
    selected.mkdir(parents=True)
    marker.parent.mkdir(parents=True)
    state = json.dumps(
        dict(folder=selected.name, data_root=str(base), identifier="d" * 32, version=1)
    )
    marker.write_text(state, encoding="utf8")
    (selected / "origin.json").write_text(state, encoding="utf8")
    image = base / "test.png"
    Image.new("RGB", (2, 2)).save(image)
    monkeypatch.setattr(gate, "ROOT", tmp_path)
    with (
        closing(sqlite3.connect(selected / "jobs.sqlite3")) as jobs,
        jobs,
        closing(sqlite3.connect(selected / "artifacts.sqlite3")) as db,
        db,
    ):
        jobs.execute("CREATE TABLE videos(batch_id,video_id,active)")
        jobs.execute("CREATE TABLE stages(batch_id,video_id,stage_name,state,fingerprint)")
        db.execute(
            "CREATE TABLE canonical_frames(batch_id,video_id,source_frame_idx,timestamp_ms,image_uri,index_ready,keyframe_ordinal)"
        )
        db.execute("CREATE TABLE canonical_text_segments(batch_id,video_id,kind,index_ready)")
        db.execute("INSERT INTO canonical_text_segments VALUES('vbs-v3c','example','asr',1)")
        # The ASR sample is after the first 16 silent active clips.
        jobs.executemany(
            "INSERT INTO videos VALUES('vbs-v3c',?,1)", [(f"{n:05d}",) for n in range(18)]
        )
        for batch in gate.VBS_BATCHES:
            jobs.execute("INSERT INTO videos VALUES(?,'example',1)", (batch,))
            prefix = gate.vector_receipt_prefix(config["services"]["qdrant"], batch)
            jobs.executemany(
                "INSERT INTO stages VALUES(?,'example',?,'completed',?)",
                [
                    (batch, stage, prefix + "abc")
                    for stage in (
                        "vbs_frames",
                        "vbs_metadata",
                        "qdrant_vectors",
                        "vbs_asr",
                        "vbs_asr_meili",
                    )
                ],
            )
            db.execute(
                "INSERT INTO canonical_frames VALUES(?,?,?,?,?,1,1)",
                (*sample(batch).values(), str(image)),
            )
            path = tmp_path / "data/graphs" / batch / "timeline.sqlite3"
            path.parent.mkdir(parents=True)
            with closing(sqlite3.connect(path)) as graph, graph:
                graph.execute("CREATE TABLE header(batch_id)")
                graph.execute("INSERT INTO header VALUES(?)", (batch,))
                graph.execute("CREATE TABLE videos(video_id,frames,topics)")
                graph.execute("INSERT INTO videos VALUES('example',1,1)")
    probes = []

    def fake_http(service, path, search=None):
        probes.append(path)
        if search:
            batch = next(b for b in gate.VBS_BATCHES if b in search["filter"])
            return {
                "totalHits": 1,
                "hits": [dict(sample(batch), kind="asr" if "/asr/" in path else "metadata")],
            }
        batch = next(b for b in gate.VBS_BATCHES if b in path)
        if "/points/" in path:
            return {"result": {"id": path.split("/")[-1], "payload": sample(batch)}}
        return {
            "result": {
                "status": "green",
                "config": {"params": {"vectors": {"distance": "Cosine", "size": 768}}},
                "points_count": 1,
            }
        }

    monkeypatch.setattr(gate, "_http", fake_http)
    grpc = SimpleNamespace(
        close=lambda: None,
        count=lambda **kwargs: SimpleNamespace(count=1),
        retrieve=lambda collection_name, ids, **kwargs: [
            SimpleNamespace(
                id=ids[0], payload=sample(next(b for b in gate.VBS_BATCHES if b in collection_name))
            )
        ],
    )
    monkeypatch.setattr(gate, "_grpc", lambda q: grpc)
    return SimpleNamespace(
        cfg=config, marker=marker, path=selected, image=image, probes=probes, grpc=grpc
    )


def test_local_practice_without_dres_and_required_configuration(local, monkeypatch, capsys):
    assert gate.main([]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["local_ready"] and not result["dres_configured"]
    assert not result["submission_ready"] and not result["dres_contacted"]
    assert tuple(result["stores"]) == gate.VBS_BATCHES
    assert result["sqlite"]["artifact_db"] == str(local.path / "artifacts.sqlite3")
    assert local.probes.count("/indexes/asr/search") == 1
    assert local.probes.count("/indexes/meta/search") == 4
    assert gate.main(["--require-dres-config"]) == 1
    assert json.loads(capsys.readouterr().out)["reason_code"] == "dres_configuration_required"
    monkeypatch.setattr(gate, "_secret", lambda k: SECRET)
    no_url = gate.preflight(require_dres_config=True)
    assert no_url["reason_code"] == "dres_configuration_required" and no_url["local_ready"]
    assert not no_url["dres"]["url_present"] and no_url["dres"]["credentials_present"]
    assert not no_url["submission_ready"] and SECRET not in json.dumps(no_url)
    local.cfg["services"]["dres"]["url"] = "https://invalid.example/" + SECRET
    result = gate.preflight(require_dres_config=True)
    assert result["status"] == "passed" and result["dres_configured"]
    assert not result["submission_ready"] and not result["dres_contacted"]
    assert SECRET not in json.dumps(result)


@pytest.mark.parametrize(
    ("section", "field", "value", "reason"),
    [
        ("dres", "profile", "aic2026", "dres_profile_or_url"),
        ("dres", "url", "http://127.0.0.1:7700", "service_configuration"),
        ("dres", "url", "https://fake:" + SECRET + "@invalid.example", "dres_profile_or_url"),
        ("dres", "require_running_task", False, "dres_profile_or_url"),
        ("meilisearch", "url", "http://127.0.0.1@invalid.example:7700", "service_configuration"),
        ("meilisearch", "url", "http://127.0.0.1:6344", "service_configuration"),
        ("qdrant", "vbs_http_port", None, "service_configuration"),
        ("qdrant", "vbs_http_port", 6333, "service_configuration"),
        ("qdrant", "collections", {"native_frames": "wrong_{batch}"}, "service_configuration"),
    ],
)
def test_wrong_endpoint_or_dres_contract_blocks_before_probes(local, section, field, value, reason):
    local.cfg["services"][section][field] = value
    report = gate.preflight()
    assert report["reason_code"] == reason and not report["local_ready"]
    assert not local.probes and SECRET not in json.dumps(report)


def test_scope_active_databases_and_media_fail_closed(local):
    scope = local.cfg["retrieval"]["vbs_all_batches"]
    scope["include_lhe"] = False
    assert gate.preflight()["reason_code"] == "profile_or_scope"
    scope["include_lhe"] = True
    with closing(sqlite3.connect(local.path / "jobs.sqlite3")) as db, db:
        db.execute("UPDATE stages SET fingerprint='wrong-target' WHERE batch_id='vbs-lhe'")
    assert gate.preflight()["reason_code"] == "vbs-lhe.checkpoint_or_image"
    local.image.write_bytes(b"invalid")
    assert gate.preflight()["reason_code"] == "vbs-v3c.checkpoint_or_image"
    local.marker.unlink()
    assert gate.preflight()["reason_code"] == "active_sqlite_pair"


def test_wiring_and_incomplete_remote_replies_fail_closed(local, monkeypatch):
    local.grpc.count = lambda **kwargs: SimpleNamespace(count=0)
    assert gate.preflight()["reason_code"] == "vbs-v3c.qdrant"
    local.grpc.count = lambda **kwargs: SimpleNamespace(count=1)
    local.grpc.retrieve = lambda **kwargs: []
    assert gate.preflight()["reason_code"] == "vbs-v3c.qdrant"
    local.cfg["services"]["qdrant"]["prefer_grpc"] = False
    original = gate._http

    def wrong(service, path, search=None):
        if path.endswith("/points/count"):
            assert search["exact"] and search["filter"]["must"]
            return {"result": {"count": 1}}
        if search:
            return {"totalHits": 1, "hits": [dict(sample("wrong"), kind="metadata")]}
        return original(service, path)

    monkeypatch.setattr(gate, "_http", wrong)
    assert gate.preflight()["reason_code"] == "vbs-v3c.meili"

    def failure(*args, **kwargs):
        raise RuntimeError(SECRET)

    monkeypatch.setattr(gate, "_http", failure)
    report = gate.preflight()
    assert report["reason_code"] == "vbs-v3c.qdrant" and SECRET not in json.dumps(report)


def test_occupied_port_and_graph_mismatch_block_without_contacting_services(local, monkeypatch):
    def occupied(port):
        raise OSError(SECRET)

    with monkeypatch.context() as patch:
        patch.setattr(gate, "_api_port", occupied)
        report = gate.preflight()
        assert report["reason_code"] == "api_port" and SECRET not in json.dumps(report)
    graph = gate.ROOT / "data/graphs/vbs-v3c/timeline.sqlite3"
    with closing(sqlite3.connect(graph)) as db, db:
        db.execute("UPDATE videos SET frames=2")
    assert gate.preflight()["reason_code"] == "vbs-v3c.checkpoint_or_image"
    assert not local.probes


def test_http_never_follows_redirects(monkeypatch):
    requests = []
    connection = SimpleNamespace(
        close=lambda: None,
        request=lambda *args, **kwargs: requests.append(args),
        getresponse=lambda: SimpleNamespace(status=302),
    )
    monkeypatch.setattr(gate.http.client, "HTTPConnection", lambda *args, **kwargs: connection)
    with pytest.raises(ValueError):
        gate._http({"url": "http://127.0.0.1:6343"}, "/collections/example")
    assert requests == [("GET", "/collections/example")]


def test_bad_model_and_outdated_stamp(tmp_path, monkeypatch):
    monkeypatch.setattr(gate, "ROOT", tmp_path)
    runtime = tmp_path / ".venv-runtime"
    runtime.mkdir()
    monkeypatch.setattr(
        gate.sys,
        "executable",
        str(runtime / ("Scripts/python.exe" if os.name == "nt" else "bin/python")),
    )
    (runtime / ".aic-runtime-stamp.json").write_text(
        json.dumps(
            dict(
                schema_version=1,
                profile="laptop",
                python_version=gate.platform.python_version(),
                uv_lock_sha256="bad",
            )
        )
    )
    (tmp_path / "uv.lock").write_bytes(b"test")
    with pytest.raises(ValueError):
        gate._runtime()
    visual = dict(
        backend="siglip2",
        model_name=gate._MODEL,
        revision=gate._REVISION,
        embedding_dim=768,
        local_files_only=True,
        cache_dir="models",
    )
    for key, value in [
        ("revision", "bad"),
        ("model_name", "siglip1"),
        ("embedding_dim", 512),
        ("local_files_only", False),
    ]:
        with pytest.raises(ValueError):
            gate._model({**visual, key: value})
    path = (
        tmp_path
        / "models"
        / ("models--" + gate._MODEL.replace("/", "--"))
        / "snapshots"
        / gate._REVISION
    )
    path.mkdir(parents=True)
    for name in (
        "tokenizer.json",
        "tokenizer_config.json",
        "preprocessor_config.json",
        "config.json",
    ):
        (path / name).write_text('{"model_type":"siglip"}')
    (path / "model.safetensors").write_bytes(bytes(8))
    with pytest.raises(ValueError):
        gate._model(visual)


def test_ps_launcher_defaults_to_preflight_and_restores_environment():
    script = (gate.ROOT / "scripts/run_vbs_competition.ps1").read_text("utf8")
    assert "[switch]$Start" in script and "outputs/" not in script
    assert (
        script.index("& $Python @Check")
        < script.index("if ($LASTEXITCODE")
        < script.index("if ($Start)")
        < script.index('"run_app.ps1"')
    )
    assert 'DRES_PROFILE = "vbs2027"' in script and 'AIC_VBS_INCLUDE_LHE = "1"' in script
    assert 'AIC_VBS_MVK1_VISIONE = "1"' in script and 'AIC_LOCAL_VLM = "off"' in script
    assert "-StartServices" not in script and "finally" in script and "$Previous[$Name]" in script
