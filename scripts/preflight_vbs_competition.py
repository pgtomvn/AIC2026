"""Read-only VBS launch gate. Use run_vbs_competition.ps1 to set the VBS profile."""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import os
import platform
import re
import socket
import sqlite3
import sys
import warnings
from collections.abc import Callable
from contextlib import closing, nullcontext
from importlib.util import find_spec
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from scripts.check_vbs_workers import snapshot
from scripts.index_vbs_corpus import _completed
from scripts.index_vectors import vector_receipt_prefix
from src.indexing.vector_store import VectorStore, batch_collection_name, qdrant_for_batch
from src.ingest.vbs_state import vbs_state_config
from src.retrieval.batch_scope import VBS_BATCHES, VBS_V3C, search_batches
from src.submission.dres import DresService, _secret, normalize_server_url
from src.utils.io_helpers import configured_batch_id, load_config

_MODEL = "google/siglip2-base-patch16-224"
_REVISION = "75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2"
_COLLECTION = "aic_native_{batch}_siglip2_b16_224_r75de2d55_768d_v1"


def _require(condition: object) -> None:
    if not condition:
        raise ValueError("VBS preflight check failed")


def _runtime() -> None:
    runtime = ROOT / ".venv-runtime"
    executable = runtime / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    _require(Path(sys.executable).absolute() == executable)
    stamp = json.loads((runtime / ".aic-runtime-stamp.json").read_bytes())
    _require(
        stamp["schema_version"] == 1
        and stamp["profile"] == "laptop"
        and stamp["python_version"] == platform.python_version()
        and stamp["uv_lock_sha256"] == hashlib.sha256((ROOT / "uv.lock").read_bytes()).hexdigest()
    )
    for module in ("torch", "transformers", "uvicorn", "qdrant_client", "meilisearch"):
        _require(find_spec(module) is not None)


def _model(visual: dict[str, Any]) -> None:
    _require(
        visual["backend"] == "siglip2"
        and visual["model_name"] == _MODEL
        and visual["revision"] == _REVISION
        and visual["embedding_dim"] == 768
        and visual["local_files_only"] is True
    )
    cache = Path(visual["cache_dir"])
    _require(not cache.as_posix().startswith("//"))
    path = ROOT / cache / ("models--" + _MODEL.replace("/", "--")) / "snapshots" / _REVISION
    for name in ("tokenizer.json", "tokenizer_config.json", "preprocessor_config.json"):
        _require((path / name).is_file() and (path / name).stat().st_size > 0)
    _require(json.loads((path / "config.json").read_bytes())["model_type"] == "siglip")
    # Check both towers and the file extent without loading tensors or a GPU backend.
    weights = path / "model.safetensors"
    with weights.open("rb") as stream:
        length = int.from_bytes(stream.read(8), "little")
        _require(0 < length <= 1_000_000)
        header = json.loads(stream.read(length))
    _require(header["text_model.embeddings.token_embedding.weight"]["shape"] == [256000, 768])
    _require(header["vision_model.embeddings.patch_embedding.weight"]["shape"] == [768, 3, 16, 16])
    end = max(v["data_offsets"][1] for k, v in header.items() if k != "__metadata__")
    _require(end >= 256000 * 768 * 4 and 8 + length + end == weights.stat().st_size)


def _dres(config: dict[str, Any]) -> dict[str, Any]:
    # Resolve through the same service as the browser. No login or transport call.
    dres = DresService(config, repository=None)
    _require(
        dres.profile == "vbs2027"
        and dres.formats["qa_text"] == "{answer}"
        and not dres.trake_enabled
        and dres.require_running_task
        and dres.log_results_enabled
        and dres.log_queries_enabled
    )
    url = str(dres.settings.get("url") or "").strip()
    if url:
        parsed = urlsplit(normalize_server_url(url))
        _require(parsed.port != 0 and not any(c.isspace() for c in url))
    credentials = all(
        _secret(dres.settings.get(k, fallback))
        for k, fallback in (("username_env", "DRES_USERNAME"), ("password_env", "DRES_PASSWORD"))
    )
    return {"profile": dres.profile, "url_present": bool(url), "credentials_present": credentials}


def _endpoint(url: str) -> tuple[str, int]:
    match = re.fullmatch(r"http://(127\.0\.0\.1|localhost|\[::1\]):([1-9][0-9]{0,4})/?", url)
    if not match or not 1024 <= int(match[2]) <= 65535:
        raise ValueError("Dedicated loopback endpoints required")
    return ("::1" if match[1] == "[::1]" else "127.0.0.1"), int(match[2])


def _services(config: dict[str, Any], api_port: int) -> tuple[dict[str, Any], dict[str, Any]]:
    source = config["services"]["qdrant"]
    q = qdrant_for_batch(source, VBS_V3C)
    meili = config["services"]["meilisearch"]
    _require(q.get("vbs_http_port") is not None and q["url"] != source["url"])
    _require(q["collections"]["native_frames"] == _COLLECTION and q["distance"] == "Cosine")
    ports = {_endpoint(q["url"])[1], q["grpc_port"], _endpoint(meili["url"])[1]}
    _require(len(ports) == 3 and api_port not in ports and api_port != 11434)
    dres = urlsplit(config["services"]["dres"].get("url") or "")
    if dres.hostname in {"127.0.0.1", "::1", "localhost"}:
        _require(dres.port not in ports and dres.port != api_port)
    for key in ("metadata", "asr"):
        _require(re.fullmatch(r"[A-Za-z0-9_-]+", meili["indexes"][key]))
    return q, meili


def _http(service: dict[str, Any], path: str, search: dict[str, Any] | None = None) -> dict:
    """No environment proxies, DNS lookup of arbitrary hosts, or redirects."""
    host, port = _endpoint(service["url"])
    headers = {"Content-Type": "application/json"}
    token = service.get("api_key")
    if token:
        if path.startswith("/indexes/"):
            headers["Authorization"] = "Bearer " + token
        else:
            headers["api-key"] = token
    with closing(http.client.HTTPConnection(host, port, timeout=6)) as client:
        if search is None:
            client.request("GET", path, headers=headers)
        else:
            client.request("POST", path, body=json.dumps(search), headers=headers)
        response = client.getresponse()
        _require(response.status == 200)
        return json.loads(response.read(1_048_576))


def _grpc(q: dict[str, Any]) -> Any:
    from qdrant_client import QdrantClient

    _endpoint(q["url"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return QdrantClient(
            url=q["url"],
            api_key=q.get("api_key"),
            grpc_port=q["grpc_port"],
            prefer_grpc=True,
            timeout=6,
            check_compatibility=False,
            grpc_options={"grpc.enable_http_proxy": 0},
        )


def _read_db(path: Path) -> sqlite3.Connection:
    return sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=4)


def _sample(config: dict[str, Any], batch: str) -> tuple[dict[str, int], dict[str, Any]]:
    from PIL import Image

    data = config["data"]
    prefix = vector_receipt_prefix(config["services"]["qdrant"], batch)
    # Anchor V3C on the ASR covering index. Silent clips may occupy a long
    # prefix of the video table. Avoid the corpus-wide T-32 checkpoint.
    with (
        closing(_read_db(Path(data["catalog_db"]))) as ledger,
        closing(_read_db(Path(data["artifact_db"]))) as db,
    ):
        if batch == VBS_V3C:
            candidates = db.execute(
                """SELECT DISTINCT video_id FROM canonical_text_segments
                    WHERE index_ready=1 AND batch_id=? AND kind='asr' ORDER BY video_id LIMIT 16""",
                (batch,),
            )
        else:
            candidates = ledger.execute(
                """SELECT video_id FROM videos WHERE batch_id=? AND active=1
                   ORDER BY video_id LIMIT 16""",
                (batch,),
            )
        ids = [row[0] for row in candidates]
        _require(ids)
        ready = _completed(ledger, batch.removeprefix("vbs-"), prefix, ids)
        _require(ready)
        video = min(ready)
        _require(re.fullmatch(r"[a-zA-Z0-9_.-]+", video))
        db.row_factory = sqlite3.Row
        cues = db.execute(
            """SELECT count(*) FROM canonical_text_segments
               WHERE batch_id=? AND video_id=? AND index_ready=1 AND kind='asr'""",
            (batch, video),
        ).fetchone()[0]
        frames, indexed = db.execute(
            """SELECT count(*), min(index_ready) FROM canonical_frames
               WHERE batch_id=? AND video_id=?""",
            (batch, video),
        ).fetchone()
        _require(frames > 0 and indexed == 1 and (batch != VBS_V3C or cues > 0))
        row = db.execute(
            """SELECT batch_id, video_id, source_frame_idx, timestamp_ms, image_uri
               FROM canonical_frames WHERE batch_id=? AND video_id=? AND index_ready=1
               ORDER BY keyframe_ordinal LIMIT 1""",
            (batch, video),
        ).fetchone()
    with closing(_read_db(ROOT / "data/graphs" / batch / "timeline.sqlite3")) as graph:
        _require(graph.execute("SELECT batch_id FROM header").fetchone() == (batch,))
        _require(
            graph.execute(
                "SELECT frames FROM videos WHERE video_id=? AND topics>0", (video,)
            ).fetchone()
            == (frames,)
        )
    sample = dict(row)
    image = Path(sample.pop("image_uri"))
    root = Path(data["vbs_data_root"])
    _require(image.is_relative_to(root) and image.resolve(strict=True).is_relative_to(root))
    with Image.open(image) as frame:
        frame.verify()
    return {"frames": frames, "asr": cues}, sample


def _collection_info(q: dict, name: str) -> dict:
    return _http(q, f"/collections/{name}")["result"]


def _vectors(
    q: dict[str, Any], grpc: Any, sample: dict[str, Any], frames: int, name: str, info: dict
) -> None:
    path = f"/collections/{name}"
    schema = info["config"]["params"]["vectors"]
    _require(
        info["status"] in ("green", "yellow")
        and schema["size"] == 768
        and schema["distance"] == "Cosine"
    )
    external = "{batch_id}:{video_id}:{source_frame_idx}".format(**sample)
    point = VectorStore(collection_name=name)._point_id(external)
    rest = _http(q, f"{path}/points/{point}")["result"]
    _require(rest["id"] == point and all(rest["payload"][k] == v for k, v in sample.items()))
    scope = VectorStore._build_filter({k: sample[k] for k in ("batch_id", "video_id")})
    if grpc is not None:
        _require(grpc.count(collection_name=name, count_filter=scope, exact=True).count == frames)
        points = grpc.retrieve(
            collection_name=name, ids=[point], with_payload=True, with_vectors=False
        )
        _require(len(points) == 1 and str(points[0].id) == point)
        _require(all(points[0].payload[k] == v for k, v in sample.items()))
    else:
        body = {"filter": scope.model_dump(mode="json", exclude_none=True), "exact": True}
        _require(_http(q, f"{path}/points/count", body)["result"]["count"] == frames)


def _text(meili: dict[str, Any], sample: dict[str, Any], cues: int) -> None:
    kinds = ["metadata", "asr"] if sample["batch_id"] == VBS_V3C else ["metadata"]
    for kind in kinds:
        index = meili["indexes"][kind]
        expected = {k: sample[k] for k in ("batch_id", "video_id")}
        expected["kind"] = kind
        body = {
            "q": "",
            "hitsPerPage": 1,
            "attributesToRetrieve": list(expected),
            "filter": 'batch_id = "{batch_id}" AND video_id = "{video_id}"'.format(**sample),
        }
        page = _http(meili, f"/indexes/{index}/search", body)
        _require(page["totalHits"] == (cues if kind == "asr" else 1))
        hit = page["hits"]
        _require(len(hit) == 1 and all(hit[0][k] == v for k, v in expected.items()))


def _api_port(api_port: int) -> None:
    _require(1 <= api_port <= 65535)
    with socket.socket() as probe:
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        probe.bind(("127.0.0.1", api_port))


def _available_bytes() -> int:
    import psutil

    return psutil.virtual_memory().available


def _resource_warnings(
    memory_probe: Callable[[], int], worker_probe: Callable[[Path], dict]
) -> list[dict[str, Any]]:
    """Report resource pressure separately from mandatory launch checks."""
    alerts: list[dict[str, Any]] = []
    try:
        available = memory_probe()
        if available < 3 * 2**30:
            alerts.append({"code": "low_ram", "available_bytes": available})
    except Exception:
        alerts.append({"code": "memory_probe_unavailable"})

    try:
        workers = worker_probe(ROOT / "data/state")["workers"].values()
        # One caption process can own checkpoints for several datasets.
        pids = sorted({row["pid"] for row in workers if row.get("process") == "matched"})
        if pids:
            alerts.append({"code": "active_workers", "pids": pids})
        incomplete = any("error" in row or row.get("process") == "unknown" for row in workers)
    except Exception:
        incomplete = True
    if incomplete:
        alerts.append({"code": "worker_probe_unavailable"})
    return alerts


def preflight(
    api_port: int = 8081,
    *,
    require_dres_config: bool = False,
    memory_probe: Callable[[], int] = _available_bytes,
    worker_probe: Callable[[Path], dict] = snapshot,
    collection_probe: Callable[[dict, str], dict] = _collection_info,
) -> dict[str, Any]:
    """Emit only fixed codes and audited values. Never print raw config or exceptions."""
    result: dict[str, Any] = {
        "local_ready": False,
        "dres_configured": False,
        "submission_ready": False,
        "dres_contacted": False,
        "require_dres_config": require_dres_config,
        "coverage": "one_active_video_per_store",
        "stores": {},
        "warnings": [],
    }
    check = "runtime"
    try:
        _runtime()
        check = "profile_or_scope"
        config = load_config()
        _require(config["profile"] == "laptop" and configured_batch_id(config) == VBS_V3C)
        _require(search_batches(config, VBS_V3C) == VBS_BATCHES)
        result.update(profile="laptop", batch_id=VBS_V3C, scope=VBS_BATCHES)
        check = "dres_profile_or_url"
        dres = _dres(config)
        result.update(
            dres=dres, dres_configured=dres["url_present"] and dres["credentials_present"]
        )
        check = "active_sqlite_pair"
        selected = vbs_state_config(config, VBS_V3C)
        _require(selected is not config)
        result["sqlite"] = {key: selected["data"][key] for key in ("catalog_db", "artifact_db")}
        check = "siglip2_snapshot"
        _model(selected["models"]["visual"])
        result["model"] = _MODEL
        check = "service_configuration"
        q, meili = _services(selected, api_port)
        result["ports"] = {
            "rest": _endpoint(q["url"])[1],
            "grpc": q["grpc_port"],
            "meili": _endpoint(meili["url"])[1],
        }
        check = "api_port"
        _api_port(api_port)
        result["api_port"] = api_port
        result["warnings"] = _resource_warnings(memory_probe, worker_probe)
        check = "qdrant_client"
        with closing(_grpc(q)) if q.get("prefer_grpc") else nullcontext() as grpc:
            for batch in VBS_BATCHES:
                check = f"{batch}.checkpoint_or_image"
                counts, sample = _sample(selected, batch)
                check = f"{batch}.qdrant"
                name = batch_collection_name(q["collections"]["native_frames"], batch)
                info = collection_probe(q, name)
                status = info.get("status")
                if status != "green":
                    result["warnings"].append(
                        {
                            "code": "qdrant_not_green",
                            "batch_id": batch,
                            "status": status if status in ("yellow", "red", "grey") else "unknown",
                        }
                    )
                _vectors(q, grpc, sample, counts["frames"], name, info)
                check = f"{batch}.meili"
                _text(meili, sample, counts["asr"])
                result["stores"][batch] = {"sample_video": sample["video_id"], **counts}
        result["local_ready"] = True
        check = "dres_configuration_required"
        _require(not require_dres_config or result["dres_configured"])
    except Exception:
        result.update(status="blocked", reason_code=check, competition_status="blocked")
    else:
        result.update(status="passed", competition_status="warning" if result["warnings"] else "ok")
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api-port", type=int, default=8081)
    parser.add_argument("--require-dres-config", action="store_true")
    args = parser.parse_args(argv)
    result = preflight(args.api_port, require_dres_config=args.require_dres_config)
    print(json.dumps(result, indent=2))
    return 0 if result["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
