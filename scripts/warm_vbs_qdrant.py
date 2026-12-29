"""Opt in to one bounded, read-only nearest-neighbor probe per local VBS collection."""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from http.client import HTTPConnection, HTTPException
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit
from uuid import UUID

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from src.indexing.vector_store import batch_collection_name, qdrant_for_batch
from src.ingest.batch_lock import BatchIngestLock, BatchIngestLockError
from src.retrieval.batch_scope import VBS_BATCHES
from src.utils.io_helpers import load_config

_TEMPLATE = "aic_native_{batch}_siglip2_b16_224_r75de2d55_768d_v1"
_LOCKS = ROOT / "outputs" / ".locks"
_LIMIT = 32
_MAX_BODY = 65536


def _point_id(value: object) -> int | str:
    if type(value) is int and 0 <= value < 2**64:
        return value
    if isinstance(value, str) and str(UUID(value)) == value.lower():
        return value
    raise ValueError("Invalid point ID")


def _read(
    collection: str, key: str | None, timeout: float, *, seed: int | str | None = None
) -> list[dict]:
    """Use only scroll and query. No redirects, proxies, user text, payloads or vectors."""
    action = "scroll" if seed is None else "query"
    body = {"with_payload": False, "with_vector": False, "limit": 1 if seed is None else _LIMIT}
    if seed is not None:
        body["query"] = _point_id(seed)
    headers = {"Content-Type": "application/json"}
    if key:
        headers["api-key"] = key
    url = f"/collections/{collection}/points/{action}?timeout={int(timeout)}"
    connection = HTTPConnection("127.0.0.1", 6343, timeout=timeout)
    try:
        connection.request("POST", url, json.dumps(body), headers)
        response = connection.getresponse()
        if response.status in (408, 504):
            raise TimeoutError
        if response.status != 200:
            raise HTTPException
        raw = response.read(_MAX_BODY + 1)
    finally:
        connection.close()
    if len(raw) > _MAX_BODY:
        raise ValueError("Oversized response")
    data = json.loads(raw)
    if not isinstance(data, dict) or data.get("status") != "ok":
        raise ValueError("Invalid response")
    result = data.get("result")
    points = result.get("points") if isinstance(result, dict) else None
    if not isinstance(points, list) or len(points) > body["limit"]:
        raise ValueError("Invalid point list")
    ids = set()
    for point in points:
        if not isinstance(point, dict):
            raise ValueError("Invalid point")
        ids.add(_point_id(point.get("id")))
        score = point.get("score")
        if seed is not None and (type(score) not in (int, float) or not math.isfinite(score)):
            raise ValueError("Invalid score")
    if len(ids) != len(points):
        raise ValueError("Duplicate point")
    return points


def warm(
    options: dict[str, Any],
    batches: tuple[str, ...] = VBS_BATCHES,
    *,
    budget_seconds: int = 15,
) -> dict:
    """Make at most two requests per unique VBS batch, with no automatic retry."""
    selected = tuple(dict.fromkeys(batches))
    if not selected or not set(selected) <= set(VBS_BATCHES):
        raise ValueError("Expected at least one VBS batch")
    if type(budget_seconds) is not int or not 2 <= budget_seconds <= 30:
        raise ValueError("Expected a budget of 2 to 30 seconds")
    source = urlsplit(str(options.get("url", "")))
    if (
        source.scheme != "http"
        or source.hostname not in ("127.0.0.1", "localhost", "::1")
        or source.username is not None
        or source.password is not None
        or source.query
        or source.fragment
        or source.path not in ("", "/")
    ):
        raise ValueError("Expected a loopback Qdrant configuration")
    cfg = qdrant_for_batch(options, selected[0])
    if (
        cfg.get("vbs_http_port") != 6343
        or cfg["url"] != "http://127.0.0.1:6343"
        or cfg.get("collections", {}).get("native_frames") != _TEMPLATE
    ):
        raise ValueError("Expected the dedicated local VBS SigLIP2 service")
    records = []
    started = time.perf_counter()
    deadline = started + budget_seconds

    def probe(batch: str) -> str:
        collection = batch_collection_name(_TEMPLATE, batch)
        seed = None
        for _ in range(2):
            remaining = deadline - time.perf_counter()
            if remaining < 1:
                return "budget_exhausted"
            points = _read(collection, cfg.get("api_key"), min(5.0, remaining), seed=seed)
            if not points:
                return "empty" if seed is None else "no_match"
            if seed is not None:
                return "completed"
            seed = points[0]["id"]
        raise AssertionError("Unexpected probe state")

    def elapsed(start: float) -> float:
        return round((time.perf_counter() - start) * 1000, 3)

    with BatchIngestLock(_LOCKS, "vbs-qdrant-warmup"):
        stopped = False
        for batch in selected:
            begin = time.perf_counter()
            try:
                status = "skipped" if stopped else probe(batch)
            except TimeoutError:
                status = "timeout"
            except (OSError, HTTPException):
                status = "service_error"
            except (ValueError, OverflowError, RecursionError):
                status = "invalid_response"
            records.append(dict(batch=batch, status=status, ms=elapsed(begin)))
            if status in ("timeout", "service_error", "invalid_response", "budget_exhausted"):
                stopped = True
    duration = elapsed(started)
    over_budget = duration > budget_seconds * 1000
    return dict(
        completed=not over_budget and all(row["status"] == "completed" for row in records),
        budget_seconds=budget_seconds,
        over_budget=over_budget,
        elapsed_ms=duration,
        batches=records,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--batch", action="append", choices=VBS_BATCHES, help="Repeat to select, default all VBS"
    )
    parser.add_argument(
        "--budget-seconds", type=int, default=15, help="2–30 seconds, at most 5 per request"
    )
    args = parser.parse_args()
    try:
        options = load_config()["services"]["qdrant"]
        result = warm(options, tuple(args.batch or VBS_BATCHES), budget_seconds=args.budget_seconds)
    except BatchIngestLockError:
        result = dict(completed=False, status="already_running")
    except (KeyError, OSError, TypeError, ValueError, RuntimeError):
        result = dict(completed=False, status="configuration_or_lock_error")
    print(json.dumps(result, allow_nan=False))
    return 0 if result["completed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
