"""Single-pass VBS search with a bounded, provisional visual preview per collection."""

from __future__ import annotations

import asyncio
import json
import re
from collections.abc import AsyncIterator, Callable
from threading import Event, Lock
from time import perf_counter_ns
from typing import Any

from fastapi import HTTPException
from fastapi.encoders import jsonable_encoder
from fastapi.responses import StreamingResponse
from starlette.concurrency import run_in_threadpool

from src.retrieval.preview import frame_observer
from src.search_timing import search_clock, server_timing


def _project(part: list[dict], scope: tuple[str, ...], limit: int) -> list[dict]:
    """Expose coordinates only. No payload paths, scores, captions or submission fields."""
    rows: list[dict] = []
    seen: set[str] = set()
    for hit in part[:100]:
        p = hit.get("payload") if isinstance(hit, dict) else None
        if not isinstance(p, dict):
            continue
        batch, video = p.get("batch_id"), p.get("video_id")
        index, ordinal, ms = (
            p.get("source_frame_idx"),
            p.get("keyframe_ordinal"),
            p.get("timestamp_ms"),
        )
        if (
            batch not in scope
            or (rows and batch != rows[0]["batch_id"])
            or not isinstance(video, str)
            or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,127}", video)
            or video in seen
            or any(type(x) is not int or not 0 <= x < 2**53 for x in (index, ordinal, ms))
            or ordinal < 1
            or p.get("external_id") != f"{batch}:{video}:{index}"
            or hit.get("id") != p["external_id"]
        ):
            continue
        seen.add(video)
        rows.append(
            dict(
                batch_id=batch,
                video_id=video,
                source_frame_idx=index,
                keyframe_ordinal=ordinal,
                timestamp_ms=ms,
            )
        )
        if len(rows) == min(limit, 6):
            break
    return rows


def _line(event: dict) -> bytes:
    return (json.dumps(event, allow_nan=False, separators=(",", ":")) + "\n").encode()


async def search_events(
    search: Callable[[], dict[str, Any]], scope: tuple[str, ...], limit: int
) -> AsyncIterator[bytes]:
    """Forward one final result or one error. A disconnected client never triggers a retry."""
    loop = asyncio.get_running_loop()
    # At most one packet per allowed batch, followed by a terminal packet.
    queue: asyncio.Queue[tuple[bool, bytes]] = asyncio.Queue(maxsize=len(scope) + 1)
    closed = Event()
    lock = Lock()
    sent: set[str] = set()
    start = perf_counter_ns()

    def publish(done: bool, event: dict) -> None:
        if not closed.is_set():
            loop.call_soon_threadsafe(queue.put_nowait, (done, _line(event)))

    def preview(part: list[dict]) -> None:
        if closed.is_set():
            return
        try:
            rows = _project(part, scope, limit)
            if not rows:
                return
            batch = rows[0]["batch_id"]
            with lock:
                if batch not in sent:
                    sent.add(batch)
                    publish(False, {"type": "preview", "batch_id": batch, "hits": rows})
        except Exception:
            # The observer cannot change the dense channel's success or ranking.
            return

    def produce() -> None:
        token = frame_observer.set(preview)
        try:
            with search_clock() as clock:
                result = jsonable_encoder(search())
                publish(
                    True, {"type": "final", "result": result, "timing": server_timing(clock, start)}
                )
        except HTTPException as exc:
            # The response has started. Only relay a safe public code.
            code = exc.detail.get("code") if isinstance(exc.detail, dict) else exc.detail
            if not isinstance(code, str) or not re.fullmatch("[a-z][a-z0-9_]{1,63}", code):
                code = "search_failed"
            publish(True, {"type": "error", "code": code, "status": exc.status_code})
        except Exception:
            publish(True, {"type": "error", "code": "search_failed", "status": 500})
        finally:
            frame_observer.reset(token)

    task = asyncio.create_task(run_in_threadpool(produce))
    try:
        while True:
            done, packet = await queue.get()
            yield packet
            if done:
                break
        await task
    finally:
        closed.set()
        # Do not start a second search on disconnect. A running sync reader
        # finishes under the same worker limit as a regular JSON request.


def stream_search(
    search: Callable[[], dict], batches: tuple[str, ...], limit: int
) -> StreamingResponse:
    return StreamingResponse(
        search_events(search, batches, limit),
        media_type="application/x-ndjson",
        headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
    )
