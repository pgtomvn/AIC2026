"""Request-local timings for browser search. Never put queries or IDs in headers."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from time import perf_counter_ns
from typing import TYPE_CHECKING, ParamSpec, TypeVar

if TYPE_CHECKING:
    from starlette.types import ASGIApp, Message, Receive, Scope, Send


_STAGES = (
    "total",
    "kis",
    "prepare",
    "encode",
    "lexical",
    "sqlite",
    "temporal",
    "verify",
    "raw_refine",
    "qdrant",
    "fusion",
    "diversify",
    "graph_topic",
    "graph_wait",
    "graph_object",
    "merge",
    "graph_context",
)
_active: ContextVar[dict[str, int] | None] = ContextVar("search_timings", default=None)
_P = ParamSpec("_P")
_T = TypeVar("_T")


def record_duration(stage: str, elapsed_ns: int) -> None:
    """Record only fixed metrics on the request thread, including joined worker time."""
    timings = _active.get()
    if timings is not None and stage in _STAGES:
        timings[stage] = timings.get(stage, 0) + max(0, elapsed_ns)


def timed(stage: str, call: Callable[_P, _T], /, *args: _P.args, **kwargs: _P.kwargs) -> _T:
    """Measure repeated synchronous steps including failed attempts that may fall back."""
    if _active.get() is None:
        return call(*args, **kwargs)
    start = perf_counter_ns()
    try:
        return call(*args, **kwargs)
    finally:
        record_duration(stage, perf_counter_ns() - start)


@contextmanager
def search_clock() -> Iterator[dict[str, int]]:
    """Collect the same metrics for JSON and for a streaming response's last record."""
    timings: dict[str, int] = {}
    token = _active.set(timings)
    try:
        yield timings
    finally:
        _active.reset(token)


def server_timing(timings: dict[str, int], start: int) -> str:
    timings["total"] = perf_counter_ns() - start
    return ", ".join(
        f"{name};dur={timings[name] / 1_000_000:.2f}" for name in _STAGES if name in timings
    )


class SearchTimingMiddleware:
    """Measure until ASGI response headers, including validation and JSON serialization."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if (
            scope["type"] != "http"
            or scope["method"] != "POST"
            or scope["path"]
            not in {
                "/v1/search",
                "/v1/search/frame-text",
                "/v1/search/clues",
            }
        ):
            await self.app(scope, receive, send)
            return

        start = perf_counter_ns()

        async def send_timed(message: Message) -> None:
            if message["type"] == "http.response.start" and 200 <= message["status"] < 300:
                value = server_timing(timings, start)
                headers = [*message.get("headers", ()), (b"server-timing", value.encode("ascii"))]
                message = {**message, "headers": headers}
            await send(message)

        with search_clock() as timings:
            await self.app(scope, receive, send_timed)
