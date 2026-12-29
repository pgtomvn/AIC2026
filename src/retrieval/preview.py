"""Request-local observer of completed VBS vector reads, independent of the final ranking."""

from __future__ import annotations

from collections.abc import Callable
from contextvars import ContextVar

Observer = Callable[[list[dict]], None]
frame_observer: ContextVar[Observer | None] = ContextVar("vbs_frame_observer", default=None)
