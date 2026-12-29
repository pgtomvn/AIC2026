"""Read the corpus writer's checkpoints without blocking its Windows file replacement."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path


def read_status(path: Path) -> dict:
    """Use FILE_SHARE_DELETE on Windows so T-32 can publish a new status while we read."""
    try:
        if os.name != "nt":
            return json.loads(path.read_bytes())
        import _winapi
        import msvcrt

        share_read_write_delete = 1 | 2 | 4
        handle = _winapi.CreateFile(
            str(path), _winapi.GENERIC_READ, share_read_write_delete, 0, _winapi.OPEN_EXISTING, 0, 0
        )
        try:
            fd = msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY)
        except OSError:
            _winapi.CloseHandle(handle)
            raise
        with os.fdopen(fd, "rb") as stream:
            return json.load(stream)
    except FileNotFoundError:
        return {}


def wait_for_ingest(path: Path, previous: dict, pause: Path) -> dict | None:
    """Replan after a verified batch. Stop following a stopped or stale producer."""
    while not pause.exists():
        status = read_status(path)
        if not status:
            break
        # A new last batch can arrive while processing an earlier snapshot,
        # even if the producer has already exited by the time we get here.
        if (status.get("start"), status.get("batches")) != (
            previous.get("start"),
            previous.get("batches"),
        ):
            return status
        if status.get("state") not in {"running", "waiting_memory", "retry", "starting"}:
            break
        if time.time() - status.get("updated", 0) >= 1800:
            break
        time.sleep(15)
    return None
