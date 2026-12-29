"""Read VBS checkpoints and check their recorded processes without taking writer locks."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.frame_text_queue import read_status
from src import PROJECT_ROOT

_WORKERS = {
    "ingest": ("vbs-corpus/status.json", "index_vbs_corpus.py"),
    "ocr": ("frame-text/v3c-ocr/status.json", "run_v3c_ocr_batches.py"),
    "caption_v3c_v2": ("frame-text/captions-v2/v3c.json", "build_frame_captions.py"),
    **{
        f"caption_{ds}": (f"frame-text/captions/{ds}.json", "build_frame_captions.py")
        for ds in ("v3c", "mvk1", "mvk2", "lhe")
    },
}


def _identity(pid: int) -> tuple[float, list[str]] | None:
    try:
        import psutil
    except ImportError as exc:
        raise RuntimeError("Use the competition runtime to verify worker processes") from exc
    try:
        process = psutil.Process(pid)
        return process.create_time(), process.cmdline()
    except psutil.NoSuchProcess:
        return None
    except psutil.AccessDenied as exc:
        raise PermissionError("Cannot inspect recorded PID") from exc


def _process(row: dict, script: str) -> str:
    pid = row.get("pid")
    started = row.get("start", row.get("started"))
    if type(pid) is not int or not 0 < pid < 2**32 or type(started) not in (int, float):
        return "unknown"
    try:
        identity = _identity(pid)
    except PermissionError:
        return "unknown"
    if identity is None:
        return "absent"
    created, command = identity
    if created > started + 1:
        return "reused_pid"
    if not command:
        return "unknown"
    args = iter(command[1:])
    entry = ""
    for arg in args:
        if arg in ("-X", "-W"):
            next(args, None)
        elif arg in ("-c", "-m"):
            break
        elif not arg.startswith("-"):
            entry = arg
            break
    if Path(entry).name != script:
        return "different_command"
    return "matched"


def snapshot(root: Path) -> dict:
    """Return process evidence separately from stored state, including carried counts."""
    result = {}
    for name, (relative, script) in _WORKERS.items():
        path = root / relative
        try:
            row = read_status(path)
        except (OSError, ValueError) as exc:
            result[name] = {"error": type(exc).__name__}
            continue
        if not isinstance(row, dict) or not isinstance(row.get("errors", {}), dict):
            result[name] = {"error": "InvalidCheckpoint"}
            continue
        if not row:
            result[name] = {"checkpoint": "missing"}
            continue
        result[name] = {
            "pid": row.get("pid"),
            "process": _process(row, script),
            "checkpoint": row.get("state"),
            "pause_requested": (path.parent / "pause").exists(),
            **{
                key: row[key]
                for key in (
                    "updated",
                    "phase",
                    "verified_source",
                    "verified_at",
                    "verified",
                    "coverage",
                    "ocr_threads",
                    "current",
                    "video",
                    "processed",
                    "batches",
                    "reason",
                )
                if key in row
            },
            "error_count": len(row.get("errors", {})),
        }
    return {"observed": time.time(), "workers": result}


if __name__ == "__main__":
    print(json.dumps(snapshot(PROJECT_ROOT / "data/state"), indent=2))
