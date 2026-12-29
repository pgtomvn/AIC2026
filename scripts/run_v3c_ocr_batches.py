"""Append a snapshot of verified V3C videos to the frame OCR sidecar in small CPU batches."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from collections import deque
from collections.abc import Callable, Iterator
from contextlib import closing
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

if __name__ == "__main__":
    for key in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[key] = "1"

from scripts import build_v3c_ocr as builder
from scripts.frame_text_queue import read_status, wait_for_ingest
from scripts.index_vbs_corpus import STATE as T32_STATE
from scripts.index_vbs_corpus import _atomic, _commit_available, _completed, _lock, _space
from scripts.index_vectors import vector_receipt_prefix
from scripts.vbs_disk import PROJECT_RESERVE_GIB
from src import PROJECT_ROOT
from src.ingest.vbs_state import vbs_state_config
from src.retrieval.v3c_ocr import coverage
from src.utils.io_helpers import load_config

STATE = builder.DEFAULT_INDEX.parent / "v3c-ocr"
MAX_FRAMES = 192
MAX_SINGLE = 4096


class _Paused(Exception):
    pass


def _active() -> dict:
    base = load_config()
    cfg = vbs_state_config(base, builder.BATCH)
    if cfg is base:
        raise ValueError("An active VBS database pair is required")
    return cfg


def _current_ingest() -> set[str]:
    """T32 owns its own status and lock. Never touch either for writing."""
    status = read_status(T32_STATE / "status.json")
    current = status.get("current") or {}
    if current.get("dataset") == "v3c" and status.get("state") in {
        "running",
        "retry",
        "waiting_memory",
    }:
        return set(current["videos"])
    return set()


def _mixed(counts: dict[str, int]) -> Iterator[str]:
    """Interleave shortest, ordinary (ID order), and one long clip every four pairs."""
    short = deque(sorted((v for v, n in counts.items() if n <= 32), key=lambda v: (counts[v], v)))
    normal = deque(sorted(v for v, n in counts.items() if 32 < n <= MAX_FRAMES))
    long = deque(sorted(v for v, n in counts.items() if n > MAX_FRAMES))
    while short or normal or long:
        for queue in (short, normal) * 4 + (long,):
            if queue:
                yield queue.popleft()


def _batches(counts: dict[str, int], *, keep_order: bool = False) -> Iterator[list[str]]:
    batch = []
    total = 0
    for video in counts if keep_order else _mixed(counts):
        n = counts[video]
        if batch and (len(batch) == 4 or total + n > MAX_FRAMES):
            yield batch
            batch = []
            total = 0
        batch.append(video)
        total += n
    if batch:
        yield batch


def _plan(
    cfg: dict, retry: set[str], first: tuple[str, ...] = ()
) -> tuple[list[list[str]], dict, dict[str, int]]:
    """Read small metadata tables once. Revalidate canonical frames just before each video."""
    with closing(builder._read(builder.GRAPH)) as db:
        if db.execute("SELECT batch_id FROM header").fetchall() != [(builder.BATCH,)]:
            raise ValueError("Unexpected Graph timeline")
        counts = {v: n for v, n in db.execute("SELECT video_id,frames FROM videos WHERE topics>0")}
    if any(not re.fullmatch("[0-9]{5}", v) for v in counts):
        raise ValueError("Invalid V3C timeline inventory")
    prefix = vector_receipt_prefix(cfg["services"]["qdrant"], builder.BATCH)
    with closing(builder._read(Path(cfg["data"]["catalog_db"]))) as db:
        ready = _completed(db, "v3c", prefix)
    overlap = _current_ingest()
    verified = (ready & counts.keys()) - overlap
    completed = {}
    previous = dict(videos=0, frames=0, frames_with_text=0)
    if builder.DEFAULT_INDEX.exists():
        previous = coverage(builder.DEFAULT_INDEX)
        with closing(builder._read(builder.DEFAULT_INDEX)) as db:
            completed = dict(db.execute("SELECT video_id,frames FROM videos"))
            actual = dict(db.execute("SELECT video_id,count(*) FROM frames GROUP BY video_id"))
        if completed != actual:
            raise ValueError("Incomplete frame OCR sidecar. Refusing to modify it.")
    errors = {}
    pending = {}
    for video in verified:
        if type(counts[video]) is not int or counts[video] < 1:
            errors[video] = "invalid_frame_count"
        elif video in completed:
            if completed[video] != counts[video]:
                errors[video] = "changed_frame_count"
        elif counts[video] > MAX_SINGLE:
            errors[video] = "more_than_4096_frames"
        else:
            pending[video] = counts[video]
    priority = {v: pending[v] for v in first if v in pending}
    queue = list(_batches(priority, keep_order=True))
    for failed_before in (False, True):
        queue.extend(
            _batches(
                {
                    v: n
                    for v, n in pending.items()
                    if v not in priority and (v in retry) == failed_before
                }
            )
        )
    status = dict(
        priority=dict(
            queued=list(priority),
            already_done=[v for v in first if v in completed],
            unavailable=[v for v in first if v not in priority and v not in completed],
        ),
        snapshot_at=time.time(),
        verified_videos=len(verified),
        verified_frames=sum(
            counts[v] for v in verified if type(counts[v]) is int and counts[v] > 0
        ),
        deferred=dict(
            ingest=sorted(overlap),
            missing_receipts=sorted(counts.keys() - ready),
            missing_graph=sorted(ready - counts.keys()),
            outside_snapshot=sorted(completed.keys() - verified),
        ),
        coverage=previous,
        errors=errors,
        queued_videos=len(pending),
        queued_frames=sum(pending.values()),
        queued_batches=len(queue),
        prior_failed=sorted(retry & pending.keys()),
        first_batches=queue[:3],
    )
    return queue, status, pending


def _disk(root: Path) -> dict:
    free = _space(root)
    if free[str(PROJECT_ROOT)] <= PROJECT_RESERVE_GIB or free[str(root)] <= 28:
        raise RuntimeError("Disk reserve reached")
    return free


def _event(video: str, **details) -> None:
    with (STATE / "events.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(dict(time=time.time(), video=video, **details)) + "\n")


class _Worker:
    def __init__(
        self, limit: int | None, previous: dict, first: tuple[str, ...] = (), *, threads: int = 1
    ):
        self.first = first
        self.retry = set(previous.get("prior_failed", [])) | set(previous.get("errors", {}))
        self.limit = limit
        self.status = dict(
            pid=os.getpid(),
            start=time.time(),
            max_batches=limit,
            ocr_threads=threads,
            batches=0,
            added_videos=0,
            added_frames=0,
            prior_failed=sorted(self.retry),
            current={},
            errors={},
        )

    def mark(self, state: str, **values) -> None:
        self.status.update(state=state, updated=time.time(), **values)
        _atomic(STATE / "status.json", self.status)

    def guard(self, root: Path, *, boundary: bool = True) -> None:
        """Honor pause at video boundaries. A memory wait can safely abort uncommitted work."""
        if boundary and (STATE / "pause").exists():
            raise _Paused
        if boundary:
            self.status["free_gib"] = _disk(root)
        available = _commit_available()
        while available is not None and available < 2.5:
            if (STATE / "pause").exists():
                raise _Paused
            self.mark("waiting_memory", available_commit_gib=available)
            time.sleep(15)
            if (STATE / "pause").exists():
                raise _Paused
            self.status["free_gib"] = _disk(root)
            available = _commit_available()
        self.status["available_commit_gib"] = available
        if self.status.get("state") == "waiting_memory":
            self.mark("running")

    def run(self) -> int:
        self.mark("starting")
        try:
            cfg = _active()
            root = Path(cfg["data"]["vbs_data_root"])
            self.guard(root)
            queue, plan, sizes = _plan(cfg, self.retry, self.first)
            self.mark("running", **plan)
            if queue:
                self.guard(root)
                engine, recognize = builder._ocr(
                    cfg["models"]["reference_provisioning"]["rapidocr"],
                    threads=self.status["ocr_threads"],
                )
                with closing(builder._index(builder.DEFAULT_INDEX, engine)) as db:
                    self.process(cfg, root, queue, db, recognize, sizes)
            if self.status["errors"]:
                self.mark("incomplete")
                return 1
            self.mark("limited" if self.status["batches"] < len(queue) else "snapshot_complete")
            return 0
        except _Paused:
            self.mark("paused")
            return 0
        except BaseException as exc:
            self.mark("stopped", reason=type(exc).__name__)
            raise

    def process(
        self,
        cfg: dict,
        root: Path,
        queue: list[list[str]],
        db,
        recognize: Callable,
        sizes: dict[str, int],
    ) -> None:
        status = self.status
        for batch in queue[: self.limit]:
            for video in batch:
                self.guard(root)
                current = dict(batch=batch, video=video, processed=0)
                self.mark("running", current=current)
                start = time.monotonic()
                if video in _current_ingest():
                    status["errors"][video] = "ingest_in_progress"
                    _event(video, error="ingest_in_progress")
                    continue

                def guarded(raw):
                    self.guard(root, boundary=False)
                    result = recognize(raw)
                    current["processed"] += 1
                    # Model initialization or an inference can lower free commit.
                    # Wait here with the unfinished video before the next image.
                    self.guard(root, boundary=False)
                    if current["processed"] % 32 == 0:
                        self.mark("running", free_gib=_disk(root))
                    return result

                try:
                    frames = builder.select_frames(cfg, [video], MAX_SINGLE)[video]
                    if len(frames) != sizes[video]:
                        raise ValueError("Timeline changed after planning")
                    current["frames"] = len(frames)
                    while True:
                        try:
                            added = builder.append_video(
                                db, frames, root / "v3c" / "keyframes", guarded
                            )
                            break
                        except RuntimeError as exc:
                            # The builder has its own 2.3 GiB check before opening each file.
                            if "free commit" not in str(exc):
                                raise
                            current["processed"] = 0
                            current["memory_retries"] = current.get("memory_retries", 0) + 1
                            self.guard(root)
                except (OSError, ValueError) as exc:
                    # A missing or corrupt image should not strand the other videos.
                    _disk(root)
                    status["errors"][video] = type(exc).__name__
                    _event(video, error=type(exc).__name__)
                    self.mark("running")
                    continue
                if added:
                    status["added_videos"] += 1
                    status["added_frames"] += len(frames)
                _event(
                    video,
                    added=added,
                    frames=len(frames),
                    seconds=round(time.monotonic() - start, 3),
                )
                self.mark("running", coverage=coverage(builder.DEFAULT_INDEX), current={})
            status["batches"] += 1
            self.mark("running", current={})


def main(argv: list[str] | None = None) -> int:
    """Dry-run by default. A write needs an explicit batch count or a full snapshot."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    parser.add_argument(
        "--ocr-threads",
        type=int,
        choices=(1, 2),
        default=1,
        help="CPU threads per ONNX operator, with one video and one writer at a time",
    )
    parser.add_argument(
        "--follow-ingest", action="store_true", help="Recheck new T-32 batches after --full"
    )
    parser.add_argument(
        "--first",
        nargs="+",
        default=[],
        help="Give ready unprocessed IDs their own first batch(es)",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--max-batches", type=int)
    mode.add_argument(
        "--full", action="store_true", help="Drain only the current verified inventory"
    )
    args = parser.parse_args(argv)
    first = tuple(args.first)
    if (
        len(first) > 16
        or len(first) != len(set(first))
        or any(not re.fullmatch("[0-9]{5}", v) for v in first)
    ):
        parser.error("--first needs 1–16 distinct five-digit V3C IDs")
    if args.max_batches is not None and args.max_batches < 1:
        parser.error("--max-batches must be positive")
    if args.write and args.max_batches is None and not args.full:
        parser.error("Use --write with --max-batches N or --full")
    if args.follow_ingest and not (args.write and args.full):
        parser.error("--follow-ingest requires --write --full")
    if not args.write:
        cfg = _active()
        previous_path = STATE / "status.json"
        previous = read_status(previous_path)
        queue, plan, _ = _plan(cfg, _Worker(args.max_batches, previous).retry, first)
        preview = dict(write=False, ocr_threads=args.ocr_threads, **plan)
        print(json.dumps(dict(planned_batches=len(queue[: args.max_batches]), **preview)))
        return 0
    for path in (
        STATE,
        STATE / "worker.lock",
        STATE / "events.jsonl",
        STATE / "status.json",
        STATE / "status.tmp",
    ):
        if path.resolve() != path or path.is_symlink():
            raise ValueError("OCR state must be a direct local path")
    STATE.mkdir(parents=True, exist_ok=True)
    with _lock(STATE / "worker.lock"):
        path = STATE / "status.json"
        previous = read_status(path)
        producer = T32_STATE / "status.json"
        cursor = read_status(producer) if args.follow_ingest else None
        while True:
            worker = _Worker(args.max_batches, previous, first, threads=args.ocr_threads)
            result = worker.run()
            print(json.dumps(worker.status), flush=True)
            if cursor is None or worker.status["state"] != "snapshot_complete":
                return result
            cursor = wait_for_ingest(producer, cursor, STATE / "pause")
            if cursor is None:
                if (STATE / "pause").exists():
                    worker.mark("paused")
                return result
            previous = worker.status


if __name__ == "__main__":
    raise SystemExit(main())
