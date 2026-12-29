"""Add local, per-video captions to a verified VBS store. Dry-run by default."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sqlite3
import sys
import time
from contextlib import closing
from pathlib import Path
from typing import Any, Callable

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
if __name__ == "__main__":
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "RAYON_NUM_THREADS"):
        os.environ[key] = "1"

import numpy as np

from scripts.frame_text_queue import read_status, wait_for_ingest
from scripts.index_vbs_corpus import (
    BATCHES,
    GRAPH,
    _atomic,
    _commit_available,
    _completed,
    _lock,
    _ro,
    _space,
)
from scripts.index_vbs_corpus import STATE as T32_STATE
from scripts.index_vectors import _mapping_fingerprint, vector_receipt_prefix
from scripts.vbs_disk import PROJECT_RESERVE_GIB
from src import PROJECT_ROOT
from src.embedding import domain_captions
from src.indexing.vector_store import batch_collection_name, qdrant_for_batch
from src.ingest.vbs_state import vbs_embedding_root, vbs_state_config
from src.retrieval import frame_captions
from src.utils.io_helpers import load_config

_SHORT = "NusaPenida_Jul2022_0100"
STATE = PROJECT_ROOT / "data/state/frame-text/captions"
_MAX = 8192


def _path(path: Path) -> Path:
    if path.resolve() != path or path.is_symlink() or path.as_posix().startswith("//"):
        raise ValueError("Expected a direct local path")
    return path


def _plan(cfg: dict, ds: str, target: Path, videos: list[str] | None, limit: int | None) -> dict:
    batch = BATCHES[ds]
    prefix = vector_receipt_prefix(cfg["services"]["qdrant"], batch)
    with closing(_ro(Path(cfg["data"]["catalog_db"]))) as jobs:
        ready = _completed(jobs, ds, prefix)
    with closing(_ro(GRAPH / batch / "timeline.sqlite3")) as graph:
        if graph.execute("SELECT batch_id FROM header").fetchall() != [(batch,)]:
            raise ValueError("Mismatched graph batch")
        counts = dict(graph.execute("SELECT video_id,frames FROM videos WHERE topics>0"))
    if ds == "mvk1":
        ready &= {_SHORT}
    eligible = {v: counts[v] for v in ready if v in counts}
    previous = {}
    if target.exists():
        frame_captions.coverage(target, batch)
        with closing(_ro(target)) as db:
            previous = dict(db.execute("SELECT video_id,frames FROM videos"))
        if any(eligible.get(k) != n for k, n in previous.items()):
            raise ValueError("Published caption inventory no longer matches the active store")
    if videos is not None:
        if (
            len(videos) > 16
            or len(set(videos)) != len(videos)
            or not set(videos) <= eligible.keys()
        ):
            raise ValueError("Expected 1–16 distinct, ready videos in the selected batch")
        ids = videos
    else:
        # Interleave early OCR coverage and the remaining catalog so some
        # caption matches immediately support a same-frame OCR intersection.
        ids = sorted(eligible.keys() - previous.keys())
        ocr = PROJECT_ROOT / "data/state/frame-text/v3c.sqlite3"
        if ds == "v3c" and ocr.is_file():
            with closing(_ro(ocr)) as db:
                known = {v for (v,) in db.execute("SELECT video_id FROM videos")}
            ids.sort(key=lambda v: (v not in known, eligible[v] > 192, v))
        ids = ids[:limit]
    return {v: eligible[v] for v in ids}


def _read_video(
    cfg: dict, ds: str, video: str, count: int, jobs: sqlite3.Connection, db: sqlite3.Connection
) -> tuple[list[dict], np.ndarray, str]:
    batch = BATCHES[ds]
    if (
        not re.fullmatch(r"[a-zA-Z0-9_]{1,100}", video)
        or not 1 <= count <= _MAX
        or (ds == "mvk1" and video != _SHORT)
    ):
        raise ValueError("Invalid video or excessive frame count")
    opts = cfg["services"]["qdrant"]
    prefix = vector_receipt_prefix(opts, batch)
    if video not in _completed(jobs, ds, prefix, [video]):
        raise ValueError("Incomplete T-32 stages")
    receipt = jobs.execute(
        """SELECT s.fingerprint,v.source_sha256 FROM stages s
        JOIN videos v USING(batch_id,video_id) WHERE s.batch_id=? AND s.video_id=?
        AND s.stage_name='qdrant_vectors' AND s.state='completed' AND v.active=1""",
        (batch, video),
    ).fetchone()
    folder = vbs_embedding_root(cfg) / batch / domain_captions.MODEL_ID
    meta = _path(folder / f"{video}.json")
    file = _path(folder / f"{video}.npy")
    if meta.stat().st_size > 32 << 20 or file.stat().st_size > count * 1536 + 1024:
        raise ValueError("Unexpected embedding file size")
    doc = json.loads(meta.read_bytes())
    frames = doc["frames"]
    matrix = np.load(file, allow_pickle=False)
    if (
        doc["batch_id"] != batch
        or doc["video_id"] != video
        or doc["model_fingerprint"] != domain_captions.MODEL_ID
        or doc["vector_dimension"] != 768
        or len(frames) != count
        or matrix.shape != (count, 768)
        or matrix.dtype != np.float16
        or not np.isfinite(matrix).all()
    ):
        raise ValueError("Invalid frame mapping")
    collection = batch_collection_name(
        qdrant_for_batch(opts, batch)["collections"]["native_frames"], batch
    )
    fp = _mapping_fingerprint(doc, matrix, collection, prefix)
    if not receipt or receipt[0] != fp:
        raise ValueError("Vector receipt mismatch")
    # LHE stores the manifest hash in the job ledger and the MP4 hash
    # in every frame. Validate the link rather than comparing unlike digests.
    source_sha = receipt[1]
    if ds == "lhe":
        path = _path(Path(cfg["data"]["vbs_data_root"]) / "lhe/keyframes" / f"{video}.json")
        if path.stat().st_size > 16 << 20:
            raise ValueError("Oversized LHE manifest")
        raw = path.read_bytes()
        manifest = json.loads(raw)
        if hashlib.sha256(raw).hexdigest() != source_sha or manifest["video_id"] != video:
            raise ValueError("Mismatched LHE manifest")
        source_sha = manifest["source_sha256"]
    rows = db.execute(
        """SELECT batch_id, video_id, source_frame_idx,keyframe_ordinal,
                        timestamp_ms,image_uri,source_sha256,shot_id,extractor_version,index_ready
                        FROM canonical_frames WHERE batch_id=? AND video_id=?
                        ORDER BY keyframe_ordinal LIMIT ?""",
        (batch, video, count + 1),
    )
    fields = (
        "batch_id",
        "video_id",
        "source_frame_idx",
        "keyframe_ordinal",
        "timestamp_ms",
        "image_uri",
        "source_sha256",
        "shot_id",
        "extractor_version",
    )
    for k, (frame, record) in enumerate(zip(frames, rows, strict=True), 1):
        if (
            tuple(frame[name] for name in fields) + (1,) != tuple(record)
            or frame["batch_id"] != batch
            or frame["video_id"] != video
            or frame["keyframe_ordinal"] != k
            or frame["source_sha256"] != source_sha
        ):
            raise ValueError("Canonical frame or source mismatch")
    return frames, matrix, fp


def _verify_ready(cfg: dict, ds: str, video: str, jobs: sqlite3.Connection, fp: str) -> None:
    """Reject a receipt replaced between reading vectors and publishing their captions."""
    batch = BATCHES[ds]
    if (
        video
        not in _completed(
            jobs, ds, vector_receipt_prefix(cfg["services"]["qdrant"], batch), [video]
        )
        or not jobs.execute(
            """SELECT 1 FROM stages s JOIN videos v USING(batch_id,video_id)
        WHERE s.batch_id=? AND s.video_id=? AND s.stage_name='qdrant_vectors'
        AND s.state='completed' AND s.fingerprint=? AND v.active=1""",
            (batch, video, fp),
        ).fetchone()
    ):
        raise ValueError("Source is no longer active or its vectors changed")


def _produce(
    root: Path, ds: str, video: str, source: tuple, generate: Callable
) -> tuple[str, list[tuple[int, int, int, str]]]:
    frames, matrix, fp = source
    digest = hashlib.sha256(fp.encode())
    if ds == "mvk1":
        folder = root / "mvk/small-keyframes/MVK1"
        image = _path(folder / f"{video}.jpg")
        manifest = _path(folder / f"{video}.json")
        if image.stat().st_size > 1 << 20 or manifest.stat().st_size > 16384:
            raise ValueError("Oversized midpoint")
        raw = manifest.read_bytes()
        data = json.loads(raw)
        actual = hashlib.sha256(image.read_bytes()).hexdigest()
        if (
            len(frames) != 1
            or video != _SHORT
            or Path(frames[0]["image_uri"]) != image
            or frames[0]["extractor_version"]
            != "vbs-mvk1-small-midpoint-v1-" + hashlib.sha256(raw).hexdigest()[:16]
            or data["video_id"] != video
            or data["metadata_sha256"] != frames[0]["source_sha256"]
            or len(data["frames"]) != 1
            or data["frames"][0]["sha256"] != actual
        ):
            raise ValueError("MVK1 fallback image mismatch")
        digest.update(actual.encode())
    texts = generate(matrix)
    return digest.hexdigest(), [
        (f["source_frame_idx"], f["keyframe_ordinal"], f["timestamp_ms"], text)
        for f, text in zip(frames, texts, strict=True)
    ]


class _Pause(Exception):
    pass


def run(
    ds: str, *, videos: list[str] | None, limit: int | None, write: bool, v3c_v2: bool = False
) -> dict[str, Any]:
    """Plan from completed receipts. Hold no database transaction during inference."""
    if v3c_v2 and ds != "v3c":
        raise ValueError("The second caption bank is V3C-only")
    state_dir = STATE.with_name("captions-v2") if v3c_v2 else STATE
    base = load_config()
    batch = BATCHES[ds]
    cfg = vbs_state_config(base, batch)
    if base is cfg:
        raise ValueError("An active VBS database pair is required")
    root = Path(cfg["data"]["vbs_data_root"])
    parent = Path(cfg["data"]["artifact_db"]).parent
    filename = f"{batch}-v2.sqlite3" if v3c_v2 else f"{batch}.sqlite3"
    target = _path(parent / "frame-captions" / filename)
    engine = "siglip2-template-v1:" + (
        domain_captions.V3C_FINGERPRINT if ds == "v3c" else domain_captions.FINGERPRINT
    )
    if v3c_v2:
        engine = "siglip2-template-v2:" + domain_captions.V3C_V2_FINGERPRINT
    status = dict(
        pid=os.getpid(),
        dataset=ds,
        engine=engine,
        write=write,
        started=time.time(),
        added=0,
        frames=0,
        errors={},
        skipped=0,
    )

    def mark(state: str, **extra: Any) -> None:
        status.update(state=state, updated=time.time(), **extra)
        if write:
            _atomic(state_dir / f"{ds}.json", status)

    def guard(*, threshold: float = 2.35) -> None:
        while True:
            if (state_dir / "pause").exists():
                raise _Pause
            free = _space(root)
            if free[str(PROJECT_ROOT)] <= PROJECT_RESERVE_GIB or free[str(root)] <= 28.1:
                raise RuntimeError("Disk reserve reached")
            commit = _commit_available()
            if commit is None or commit >= threshold:
                mark("running", commit=commit, processed=0)
                return
            mark("waiting_memory", commit=commit, processed=0)
            time.sleep(15)

    try:
        plan = _plan(cfg, ds, target, videos, limit)
        if target.exists():
            status["coverage"] = frame_captions.coverage(target, batch)
            if status["coverage"]["engine"] != engine:
                raise ValueError("Caption engine mismatch")
        mark("planned", planned=len(plan), planned_frames=sum(plan.values()), first=list(plan)[:4])
        if not write or not plan:
            if write:
                mark("up_to_date")
            return status
        guard(threshold=2.75)
        generate = (
            domain_captions.build_v3c_v2_bank() if v3c_v2 else domain_captions.build_bank(batch)
        )
        with (
            closing(_ro(Path(cfg["data"]["catalog_db"]))) as jobs,
            closing(_ro(Path(cfg["data"]["artifact_db"]))) as db,
            closing(frame_captions.open_writer(target, batch, engine)) as out,
        ):
            failures = 0
            for video, count in plan.items():
                status.update(video=video, total=count)
                guard()
                try:
                    source = _read_video(cfg, ds, video, count, jobs, db)
                    digest, rows = _produce(root, ds, video, source, generate)
                    for attempt in range(7):
                        _verify_ready(cfg, ds, video, jobs, source[2])
                        try:
                            added = frame_captions.append_video(
                                out, video, source[0][0]["source_sha256"], digest, rows
                            )
                            break
                        except sqlite3.OperationalError as exc:
                            # A reader can delay COMMIT. Retry only after SQLite rolled back.
                            code = getattr(exc, "sqlite_errorcode", 0) & 0xFF
                            if code != sqlite3.SQLITE_BUSY or out.in_transaction or attempt == 6:
                                raise
                            mark("waiting_reader", busy_retries=status.get("busy_retries", 0) + 1)
                            time.sleep(min(2**attempt, 8))
                            guard()
                    if added:
                        status["added"] += 1
                        status["frames"] += len(rows)
                        status["coverage"] = frame_captions.counters(out, batch)
                    else:
                        status["skipped"] += 1
                    failures = 0
                except (ValueError, KeyError, FileNotFoundError) as exc:
                    status["errors"][video] = str(exc)[:150]
                    failures += 1
                    if failures >= 3:
                        raise
                mark("running", processed=count)
        mark(
            "incomplete" if status["errors"] else "complete",
            coverage=frame_captions.coverage(target, batch),
        )
        return status
    except _Pause:
        mark("paused")
        return status
    except Exception as exc:
        mark("stopped", reason=type(exc).__name__)
        raise


def main(argv: list[str] | None = None) -> int:
    """Require explicit consent for a write and for draining a full snapshot."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=[*sorted(BATCHES), "all"], required=True)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--videos", nargs="+")
    group.add_argument("--limit", type=int)
    group.add_argument("--full", action="store_true")
    parser.add_argument("--write", action="store_true")
    parser.add_argument(
        "--v3c-v2",
        action="store_true",
        help="Build the separate V3C v2 index, leaving the original templates and status intact",
    )
    parser.add_argument(
        "--follow-ingest", action="store_true", help="Recheck new V3C batches after --full"
    )
    args = parser.parse_args(argv)
    if args.v3c_v2 and args.dataset != "v3c":
        parser.error("--v3c-v2 requires --dataset v3c")
    state_dir = STATE.with_name("captions-v2") if args.v3c_v2 else STATE
    if args.limit is not None and not 1 <= args.limit <= 64:
        parser.error("--limit must be in 1..64")
    if args.dataset == "all" and args.videos:
        parser.error("Explicit videos must belong to one dataset")
    if args.write and not (args.videos or args.limit or args.full):
        parser.error("Choose --videos, --limit or --full explicitly")
    if args.follow_ingest and not (args.write and args.full and args.dataset in ("all", "v3c")):
        parser.error("--follow-ingest requires --write --full --dataset all or v3c")
    limit = args.limit if args.limit or args.full else 4
    datasets = ["mvk1", "lhe", "mvk2", "v3c"] if args.dataset == "all" else [args.dataset]

    def process() -> int:
        # Publish and verify one short pass in every collection before the full queue.
        passes = [2, None] if args.write and args.full and args.dataset == "all" else [limit]
        failed = set()
        producer = T32_STATE / "status.json"
        cursor = read_status(producer) if args.follow_ingest else None
        for size in passes:
            for ds in datasets:
                if ds in failed:
                    continue
                result = run(
                    ds, videos=args.videos, limit=size, write=args.write, v3c_v2=args.v3c_v2
                )
                print(json.dumps(result), flush=True)
                if result["errors"]:
                    failed.add(ds)
                if result["state"] == "paused":
                    return int(bool(failed))
        while cursor is not None and "v3c" not in failed:
            cursor = wait_for_ingest(producer, cursor, state_dir / "pause")
            if cursor is None:
                if (state_dir / "pause").exists():
                    _atomic(
                        state_dir / "v3c.json", dict(result, state="paused", updated=time.time())
                    )
                break
            result = run("v3c", videos=None, limit=None, write=True, v3c_v2=args.v3c_v2)
            print(json.dumps(result), flush=True)
            if result["errors"]:
                failed.add("v3c")
            if result["state"] == "paused":
                break
        return int(bool(failed))

    if not args.write:
        return process()
    _path(state_dir).mkdir(parents=True, exist_ok=True)
    for ds in datasets:
        for filename in ("worker.lock", ds + ".json", ds + ".tmp"):
            _path(state_dir / filename)
    with _lock(state_dir / "worker.lock"):
        return process()


if __name__ == "__main__":
    raise SystemExit(main())
