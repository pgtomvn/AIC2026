"""Append the official small VBS corpus in bounded, restartable local batches."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sqlite3
import sys
import time
from collections import Counter, defaultdict
from collections.abc import Iterator
from contextlib import closing, contextmanager
from pathlib import Path
from urllib.parse import urlsplit

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.import_vbs import _ensure_loopback_no_proxy, run_import
from scripts.index_vectors import vbs_vector_probe, vector_receipt_prefix
from scripts.vbs_disk import PROJECT_RESERVE_GIB
from src import PROJECT_ROOT
from src.indexing.text_store import TextStore
from src.indexing.vector_store import qdrant_for_batch
from src.ingest.ledger import JobLedger
from src.ingest.vbs_importer import (
    DEFAULT_BATCH_BY_DATASET as BATCHES,
)
from src.ingest.vbs_importer import VbsImporter, resolve_vbs_data_root, v3c_part_for_video_id
from src.ingest.vbs_state import vbs_state_config
from src.utils.io_helpers import load_config

TARGETS = {"v3c": 28450, "mvk1": 1373, "mvk2": 1819, "lhe": 75}
STATE = PROJECT_ROOT / "data/state/vbs-corpus"
GRAPH = PROJECT_ROOT / "data/graphs"
FIRST = {
    "v3c": ["17618"],
    "mvk1": ["Fiji_Jan2011_0003", "Jeju_Jul2022_0029", "NusaPenida_Jul2022_0100"],
    "mvk2": ["Sydney_2023_0036", "Sydney_2023_0038"],
}


def inventory(root: Path) -> dict[str, set[str]]:
    """Use the published small MP4 list even during MVK2 frame preparation."""
    (receipt,) = (root / "mvk/small/MVK2").glob("*-SHA256.txt")
    rows = [
        line.rsplit(None, 1)
        for line in receipt.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]
    if len(rows) != TARGETS["mvk2"] or any(
        not re.fullmatch("[a-fA-F0-9]{64}", h) or not n.endswith(".mp4") for n, h in rows
    ):
        raise ValueError("Invalid MVK2 manifest")
    ids = {
        "v3c": {f"{i:05d}" for i in range(1, TARGETS["v3c"] + 1)},
        "mvk1": {
            f"{p.parent.name}_{p.stem}"
            for p in (root / "mvk/information/metadata").glob("*/*.json")
        },
        "mvk2": {Path(n).stem for n, _ in rows},
        "lhe": {f"LHE{i:02d}" for i in range(1, TARGETS["lhe"] + 1)},
    }
    for ds, videos in ids.items():
        if len(videos) != TARGETS[ds] or any(
            not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,127}", v) for v in videos
        ):
            raise ValueError(f"Unexpected inventory for {ds}")
    return ids


def schedule(todo: dict[str, set[str]], size: int) -> Iterator[tuple[str, list[str]]]:
    """Interleave sources, cycling through V3C starting at the last expansion."""
    queues = {}
    for ds, names in todo.items():
        priority = [v for v in FIRST.get(ds, ()) if v in names]
        rest = sorted(names.difference(priority), key=lambda v: (ds == "v3c" and v < "17732", v))
        queues[ds] = priority + rest
    for offset in range(0, max(map(len, queues.values()), default=0), size):
        for ds, names in queues.items():
            if part := names[offset : offset + size]:
                yield ds, part


def _ro(path: Path) -> sqlite3.Connection:
    return sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=30)


def _completed(
    db: sqlite3.Connection, ds: str, prefix: str, ids: list[str] | None = None
) -> set[str]:
    stages = {"vbs_frames", "vbs_metadata", "qdrant_vectors"}
    if ds == "v3c":
        stages.update(("vbs_asr", "vbs_asr_meili"))
    sql = """SELECT s.video_id,s.stage_name,s.fingerprint FROM stages s JOIN videos v
             USING(batch_id,video_id) WHERE s.batch_id=? AND v.active=1 AND s.state='completed'"""
    if ids is not None:
        sql += " AND s.video_id IN (" + ",".join("?" * len(ids)) + ")"
    ready = defaultdict(set)
    for vid, stage, fp in db.execute(sql, [BATCHES[ds], *(ids or [])]):
        if stage != "qdrant_vectors" or fp.startswith(prefix):
            ready[vid].add(stage)
    return {v for v, done in ready.items() if done >= stages}


def checkpoint(cfg: dict, ds: str) -> dict[str, tuple[int, int]]:
    """Intersect active ledger, target-specific receipts, frame counts and Graph."""
    batch = BATCHES[ds]
    prefix = vector_receipt_prefix(cfg["services"]["qdrant"], batch)
    graph = GRAPH / batch / "timeline.sqlite3"
    if not graph.is_file():
        return {}
    with closing(_ro(PROJECT_ROOT / cfg["data"]["catalog_db"])) as db:
        ready = _completed(db, ds, prefix)
    with closing(_ro(graph)) as db:
        graph_counts = dict(db.execute("SELECT video_id,frames FROM videos WHERE topics>0"))
    with closing(_ro(PROJECT_ROOT / cfg["data"]["artifact_db"])) as db:
        counts = db.execute(
            """SELECT video_id,count(*) FROM canonical_frames WHERE batch_id=?
            GROUP BY video_id HAVING min(index_ready)=1""",
            (batch,),
        ).fetchall()
        cues = dict(
            db.execute(
                """SELECT video_id,count(*) FROM canonical_text_segments
            WHERE batch_id=? AND kind='asr' AND index_ready=1 GROUP BY video_id""",
                (batch,),
            )
        )
    return {v: (n, cues.get(v, 0)) for v, n in counts if v in ready and graph_counts.get(v) == n}


@contextmanager
def _lock(path: Path) -> Iterator[None]:
    with path.open("a+b") as lock:
        lock.seek(0)
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield  # Closing the handle releases the lock, including on process exit.


def _atomic(path: Path, data: dict) -> None:
    temp = path.with_suffix(".tmp")
    with temp.open("w", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2)
        stream.flush()
        os.fsync(stream.fileno())
    # On Windows a short-lived status reader can hold the destination
    # without FILE_SHARE_DELETE. Reuse the flushed file after the reader exits.
    for attempt in range(9):
        try:
            temp.replace(path)
            return
        except PermissionError:
            if os.name != "nt" or attempt == 8:
                raise
            time.sleep(min(0.05 * 2**attempt, 0.5))


MAX_SILENT_REQUEUE = 8


def _space(root: Path) -> dict[str, float]:
    free = {}
    for folder, min_gib in [(root, 28), (PROJECT_ROOT, PROJECT_RESERVE_GIB)]:
        available = shutil.disk_usage(folder).free / 2**30
        if available < min_gib:
            raise RuntimeError(f"Low disk space at {folder}")
        free[str(folder)] = round(available, 2)
    return free


def _commit_available() -> float | None:
    """System-wide free commit in GiB. File cache makes physical RAM alone misleading."""
    if os.name != "nt":
        return None
    import ctypes

    stats = (ctypes.c_ulonglong * 8)()
    stats[0] = ctypes.sizeof(stats)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stats)):
        raise ctypes.WinError()
    return stats[4] / 2**30


class Audit:
    """Read actual services instead of treating submitted write tasks as receipts."""

    def __init__(self, cfg: dict):
        self.cfg = cfg
        meili = cfg["services"]["meilisearch"]
        q = qdrant_for_batch(cfg["services"]["qdrant"], BATCHES["v3c"])
        for service in (q, meili):
            if urlsplit(service["url"]).hostname not in {"localhost", "127.0.0.1", "::1"}:
                raise ValueError("This runner requires loopback services")
        if q["url"] == cfg["services"]["qdrant"]["url"]:
            raise ValueError("Use the dedicated VBS Qdrant endpoint")
        self.text = {
            k: TextStore(
                url=meili["url"], api_key=meili.get("api_key"), index_name=meili["indexes"][k]
            )
            for k in ("metadata", "asr")
        }
        self.vectors = {ds: vbs_vector_probe(cfg, b) for ds, b in BATCHES.items()}

    def counts(self, ds: str, video: str | None = None) -> tuple[int, int]:
        expr = f'batch_id = "{BATCHES[ds]}"'
        if video:
            expr += f' AND video_id = "{video}"'
        return (
            self.text["metadata"].count_documents(expr),
            self.text["asr"].count_documents(expr) if ds == "v3c" else 0,
        )

    def missing_vectors(self, ds: str, expected: dict[str, tuple[int, int]]) -> set[str]:
        """Check physical IDs at restart. Extra points can mask a lost video in totals."""
        store = self.vectors[ds]
        if not expected:
            return set()
        if not store.is_available():
            # An outage proves nothing about lost points. Never requeue finished work for it.
            raise RuntimeError(f"Qdrant for {ds} is unavailable; cannot audit finished videos")
        bid = BATCHES[ds]
        missing: set[str] = set()
        seen: Counter[str] = Counter()
        with closing(_ro(PROJECT_ROOT / self.cfg["data"]["artifact_db"])) as db:
            rows = db.execute(
                """SELECT video_id,source_frame_idx FROM canonical_frames
                WHERE batch_id=? AND index_ready=1""",
                (bid,),
            )
            while block := rows.fetchmany(512):
                owners = {f"{bid}:{v}:{i}": v for v, i in block if v in expected}
                if owners:
                    seen.update(owners.values())
                    missing.update(owners[i] for i in store.missing_points(list(owners)))
        if any(seen[v] != n for v, (n, _) in expected.items()):
            raise RuntimeError(f"{ds} canonical frames changed during recovery")
        return missing

    def totals(self, ds: str, expected: dict, *, final: bool = False) -> tuple:
        store = self.vectors[ds]
        actual = (store.count() if store.is_available() else 0, *self.counts(ds))
        required = (
            sum(n for n, _ in expected.values()),
            len(expected),
            sum(n for _, n in expected.values()),
        )
        # An interrupted batch may have additional points pending verification.
        if any(a < b for a, b in zip(actual, required, strict=True)) or (
            final and actual != required
        ):
            raise RuntimeError(f"{ds} service counts {actual} vs receipts {required}")
        return actual

    def verify(self, ds: str, videos: list[str]) -> dict[str, tuple[int, int]]:
        bid = BATCHES[ds]
        prefix = vector_receipt_prefix(self.cfg["services"]["qdrant"], bid)
        with closing(_ro(PROJECT_ROOT / self.cfg["data"]["catalog_db"])) as db:
            if set(videos) != _completed(db, ds, prefix, videos):
                raise RuntimeError(f"Missing target receipts for {ds} {videos}")
        result = {}
        expected = Counter()
        with closing(_ro(PROJECT_ROOT / self.cfg["data"]["artifact_db"])) as db:
            for v in videos:
                rows = db.execute(
                    """SELECT video_id,source_frame_idx,timestamp_ms FROM canonical_frames
                    WHERE batch_id=? AND video_id=? AND index_ready=1""",
                    (bid, v),
                ).fetchall()
                (cues,) = db.execute(
                    """SELECT count(*) FROM canonical_text_segments
                    WHERE batch_id=? AND video_id=? AND kind='asr' AND index_ready=1""",
                    (bid, v),
                ).fetchone()
                if not rows or self.counts(ds, v) != (1, cues):
                    raise RuntimeError(f"Missing frames or Meili mismatch for {bid}/{v}")
                expected.update(rows)
                result[v] = (len(rows), cues)
        actual = Counter()
        for p in self.vectors[ds].iter_payloads({"video_id": videos}):
            if p["batch_id"] != bid:
                raise RuntimeError("Foreign Qdrant batch")
            actual[(p["video_id"], p["source_frame_idx"], p["timestamp_ms"])] += 1
        if actual != expected:
            raise RuntimeError(f"Qdrant timeline mismatch for {ds} {videos}")
        return result


def _args(root: Path, ds: str, videos: list[str]) -> list[str]:
    argv = ["--dataset", ds, "--data-root", str(root), "--videos", *videos, "--verify-workers", "2"]
    if ds == "v3c":
        argv.extend(["--import-asr", "--asr-scope", "keyframes"])
        parts = {v3c_part_for_video_id(v) for v in videos}
        if len(parts) == 1:
            argv.extend(["--part", parts.pop()])
    return argv


def _check_report(report: dict, n: int) -> None:
    kf = report["keyframes"]
    if kf["failed_count"] or kf["discovered_videos"] != n:
        raise ValueError(f"Failed source validation: {kf['failed_videos'][:2]}")
    if report["dry_run"] and kf["metadata_documents"] != n:
        raise ValueError("Missing metadata")
    if report["dataset"] == "v3c":
        asr = report["asr"]
        if asr["failed_count"] or asr["total_srt_files"] != n:
            raise ValueError(f"Check SRT files: {asr['failed_files'][:2]}")
    if not report["dry_run"] and (report["embeddings"]["failed_videos"] or "qdrant" not in report):
        raise RuntimeError("Incomplete vector import")


def _append(importer: VbsImporter, encoder, audit: Audit, ds: str, ids: list[str]) -> tuple:
    from scripts.build_vbs_graph import build

    argv = _args(importer.data_root, ds, ids)
    report = run_import(
        [
            *argv,
            "--index-meili",
            "--embed",
            "--batch-size",
            "8",
            "--max-batch-size",
            "8",
            "--embed-workers",
            "0",
            "--index-qdrant",
        ],
        importer=importer,
        encoder=encoder,
        config=audit.cfg,
    )
    _check_report(report, len(ids))
    checked = audit.verify(ds, ids)
    graph = build(
        ds,
        importer.data_root,
        ids,
        importer=importer,
        database=PROJECT_ROOT / audit.cfg["data"]["artifact_db"],
        config=audit.cfg,
    )
    if graph["videos"] != len(ids) or graph["frames"] != sum(n for n, _ in checked.values()):
        raise RuntimeError("Graph coverage mismatch")
    return checked, graph


def _stats(done: dict) -> dict:
    return {
        ds: dict(
            videos=len(rows),
            target=TARGETS[ds],
            frames=sum(n for n, _ in rows.values()),
            cues=sum(n for _, n in rows.values()),
        )
        for ds, rows in done.items()
    }


def _encoder(cfg: dict):
    from src.embedding.siglip_encoder import SigLIP2Encoder

    visual = cfg["models"]["visual"]
    return SigLIP2Encoder(
        visual["model_name"],
        revision=visual.get("revision"),
        device=visual["device"],
        batch_size=8,
        max_batch_size=8,
        cache_dir=PROJECT_ROOT / visual["cache_dir"],
        local_files_only=True,
    )


def _startup_status() -> dict:
    """Only the lock owner may replace the previous worker's status."""
    try:
        previous = json.loads((STATE / "status.json").read_bytes())
    except (FileNotFoundError, ValueError):
        previous = {}
    verified = previous.get("verified") if isinstance(previous, dict) else None
    if not isinstance(verified, dict):
        verified = {}
    # Legacy statuses have only "updated". Do not refresh the age of carried
    # counts when several consecutive launches fail before validating them.
    verified_at = previous.get("verified_at", previous.get("updated")) if verified else None
    return dict(
        state="starting",
        start=time.time(),
        pid=os.getpid(),
        batches=0,
        current={},
        errors={},
        verified=verified,
        verified_at=verified_at,
        verified_source="previous_run" if verified else "none",
    )


def _stage(status: dict | None, phase: str, **details) -> None:
    if status is not None:
        status.update(phase=phase, updated=time.time(), **details)
        _atomic(STATE / "status.json", status)


def _work(
    cfg: dict,
    root: Path,
    size: int,
    limit: int | None,
    write: bool,
    *,
    precompute_hsv: bool = False,
    status: dict | None = None,
    accept_vector_rebuild: bool = False,
) -> int:
    data = cfg.get("data", {})
    databases = {
        key: str(data[key]) if data.get(key) else None for key in ("catalog_db", "artifact_db")
    }
    _stage(status, "inventory", databases=databases)
    ids = inventory(root)
    _stage(status, "checkpoint")
    done = {ds: checkpoint(cfg, ds) for ds in ids}
    for ds in ids:
        if not done[ds].keys() <= ids[ds]:
            raise RuntimeError(f"Unexpected {ds} receipts outside inventory")
    todo = {ds: ids[ds] - done[ds].keys() for ds in ids}
    print(json.dumps(_stats(done)), flush=True)
    _stage(status, "importer")
    importer = VbsImporter(data_root=root, verify_workers=2)
    if not write:
        for i, (ds, videos) in enumerate(schedule(todo, size)):
            if i >= (limit or 3):
                break
            report = run_import([*_args(root, ds, videos), "--dry-run"], importer=importer)
            _check_report(report, len(videos))
            print(json.dumps(report), flush=True)
        return 0

    _stage(status, "services")
    _ensure_loopback_no_proxy()
    audit = Audit(cfg)
    for ds in ids:
        lost = audit.missing_vectors(ds, done[ds])
        # A small loss is repaired in place. A large one usually means Qdrant points at an
        # empty or replaced disk: stop instead of re-embedding days of finished videos.
        if len(lost) > max(MAX_SILENT_REQUEUE, 0.05 * len(done[ds])) and not accept_vector_rebuild:
            raise RuntimeError(
                f"{ds}: {len(lost)} of {len(done[ds])} finished videos lack Qdrant points. "
                "Check that Qdrant uses the existing storage, or rerun with "
                "--accept-vector-rebuild to requeue them."
            )
        if lost:
            print(ds, "requeue videos missing Qdrant points", len(lost), flush=True)
            JobLedger(PROJECT_ROOT / cfg["data"]["catalog_db"]).suspend_missing_vectors(
                BATCHES[ds], lost
            )
            for video in lost:
                del done[ds][video]
            todo[ds].update(lost)
        print(ds, "services", audit.totals(ds, done[ds], final=not todo[ds]), flush=True)
    # Only a completed service audit qualifies as fresh progress.
    verified_at = time.time()
    _stage(
        status,
        "encoder",
        verified=_stats(done),
        verified_at=verified_at,
        verified_source="current_run",
    )
    encoder = _encoder(cfg)
    start = status["start"] if status is not None else time.time()
    phase = "processing"
    errors = {}
    batches = 0
    current = {}

    def mark(state: str, **details) -> None:
        now = time.time()
        record = dict(
            state=state,
            pid=os.getpid(),
            start=start,
            updated=now,
            batches=batches,
            phase=phase,
            databases=databases,
            verified=_stats(done),
            verified_at=verified_at,
            verified_source="current_run",
            current=current,
            errors=errors,
            **details,
        )
        _atomic(STATE / "status.json", record)
        if status is not None:
            status.clear()
            status.update(record)

    try:
        queue = list(reversed(list(schedule(todo, size))))
        consecutive = 0
        while queue:
            if (STATE / "pause").exists() or (limit and batches >= limit):
                mark("paused")
                return 0
            free = _space(root)
            available = _commit_available()
            if available is not None and available < 1.5:
                mark("waiting_memory", available_commit_gib=round(available, 2))
                time.sleep(60)
                continue
            ds, videos = queue.pop()
            current = dict(dataset=ds, videos=videos)
            mark("running", free_gib=free, available_commit_gib=available)
            t0 = time.monotonic()
            print(time.strftime("%Y-%m-%d %H:%M:%S"), ds, videos, flush=True)
            for attempt in range(3):
                try:
                    checked, graph = _append(importer, encoder, audit, ds, videos)
                    break
                except ValueError as exc:
                    # Narrow a bad source to one ID. Never overwrite or discard its files.
                    _space(root)
                    if len(videos) > 1:
                        mid = len(videos) // 2
                        queue.extend([(ds, videos[mid:]), (ds, videos[:mid])])
                    else:
                        errors[ds + "/" + videos[0]] = str(exc)[:400]
                        consecutive += 1
                        if consecutive >= 3:
                            raise
                    print(
                        "source check", ds, videos, type(exc).__name__, str(exc)[:400], flush=True
                    )
                    checked = None
                    break
                except Exception as exc:
                    if attempt == 2:
                        raise
                    mark("retry", reason=type(exc).__name__)
                    time.sleep(30 * (attempt + 1))
                    _space(root)
            if checked is None:
                continue
            optional = {}
            if precompute_hsv:
                from scripts.build_vbs_hsv import build as build_hsv

                # A failed optional descriptor must not invalidate a verified search index.
                try:
                    media = {**cfg.get("data", {}), "vbs_data_root": str(root)}
                    optional["hsv"] = build_hsv({**cfg, "data": media}, ds, videos, write=True)
                except (OSError, ValueError, RuntimeError, sqlite3.Error) as exc:
                    optional["hsv"] = {"error": type(exc).__name__, "detail": str(exc)[:200]}
                    print("HSV incomplete", ds, videos, optional["hsv"], flush=True)
            consecutive = 0
            done[ds].update(checked)
            verified_at = time.time()
            batches += 1
            record = dict(
                time=time.time(),
                dataset=ds,
                verified=checked,
                graph=graph,
                elapsed=round(time.monotonic() - t0, 2),
                **optional,
            )
            with (STATE / "receipts.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(record) + "\n")
            print("verified", json.dumps(record), flush=True)
            current = {}
            mark("running", free_gib=free)
        if errors or any(done[ds].keys() != ids[ds] for ds in ids):
            mark("incomplete")
            return 1
        phase = "final_audit"
        for ds in ids:
            if checkpoint(cfg, ds) != done[ds]:
                raise RuntimeError(f"Final ledger mismatch for {ds}")
            audit.totals(ds, done[ds], final=True)
        verified_at = time.time()
        mark("complete")
        return 0
    except BaseException as exc:
        mark("stopped", reason=type(exc).__name__)
        raise
    finally:
        encoder.unload()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--videos-per-batch", type=int, default=8)
    parser.add_argument("--limit-batches", type=int)
    parser.add_argument(
        "--precompute-hsv",
        action="store_true",
        help="Also build optional HSV descriptors for each newly verified batch with --full.",
    )
    parser.add_argument(
        "--accept-vector-rebuild",
        action="store_true",
        help="Requeue every finished video that lacks Qdrant points, however many.",
    )
    parser.add_argument(
        "--full",
        action="store_true",
        help="Append and verify the full corpus. Default validates three batches only.",
    )
    args = parser.parse_args(argv)
    if args.precompute_hsv and not args.full:
        parser.error("--precompute-hsv requires --full")
    if not 1 <= args.videos_per_batch <= 32 or (
        args.limit_batches is not None and args.limit_batches < 1
    ):
        parser.error("Use 1..32 videos per batch and a positive limit")
    if not args.full:
        cfg = vbs_state_config(load_config(), BATCHES["v3c"], root=args.data_root)
        root = resolve_vbs_data_root(cfg, args.data_root)
        return _work(cfg, root, args.videos_per_batch, args.limit_batches, False)
    STATE.mkdir(parents=True, exist_ok=True)
    with _lock(STATE / "worker.lock"):
        status = _startup_status()
        _stage(status, "configuration")
        try:
            cfg = vbs_state_config(load_config(), BATCHES["v3c"], root=args.data_root)
            root = resolve_vbs_data_root(cfg, args.data_root)
            return _work(
                cfg,
                root,
                args.videos_per_batch,
                args.limit_batches,
                True,
                precompute_hsv=args.precompute_hsv,
                status=status,
                accept_vector_rebuild=args.accept_vector_rebuild,
            )
        except BaseException as exc:
            # The queue reports active IDs, failed sources and current counts
            # itself. Never replace that richer report with a startup failure.
            if status["state"] != "stopped":
                _stage(status, status["phase"], state="stopped", reason=type(exc).__name__)
            raise


if __name__ == "__main__":
    raise SystemExit(main())
