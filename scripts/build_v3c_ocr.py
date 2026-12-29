"""Build an optional local keyword sidecar for explicit, fully indexed V3C videos."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sqlite3
import sys
import time
from collections.abc import Callable
from contextlib import closing
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, NamedTuple

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import PROJECT_ROOT
from src.ingest.vbs_state import vbs_state_config
from src.retrieval.v3c_ocr import DEFAULT_INDEX, INDEX_VERSION, check_index, coverage, keywords

BATCH = "vbs-v3c"
GRAPH = PROJECT_ROOT / "data/graphs" / BATCH / "timeline.sqlite3"
CONFIDENCE = 0.60
SIDE = 384

_SCHEMA = """
CREATE TABLE ocr_meta(version TEXT NOT NULL, engine TEXT NOT NULL);
CREATE TABLE videos(video_id TEXT PRIMARY KEY, digest TEXT NOT NULL,
                    frames INTEGER NOT NULL, frames_with_text INTEGER NOT NULL);
CREATE TABLE frames(id INTEGER PRIMARY KEY,video_id TEXT NOT NULL,source_frame_idx INTEGER NOT NULL,
                    keyframe_ordinal INTEGER NOT NULL,timestamp_ms INTEGER NOT NULL,
                    text TEXT NOT NULL,confidence REAL NOT NULL,
                    UNIQUE(video_id,source_frame_idx), UNIQUE(video_id,keyframe_ordinal));
CREATE VIRTUAL TABLE terms USING fts5(words, content='');
"""


class Frame(NamedTuple):
    video: str
    source: int
    ordinal: int
    ms: int
    image: str
    fingerprint: str


def _memory_guard() -> None:
    from scripts.index_vbs_corpus import _commit_available

    remaining = _commit_available()
    if remaining is not None and remaining < 2.3:
        raise RuntimeError("Less than 2.3 GiB of free commit. Retry this batch later.")


def _read(path: Path) -> sqlite3.Connection:
    return sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=3)


def select_frames(cfg: dict, videos: list[str], cap: int) -> dict[str, list[Frame]]:
    """Check active T32 completion receipts, canonical records and timeline counts."""
    from scripts.index_vbs_corpus import _completed
    from scripts.index_vectors import vector_receipt_prefix

    if (
        not 1 <= len(videos) <= 16
        or len(set(videos)) != len(videos)
        or any(not re.fullmatch("[0-9]{5}", v) for v in videos)
    ):
        raise ValueError("Choose 1–16 distinct five-digit V3C video IDs")
    if not 1 <= cap <= 4096:
        raise ValueError("--max-frames must be between 1 and 4096")
    data = cfg["data"]
    prefix = vector_receipt_prefix(cfg["services"]["qdrant"], BATCH)
    selected = {}
    with (
        closing(_read(Path(data["catalog_db"]))) as jobs,
        closing(_read(Path(data["artifact_db"]))) as db,
        closing(_read(GRAPH)) as graph,
    ):
        missing = set(videos) - _completed(jobs, "v3c", prefix, videos)
        if missing:
            raise ValueError(f"Incomplete V3C receipts for {sorted(missing)}")
        if graph.execute("SELECT batch_id FROM header").fetchall() != [(BATCH,)]:
            raise ValueError("Unexpected V3C Graph timeline")
        for v in videos:
            rows = db.execute(
                """SELECT video_id,source_frame_idx,keyframe_ordinal,timestamp_ms,
                          image_uri,record_fingerprint,index_ready FROM canonical_frames
                   WHERE batch_id=? AND video_id=? ORDER BY keyframe_ordinal LIMIT ?""",
                (BATCH, v, cap + 1),
            ).fetchall()
            if len(rows) > cap:
                raise ValueError("Selected videos exceed --max-frames. Request a smaller batch.")
            count = graph.execute(
                "SELECT frames FROM videos WHERE video_id=? AND topics>0", (v,)
            ).fetchone()
            if not rows or count != (len(rows),) or any(r[-1] != 1 or not r[-2] for r in rows):
                raise ValueError(f"Incomplete canonical frames or Graph for {v}")
            selected[v] = [Frame(*r[:-1]) for r in rows]
            cap -= len(rows)
    return selected


def _ocr(options: dict, *, threads: int = 1) -> tuple[str, Callable]:
    """Keep all three ONNX sessions on CPU. Even the disabled classifier needs a local file."""
    from src.extraction.rapid_ocr_engine import RapidOCREngine

    class ScreenOCR(RapidOCREngine):
        def _load_model(self) -> None:
            if self._model is not None:
                return
            import cv2
            from rapidocr import EngineType, RapidOCR

            cv2.setNumThreads(1)
            cv2.ocl.setUseOpenCL(False)
            params = {
                "Global.log_level": "error",
                "Global.use_cls": False,
                "Det.limit_side_len": SIDE,
                "Det.limit_type": "min",
                "Rec.rec_keys_path": str(paths["dict"]),
                "EngineConfig.onnxruntime.intra_op_num_threads": threads,
                "EngineConfig.onnxruntime.inter_op_num_threads": 1,
                "EngineConfig.onnxruntime.use_cuda": False,
            }
            for stage in ("Det", "Cls", "Rec"):
                params[stage + ".model_path"] = str(paths[stage.lower()])
                params[stage + ".engine_type"] = EngineType.ONNXRUNTIME
            self._model = RapidOCR(params=params)

    if threads not in (1, 2):
        raise ValueError("OCR needs one or two CPU threads")
    if not options["local_files_only"] or version("rapidocr") != options["package_version"]:
        raise ValueError("Use the pinned offline RapidOCR runtime")
    engine = ScreenOCR(
        model_dir=PROJECT_ROOT / options["model_dir"], confidence_threshold=CONFIDENCE
    )
    paths = engine._model_paths()
    checksums = (PROJECT_ROOT / options["asset_manifest"]).read_text(encoding="utf-8")
    expected = {
        PROJECT_ROOT / file: sha
        for sha, file in (line.split(maxsplit=1) for line in checksums.splitlines() if line.strip())
    }
    for path in paths.values():
        if (
            path.resolve(strict=True) != path
            or expected.get(path) != hashlib.sha256(path.read_bytes()).hexdigest()
        ):
            raise ValueError("Unverified RapidOCR model asset")
    fingerprint = (
        f"{INDEX_VERSION}:{version('rapidocr')}:{version('onnxruntime')}:"
        f"{SIDE}:{CONFIDENCE}:{hashlib.sha256(checksums.encode()).hexdigest()}"
    )
    return fingerprint, engine.extract_text


def _index(path: Path, fingerprint: str) -> sqlite3.Connection:
    if path.resolve() != path or path.is_symlink():
        raise ValueError("OCR index must use a direct local path")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        # Publish a complete, empty database only if the destination is still absent.
        with TemporaryDirectory(dir=path.parent) as folder:
            tmp = Path(folder) / "new.sqlite3"
            with closing(sqlite3.connect(tmp)) as db, db:
                db.executescript(_SCHEMA)
                db.execute("INSERT INTO ocr_meta VALUES (?,?)", (INDEX_VERSION, fingerprint))
            if os.name == "nt":
                tmp.rename(path)  # Windows rename refuses existing destinations.
            else:
                os.link(tmp, path)
    db = sqlite3.connect(path.as_uri() + "?mode=rw", uri=True, timeout=3)
    try:
        if check_index(db) != fingerprint:
            raise ValueError("Refusing to mix OCR engines")
    except (ValueError, sqlite3.Error):
        db.close()
        raise
    return db


def _read_frame(frame: Frame, root: Path) -> bytes:
    image = Path(frame.image)
    if (
        image.parent != root / frame.video
        or image.suffix.lower() != ".webp"
        or image.resolve(strict=True) != image
        or not image.is_file()
        or image.stat().st_size > 8_388_608
    ):
        raise ValueError("Invalid V3C keyframe path or size")
    return image.read_bytes()


def append_video(
    db: sqlite3.Connection,
    frames: list[Frame],
    root: Path,
    recognize: Callable[[bytes], list[dict[str, Any]]],
) -> bool:
    """Commit one complete video. On interruption, retry only the unfinished videos."""
    video = frames[0].video
    previous = db.execute(
        "SELECT digest,frames,frames_with_text FROM videos WHERE video_id=?", (video,)
    ).fetchone()
    digest = hashlib.sha256(json.dumps(frames).encode())
    rows = []
    for frame in frames:
        _memory_guard()
        if frame.video != video:
            raise ValueError("Mixed V3C video batch")
        data = _read_frame(frame, root)
        digest.update(hashlib.sha256(data).digest())
        if previous:
            continue
        detections = recognize(data)
        lines = [
            (d["text_nfc"], d["confidence"])
            for d in detections
            if CONFIDENCE <= d["confidence"] <= 1 and keywords(d["text_nfc"])
        ]
        text = " ".join(t for t, _ in lines)
        confidence = sum(c for _, c in lines) / max(1, len(lines))
        rows.append((*frame[:4], text, confidence))
    if previous:
        # A source digest alone cannot detect damage to timestamps or ordinals
        # inside the sidecar. Verify the selected video only before skipping it.
        actual = db.execute(
            """SELECT source_frame_idx,keyframe_ordinal,timestamp_ms,text!=''
               FROM frames WHERE video_id=? ORDER BY keyframe_ordinal""",
            (video,),
        ).fetchall()
        counts = (digest.hexdigest(), len(frames), sum(row[3] for row in actual))
        if previous != counts or [row[:3] for row in actual] != [f[1:4] for f in frames]:
            raise ValueError(f"Refusing to overwrite changed V3C input for {video}")
        return False
    with db:
        db.execute(
            "INSERT INTO videos VALUES (?,?,?,?)",
            (video, digest.hexdigest(), len(rows), sum(bool(row[4]) for row in rows)),
        )
        for row in rows:
            cursor = db.execute(
                """INSERT INTO frames(video_id,source_frame_idx,keyframe_ordinal,
                                      timestamp_ms,text,confidence) VALUES (?,?,?,?,?,?)""",
                row,
            )
            if row[4]:
                db.execute(
                    "INSERT INTO terms(rowid,words) VALUES (?,?)",
                    (cursor.lastrowid, " ".join(keywords(row[4]))),
                )
    return True


def main(argv: list[str] | None = None) -> int:
    """Validate first. Without --write no OCR, model load or index creation takes place."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--videos", required=True, nargs="+", help="1–16 five-digit V3C IDs")
    parser.add_argument(
        "--max-frames", type=int, default=512, help="Total cap including skipped videos (1–4096)"
    )
    parser.add_argument(
        "--write", action="store_true", help="Append new videos to the local OCR sidecar"
    )
    args = parser.parse_args(argv)
    from src.utils.io_helpers import load_config

    start = time.perf_counter()
    cfg = load_config()
    active = vbs_state_config(cfg, BATCH)
    if active is cfg:
        raise ValueError("An active VBS database pair is required")
    selected = select_frames(active, args.videos, args.max_frames)
    print(
        json.dumps(
            {"write": args.write, "frames": {v: len(frames) for v, frames in selected.items()}}
        ),
        flush=True,
    )
    if args.write:
        _memory_guard()
        fingerprint, recognize = _ocr(cfg["models"]["reference_provisioning"]["rapidocr"])
        root = Path(active["data"]["vbs_data_root"]) / "v3c" / "keyframes"
        with closing(_index(DEFAULT_INDEX, fingerprint)) as db:
            for video, frames in selected.items():
                then = time.perf_counter()
                added = append_video(db, frames, root, recognize)
                print(
                    json.dumps(
                        {
                            "video": video,
                            "added": added,
                            "seconds": round(time.perf_counter() - then, 3),
                        }
                    ),
                    flush=True,
                )
        print(
            json.dumps(
                {
                    "coverage": coverage(DEFAULT_INDEX),
                    "seconds": round(time.perf_counter() - start, 3),
                }
            )
        )
    return 0


if __name__ == "__main__":
    for key in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[key] = "1"
    raise SystemExit(main())
