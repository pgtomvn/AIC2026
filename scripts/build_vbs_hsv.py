"""Precompute full-frame and centre HSV for a bounded set of indexed VBS videos."""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sqlite3
import sys
from collections.abc import Sequence
from contextlib import closing
from pathlib import Path
from typing import Any

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import PROJECT_ROOT
from src.ingest.artifacts import ArtifactRepository
from src.ingest.vbs_importer import DEFAULT_BATCH_BY_DATASET as BATCHES
from src.ingest.vbs_state import vbs_state_config
from src.retrieval.hsv_config import color_resolver, configured_hsv_index
from src.utils.io_helpers import load_config

_CHUNK = 32


def _disk_guard(path: Path) -> None:
    location = path.parent
    while not location.exists() and location.parent != location:
        location = location.parent
    if shutil.disk_usage(location).free < 11.25 * 2**30 + 8 * 2**20:
        raise OSError("Insufficient free space for optional HSV descriptors")


def build(
    config: dict[str, Any], dataset: str, videos: Sequence[str], *, write: bool = False
) -> dict[str, Any]:
    """Use only committed frames. Never hold a reader open while decoding images."""
    if (
        dataset not in BATCHES
        or isinstance(videos, (str, bytes))
        or not 1 <= len(videos) <= 32
        or any(not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", v) for v in videos)
        or len(set(videos)) != len(videos)
    ):
        raise ValueError("Expected 1–32 different VBS video IDs from one dataset")
    batch = BATCHES[dataset]
    settings = vbs_state_config(config, batch)
    source = PROJECT_ROOT / settings["data"]["artifact_db"]
    index = configured_hsv_index(settings, for_write=True)
    if index is None or index.path.resolve() == source.resolve():
        raise ValueError("Expected a dedicated HSV database")
    resolver = color_resolver(settings)
    total = written = 0
    with closing(resolver):
        for video in videos:
            with closing(sqlite3.connect(source.as_uri() + "?mode=ro", uri=True)) as db:
                db.row_factory = sqlite3.Row
                rows = db.execute(
                    "SELECT * FROM canonical_frames WHERE batch_id=? AND video_id=? "
                    "ORDER BY timestamp_ms, source_frame_idx", (batch, video),
                ).fetchall()
            if not rows or not all(row["index_ready"] == 1 for row in rows):
                raise ValueError(f"Missing or incomplete indexed frames for {batch}/{video}")
            if write and not total:
                _disk_guard(index.path)
                index.initialize()
            for offset in range(0, len(rows), _CHUNK):
                frames = [
                    ArtifactRepository._frame_from_row(row) for row in rows[offset:offset + _CHUNK]
                ]
                if write:
                    _disk_guard(index.path)
                    written += index.write(frames, resolver)
                else:
                    for frame in frames:
                        index.revision(frame, resolver)
                total += len(frames)
    return {
        "batch_id": batch, "videos": len(videos), "frames": total, "written": written,
        "reused": total - written if write else 0, "dry_run": not write,
        "fingerprint": index.fingerprint, "bytes": index.path.stat().st_size if write else None,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=tuple(BATCHES))
    parser.add_argument("--videos", nargs="+", required=True)
    parser.add_argument("--write", action="store_true", help="Write descriptors after validation")
    args = parser.parse_args(argv)
    report = build(load_config(), args.dataset, args.videos, write=args.write)
    print(json.dumps(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
