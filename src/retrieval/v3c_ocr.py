"""Read-only keyword search over the optional V3C frame OCR sidecar."""

from __future__ import annotations

import re
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any

from src import PROJECT_ROOT
from src.retrieval.spoken_phrase import phrase_matcher

DEFAULT_INDEX = PROJECT_ROOT / "data/state/frame-text/v3c.sqlite3"
INDEX_VERSION = "v3c-ocr-1"


def extra_index(path: Path) -> Path:
    """Results for frames chosen by the text filter. Other frames there were not read."""
    return path.with_name(path.stem + "-filtered.sqlite3")


def keywords(text: str) -> list[str]:
    """Use literal ASCII words and numbers. No stemming, operators or translation."""
    return list(dict.fromkeys(word.lower() for word in re.findall("[A-Za-z0-9]+", text)))


def check_index(db: sqlite3.Connection) -> str:
    """Reject foreign schemas and return the engine fingerprint."""
    meta = db.execute("SELECT version, engine FROM ocr_meta LIMIT 2").fetchall()
    if len(meta) != 1 or meta[0][0] != INDEX_VERSION or not meta[0][1]:
        raise ValueError("Invalid V3C OCR index version")
    db.execute(
        "SELECT id,video_id,source_frame_idx,keyframe_ordinal,timestamp_ms,text,confidence FROM frames LIMIT 0"
    )
    db.execute("SELECT video_id,digest,frames,frames_with_text FROM videos LIMIT 0")
    db.execute("SELECT words FROM terms LIMIT 0")
    return meta[0][1]


def _read(path: Path) -> sqlite3.Connection:
    return sqlite3.connect(path.resolve(strict=True).as_uri() + "?mode=ro", uri=True, timeout=2)


def coverage(path: Path) -> dict[str, int]:
    """Count all processed images and the subset with recognized words."""
    totals = _coverage(path)
    extra = extra_index(path)
    if extra.is_file():
        added = _coverage(extra, beside=path)
        totals = {name: value + added[name] for name, value in totals.items()}
    return totals


def _coverage(path: Path, *, beside: Path | None = None) -> dict[str, int]:
    """Leave out videos that the main index has already read in full."""
    with closing(_read(path)) as db:
        check_index(db)
        other = ""
        if beside:
            db.execute("ATTACH ? AS main_index", (beside.resolve(strict=True).as_uri() + "?mode=ro",))
            other = "WHERE video_id NOT IN (SELECT video_id FROM main_index.videos)"
        videos, frames, detected, invalid = db.execute(
            f"""SELECT count(*),coalesce(sum(frames),0),coalesce(sum(frames_with_text),0),
                      max(typeof(frames)!='integer' OR frames < 1
                          OR typeof(frames_with_text)!='integer'
                          OR frames_with_text NOT BETWEEN 0 AND frames)
               FROM videos {other}"""
        ).fetchone()
        if invalid:
            raise ValueError("Invalid per-video OCR coverage")
        return {"videos": videos, "frames": frames, "frames_with_text": detected}


def search(
    path: Path, query: str, *, limit: int = 50, phrases: tuple[str, ...] = ()
) -> list[dict[str, Any]]:
    """Find frames containing every keyword. Never pass raw input to MATCH."""
    if type(limit) is not int or not 1 <= limit <= 1000:
        raise ValueError("OCR limit must be between 1 and 1000")
    if len(query) > 2048:
        raise ValueError("OCR query is too long")
    if any(not ch.isascii() and ch.isalnum() for ch in query):
        return []
    words = keywords(query)
    if not words:
        return []
    if len(words) > 64:
        raise ValueError("Too many OCR terms")
    expression = " AND ".join(f'"{word}"' for word in words)
    hits = _matches(path, expression, limit, phrases)
    extra = extra_index(path)
    if extra.is_file():
        seen = {(hit["video_id"], hit["source_frame_idx"]) for hit in hits}
        hits += [hit for hit in _matches(extra, expression, limit, phrases)
                 if (hit["video_id"], hit["source_frame_idx"]) not in seen]
        hits.sort(key=lambda hit: (-hit["score"], hit["video_id"], hit["source_frame_idx"]))
    return hits[:limit]


def _matches(path: Path, expression: str, limit: int, phrases: tuple[str, ...]) -> list[dict[str, Any]]:
    with closing(_read(path)) as db:
        db.row_factory = sqlite3.Row
        check_index(db)
        # The FTS column deduplicates words. Verify order in the original OCR.
        db.create_function("matches", 1, phrase_matcher(phrases) if phrases else lambda _: True)
        hits = db.execute(
            """SELECT f.video_id,f.source_frame_idx,f.keyframe_ordinal,f.timestamp_ms,
                      f.text, -bm25(terms) * f.confidence AS score
               FROM terms JOIN frames AS f ON f.id=terms.rowid
               WHERE terms MATCH ? AND matches(f.text)
               ORDER BY score DESC, f.video_id, f.source_frame_idx LIMIT ?""",
            (expression, limit),
        )
        return [dict(row) for row in hits]
