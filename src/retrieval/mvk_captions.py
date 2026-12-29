"""Read a published MVK1 ClipCap index. This channel has no service dependencies."""

from __future__ import annotations

import re
import sqlite3
from contextlib import closing
from pathlib import Path

from src import PROJECT_ROOT
from src.retrieval.spoken_phrase import phrase_matcher

BATCH = "vbs-mvk1"
VERSION = 1
DEFAULT_PATH = PROJECT_ROOT / "data/state/frame-text/mvk1.sqlite3"
MAX_BYTES = 300 << 20
_MAX_TERMS = 12
_STOP = frozenset(
    "a an the of to for in on with and or is are this that there at by from as it "
    "find show me picture photo image video frame scene".split()
)
_WORD = re.compile(r"[a-z0-9]+")


def words(text: str) -> list[str]:
    """Keep English content words. Never pass user operators to MATCH."""
    return [t for t in _WORD.findall(text.lower()) if t not in _STOP and len(t) <= 64]


def _open(path: Path) -> sqlite3.Connection:
    path = path.absolute()
    if (
        path.as_posix().startswith("//")
        or path.resolve(strict=True) != path
        or not path.is_file()
        or not 0 < path.stat().st_size < MAX_BYTES
    ):
        raise ValueError("Invalid MVK1 caption index path or size")
    # Writers publish complete, closed, immutable files without a WAL.
    return sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True, timeout=0.5)


def _header(db: sqlite3.Connection) -> dict:
    db.execute("PRAGMA query_only=ON")
    db.execute("PRAGMA trusted_schema=OFF")
    db.execute("PRAGMA temp_store=MEMORY")
    rows = db.execute("SELECT version,batch_id,videos,frames FROM header LIMIT 2").fetchall()
    if len(rows) != 1 or rows[0][:2] != (VERSION, BATCH):
        raise ValueError("Incomplete or incompatible MVK1 caption index")
    _, _, videos, frames = rows[0]
    if (
        type(videos) is not int
        or type(frames) is not int
        or not 0 < videos <= 1372
        or not videos <= frames <= 43797
    ):
        raise ValueError("Invalid MVK1 caption coverage")
    return {"videos": videos, "frames": frames}


def coverage(path: Path) -> dict:
    """Count videos having a caption, excluding sources without selected frames."""
    with closing(_open(path)) as db:
        header = _header(db)
        counts = db.execute(
            "SELECT (SELECT count(*) FROM videos),(SELECT count(*) FROM frames)"
        ).fetchone()
        if counts != (header["videos"], header["frames"]):
            raise ValueError("Inconsistent MVK1 caption coverage")
        return header


def search_phrases(path: Path, phrases: tuple[str, ...], *, limit: int = 100) -> list[dict]:
    """Match the original distinct ClipCap strings, including repeated and common words."""
    if type(limit) is not int or not 1 <= limit <= 200:
        raise ValueError("Expected 1 to 200 caption hits")
    with closing(_open(path)) as db:
        _header(db)
        db.row_factory = sqlite3.Row
        db.create_function("matches", 1, phrase_matcher(phrases))
        # Terms in the old keyword index have lost their stop words. Evaluate
        # once per distinct sentence, before expanding to frames and limiting.
        rows = db.execute(
            """WITH matched AS MATERIALIZED (
                  SELECT id FROM captions WHERE matches(text)
               ), ranked AS (
                  SELECT f.*,row_number() OVER (
                      PARTITION BY f.video_id ORDER BY f.keyframe_ordinal
                  ) AS position
                  FROM frames f JOIN matched m ON m.id=f.caption_id
                  ORDER BY position,f.video_id LIMIT ?
               )
               SELECT r.video_id,r.source_frame_idx,r.keyframe_ordinal,r.timestamp_ms,
                      c.text,1.0 AS score,v.source_sha256
               FROM ranked r JOIN captions c ON c.id=r.caption_id JOIN videos v USING(video_id)
               ORDER BY r.position,r.video_id""",
            (limit,),
        )
        return _hits(rows)


def search(path: Path, query: str, *, limit: int = 50) -> list[dict]:
    """Rank by distinct word coverage, breaking ties by ordered adjacent pairs."""
    if type(limit) is not int or not 1 <= limit <= 200:
        raise ValueError("Expected 1 to 200 caption hits")
    if not isinstance(query, str) or len(query) > 4096:
        raise ValueError("Expected a caption query of at most 4096 characters")
    tokens = words(query)
    terms = list(dict.fromkeys(tokens))
    if not terms:
        return []
    if len(terms) > _MAX_TERMS:
        raise ValueError(f"Use at most {_MAX_TERMS} distinct caption words")
    pairs = list(dict.fromkeys(f"{a} {b}" for a, b in zip(tokens, tokens[1:]) if a != b))
    pairs = pairs[: _MAX_TERMS - 1]
    required = 1 if len(terms) == 1 else max(2, (len(terms) + 1) // 2)
    # One document per distinct caption, so ten identical sentences in a video
    # cannot make that sentence more relevant. Expand to real frames only at the end.
    clauses = ["SELECT rowid AS id,1 AS term FROM terms(?)"] * len(terms)
    clauses += ["SELECT rowid AS id,0 AS term FROM terms(?)"] * len(pairs)
    params = [f'"{token}"' for token in (*terms, *pairs)]
    with closing(_open(path)) as db:
        _header(db)
        db.row_factory = sqlite3.Row
        rows = db.execute(
            f"""WITH matches AS ({" UNION ALL ".join(clauses)}),
            scored AS (
                SELECT id, (sum(term) + (count(*) - sum(term)) * ?)/? AS score
                FROM matches GROUP BY id HAVING sum(term)>=?
            ), ranked AS (
                SELECT f.video_id,f.source_frame_idx,f.keyframe_ordinal,f.timestamp_ms,
                       s.id,s.score,
                       row_number() OVER (PARTITION BY f.video_id
                           ORDER BY s.score DESC,f.keyframe_ordinal) AS position
                FROM scored s JOIN frames f ON f.caption_id=s.id
                ORDER BY s.score DESC, position, f.video_id LIMIT ?
            )
            SELECT r.video_id,r.source_frame_idx,r.keyframe_ordinal,r.timestamp_ms,
                   c.text,r.score,v.source_sha256
            FROM ranked r JOIN captions c ON c.id=r.id JOIN videos v USING(video_id)
            ORDER BY r.score DESC,r.position,r.video_id""",
            (
                *params,
                0.5 / max(1, len(pairs)),
                len(terms) + (0.5 if pairs else 0),
                required,
                limit,
            ),
        )
        return _hits(rows)


def _hits(rows: sqlite3.Cursor) -> list[dict]:
    result = []
    for row in rows:
        hit = dict(row)
        if (
            not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_]{0,90}_[0-9]{4}", str(hit["video_id"]))
            or not re.fullmatch(r"[0-9a-f]{64}", str(hit["source_sha256"]))
            or not isinstance(hit["text"], str)
            or not 0 < len(hit["text"]) <= 1024
            or any(
                type(hit[k]) is not int or hit[k] < 0
                for k in ("source_frame_idx", "keyframe_ordinal", "timestamp_ms")
            )
            or not hit["keyframe_ordinal"]
        ):
            raise ValueError("Invalid MVK1 caption hit")
        result.append({"batch_id": BATCH, **hit})
    return result
