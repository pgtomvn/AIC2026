"""Incremental, per-collection frame captions. Existing ClipCap files use a separate schema."""

from __future__ import annotations

import re
import sqlite3
import unicodedata
from collections import Counter
from contextlib import closing
from functools import lru_cache
from pathlib import Path

from src.embedding import domain_captions
from src.retrieval.batch_scope import VBS_LHE, VBS_MVK1, VBS_MVK2, VBS_V3C
from src.retrieval.spoken_phrase import phrase_matcher

_VERSION = "frame-captions-v1"
V3C_V2_ENGINE = "siglip2-template-v2:" + domain_captions.V3C_V2_FINGERPRINT
_MVK = r"[A-Za-z0-9][A-Za-z0-9_]{0,90}_[0-9]{4}"
_IDS = {VBS_MVK1: _MVK, VBS_MVK2: _MVK, VBS_V3C: r"[0-9]{5}", VBS_LHE: r"LHE[0-9]{2}"}
_SCHEMA = (
    """CREATE TABLE header(version TEXT, batch TEXT, engine TEXT,
                           videos INTEGER, frames INTEGER, sentences INTEGER)""",
    """CREATE TABLE videos(video_id TEXT PRIMARY KEY, source_sha256 TEXT NOT NULL,
                           digest TEXT NOT NULL, frames INTEGER NOT NULL) WITHOUT ROWID""",
    "CREATE TABLE captions(id INTEGER PRIMARY KEY, text TEXT NOT NULL UNIQUE)",
    """CREATE VIRTUAL TABLE terms USING fts5(
        words, content='', columnsize=0, tokenize='ascii')""",
    """CREATE TABLE frames(video_id TEXT, keyframe_ordinal INTEGER,
        source_frame_idx INTEGER NOT NULL, timestamp_ms INTEGER NOT NULL,
        caption_id INTEGER NOT NULL, occurrence INTEGER NOT NULL,
        PRIMARY KEY(video_id,keyframe_ordinal)) WITHOUT ROWID""",
    "CREATE INDEX by_caption ON frames(caption_id,occurrence,video_id)",
)


def _check_text(text: str) -> None:
    if (
        not isinstance(text, str)
        or not 1 <= len(text) <= 1024
        or not text.isprintable()
        or not text.strip()
    ):
        raise ValueError("Invalid caption or engine")


def _video(batch: str, video: str) -> None:
    if not isinstance(video, str) or not re.fullmatch(_IDS[batch], video):
        raise ValueError("Invalid caption video")


def _sha(value: str) -> None:
    if not isinstance(value, str) or not re.fullmatch("[a-f0-9]{64}", value):
        raise ValueError("Invalid caption digest")


def _frame(idx: int, ordinal: int, ms: int, text: str) -> None:
    if not all(type(i) is int and 0 <= i < 2**63 for i in (idx, ordinal, ms)) or ordinal == 0:
        raise ValueError("Invalid caption frame")
    _check_text(text)


def _words(text: str) -> str:
    # FTS can overmatch apostrophes and non-ASCII boundaries. The final
    # complete-token check always uses the original, unmodified caption.
    return " ".join(re.findall("[a-z0-9]+", unicodedata.normalize("NFC", text).lower()))


def _header(db: sqlite3.Connection, batch: str | None = None) -> sqlite3.Row:
    rows = db.execute(
        "SELECT version,batch,engine,videos,frames,sentences FROM header LIMIT 2"
    ).fetchall()
    if len(rows) != 1:
        raise ValueError("Invalid caption header")
    version, actual, engine, videos, frames, distinct = rows[0]
    if version != _VERSION or actual not in _IDS or (batch is not None and actual != batch):
        raise ValueError("Wrong caption collection or version")
    _check_text(engine)
    if not all(type(n) is int for n in (videos, frames, distinct)) or not (
        videos == frames == distinct == 0 or 1 <= videos <= frames and 1 <= distinct <= frames
    ):
        raise ValueError("Invalid caption coverage")
    return rows[0]


def _connect(path: Path, batch: str, *, engine: str | None = None) -> sqlite3.Connection:
    path = path.absolute()
    if batch not in _IDS or path.as_posix().startswith("//") or path.resolve() != path:
        raise ValueError("Invalid local caption collection or path")
    writing = engine is not None
    if writing:
        _check_text(engine)
        path.parent.mkdir(parents=True, exist_ok=True)
    new = writing and not path.exists()
    mode = "rwc" if new else "rw" if writing else "ro"
    db = sqlite3.connect(path.as_uri() + "?mode=" + mode, uri=True, timeout=2)
    try:
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA trusted_schema=OFF")
        db.execute("PRAGMA temp_store=MEMORY")
        if new:
            with db:
                db.execute("BEGIN IMMEDIATE")
                for statement in _SCHEMA:
                    db.execute(statement)
                db.execute("INSERT INTO header VALUES(?,?,?,0,0,0)", (_VERSION, batch, engine))
        if not writing:
            db.execute("PRAGMA query_only=ON")
            db.execute("BEGIN")
        info = _header(db, batch)
        if writing and info["engine"] != engine:
            raise ValueError("Caption engine mismatch")
        return db
    except BaseException:
        db.close()
        raise


def open_writer(path: Path, batch: str, engine: str) -> sqlite3.Connection:
    """Create or reopen one local index. The caller closes this connection."""
    _check_text(engine)
    return _connect(path, batch, engine=engine)


def append_video(
    db: sqlite3.Connection,
    video: str,
    source_sha256: str,
    digest: str,
    rows: list[tuple[int, int, int, str]],
) -> bool:
    """Commit one complete ordered video or return False on an identical replay."""
    _sha(source_sha256)
    _sha(digest)
    if not isinstance(rows, list) or not rows or db.in_transaction:
        raise ValueError("Expected a complete video and an idle writer")
    last_idx = last_ms = -1
    for k, row in enumerate(rows, 1):
        if not isinstance(row, tuple) or len(row) != 4:
            raise ValueError("Invalid caption row")
        idx, ordinal, ms, text = row
        _frame(idx, ordinal, ms, text)
        if ordinal != k or idx <= last_idx or ms < last_ms or not _words(text):
            raise ValueError("Invalid caption order or text")
        last_idx, last_ms = idx, ms
    with db:
        db.execute("BEGIN IMMEDIATE")
        info = _header(db)
        _video(info["batch"], video)
        old = db.execute(
            "SELECT source_sha256,digest,frames FROM videos WHERE video_id=?", (video,)
        ).fetchone()
        if old is not None:
            saved = db.execute(
                """SELECT f.source_frame_idx,f.keyframe_ordinal,f.timestamp_ms,c.text
                    FROM frames f JOIN captions c ON c.id=f.caption_id
                    WHERE f.video_id=? ORDER BY f.keyframe_ordinal""",
                (video,),
            )
            if (
                tuple(old) != (source_sha256, digest, len(rows))
                or [tuple(r) for r in saved] != rows
            ):
                raise ValueError("Conflicting caption video")
            return False
        db.execute("INSERT INTO videos VALUES(?,?,?,?)", (video, source_sha256, digest, len(rows)))
        occurrences: Counter[int] = Counter()
        ids: dict[str, int] = {}
        added = 0
        for idx, ordinal, ms, text in rows:
            if text not in ids:
                existing = db.execute("SELECT id FROM captions WHERE text=?", (text,)).fetchone()
                if existing is None:
                    cid = db.execute("INSERT INTO captions(text) VALUES(?)", (text,)).lastrowid
                    db.execute("INSERT INTO terms(rowid,words) VALUES(?,?)", (cid, _words(text)))
                    added += 1
                else:
                    cid = existing[0]
                ids[text] = cid
            cid = ids[text]
            occurrences[cid] += 1
            db.execute(
                "INSERT INTO frames VALUES(?,?,?,?,?,?)",
                (video, ordinal, idx, ms, cid, occurrences[cid]),
            )
        db.execute(
            """UPDATE header SET videos=videos+1,frames=frames+?,sentences=sentences+?""",
            (len(rows), added),
        )
    return True


def counters(db: sqlite3.Connection, batch: str) -> dict:
    """Return the counters of an already open caption index."""
    h = _header(db, batch)
    return dict(videos=h["videos"], frames=h["frames"], distinct=h["sentences"], engine=h["engine"])


def coverage(path: Path, batch: str) -> dict:
    """Read counters maintained in the same commit as their frames."""
    with closing(_connect(path, batch)) as db:
        return counters(db, batch)


@lru_cache(maxsize=4)
def _covers_original(
    original: Path, candidate: Path, revisions: tuple[tuple[int, ...], ...]
) -> bool:
    """Compare per-video receipts once per pair of append-only SQLite revisions."""

    def inventory(path: Path, expected: str) -> dict:
        with closing(_connect(path, VBS_V3C)) as db:
            header = counters(db, VBS_V3C)
            if header["engine"] != expected:
                raise ValueError("Unexpected V3C template version")
            rows = {
                v: (sha, digest, n)
                for v, sha, digest, n in db.execute(
                    "SELECT video_id,source_sha256,digest,frames FROM videos"
                )
            }
        if (
            len(rows) != header["videos"]
            or sum(row[2] for row in rows.values()) != header["frames"]
        ):
            raise ValueError("Inconsistent V3C caption inventory")
        return rows

    legacy = inventory(original, "siglip2-template-v1:" + domain_captions.V3C_FINGERPRINT)
    current = inventory(candidate, V3C_V2_ENGINE)
    return bool(current) and legacy.items() <= current.items()


def preferred_v3c_index(original: Path, phrases: tuple[str, ...]) -> Path:
    """Keep V1 during backfill and for phrases absent from the V2 vocabulary."""
    candidate = original.with_name("vbs-v3c-v2.sqlite3")
    try:
        if not candidate.is_file() or candidate.is_symlink():
            return original
        if not domain_captions.v3c_v2_supports(phrase_matcher(phrases)):
            return original
        before = coverage(original, VBS_V3C)
        after = coverage(candidate, VBS_V3C)
        if after["videos"] < before["videos"] or after["frames"] < before["frames"]:
            return original
        revisions = []
        for path, header in ((original, before), (candidate, after)):
            stat = path.stat()
            revisions.append((stat.st_ino, stat.st_mtime_ns, header["videos"], header["frames"]))
        if _covers_original(original, candidate, tuple(revisions)):
            return candidate
    except (OSError, sqlite3.Error, ValueError, TypeError):
        # The alternate database is optional. The caller still checks V1 normally.
        pass
    return original


def match_anchors(
    path: Path, batch: str, phrases: tuple[str, ...], anchors: list[dict]
) -> list[dict]:
    """Intersect the OCR head by ordinal before applying any caption result limit."""
    if len(anchors) > 100:
        raise ValueError("Too many caption anchors")
    matches = phrase_matcher(phrases)
    result = []
    with closing(_connect(path, batch)) as db:
        for anchor in anchors:
            if anchor["batch_id"] != batch:
                raise ValueError("Wrong anchor collection")
            row = db.execute(
                """SELECT f.video_id,f.keyframe_ordinal,f.source_frame_idx,
                       f.timestamp_ms,c.text,v.source_sha256
                FROM frames f JOIN captions c ON c.id=f.caption_id JOIN videos v USING(video_id)
                WHERE f.video_id=? AND f.keyframe_ordinal=?""",
                (anchor["video_id"], anchor["keyframe_ordinal"]),
            ).fetchone()
            if (
                row
                and row["source_frame_idx"] == anchor["source_frame_idx"]
                and row["timestamp_ms"] == anchor["timestamp_ms"]
                and matches(row["text"])
            ):
                _check_text(row["text"])
                result.append(dict(row, batch_id=batch, score=1.0))
    return result


def search_phrases(
    path: Path, batch: str, phrases: tuple[str, ...], *, limit: int = 100
) -> list[dict]:
    """Find all phrases in one caption, rotating videos before repeated frames."""
    if type(limit) is not int or not 1 <= limit <= 200:
        raise ValueError("Expected 1 to 200 caption hits")
    matches = phrase_matcher(phrases)
    if (
        not isinstance(phrases, tuple)
        or not all(isinstance(p, str) for p in phrases)
        or not matches(" ".join(phrases))
    ):
        return []
    # Every quoted fragment consists only of ASCII letters, digits and spaces.
    expression = " AND ".join(f'"{_words(p)}"' for p in dict.fromkeys(phrases))
    groups: dict[str, list[dict]] = {}
    with closing(_connect(path, batch)) as db:
        # Stream distinct matching sentences by first insertion, without a
        # window sort over the corpus. One posting list has every video's
        # first occurrence before any repeat, so limit rows always suffice.
        candidates = db.execute(
            """SELECT c.id,c.text FROM terms(?) t
            CROSS JOIN captions c ON c.id=t.rowid ORDER BY t.rowid""",
            (expression,),
        )
        for cid, text in candidates:
            _check_text(text)
            if not matches(text):
                continue
            postings = db.execute(
                """SELECT f.video_id,f.keyframe_ordinal,f.source_frame_idx,
                    f.timestamp_ms,v.source_sha256 FROM frames f INDEXED BY by_caption
                    CROSS JOIN videos v USING(video_id) WHERE f.caption_id=?
                    ORDER BY f.occurrence,f.video_id,f.keyframe_ordinal LIMIT ?""",
                (cid, limit),
            )
            for video, ordinal, idx, ms, source in postings:
                _video(batch, video)
                _frame(idx, ordinal, ms, text)
                _sha(source)
                group = groups.setdefault(video, [])
                if len(group) < limit:
                    group.append(
                        dict(
                            batch_id=batch,
                            video_id=video,
                            source_frame_idx=idx,
                            keyframe_ordinal=ordinal,
                            timestamp_ms=ms,
                            source_sha256=source,
                            score=1.0,
                            text=text,
                        )
                    )
                if len(groups) == limit:
                    return [g[0] for g in groups.values()]
    output = []
    for i in range(limit):
        for group in groups.values():
            if i < len(group):
                output.append(group[i])
                if len(output) == limit:
                    return output
    return output
