"""Exact English phrases in one V3C speech cue, backed by the active canonical catalog."""

from __future__ import annotations

import re
import sqlite3
import unicodedata
from collections.abc import Callable, Mapping, Sequence
from contextlib import closing
from pathlib import Path
from typing import Any, NamedTuple

_BATCH = "vbs-v3c"
_FILTER = "batch_id = 'vbs-v3c'"
_WORD = re.compile(r"[^\W_]+(?:'[^\W_]+)*")
_MAX_GAP_MS = 1_000


class SpokenUnavailable(RuntimeError):
    """The requested speech channel or its canonical frame catalog cannot be read safely."""


class _Cue(NamedTuple):
    video: str
    segment: str
    start: int
    end: int
    text: str


def _tokens(text: str) -> str:
    # Unicode boundaries prevent partial matches such as "caf" inside "café".
    # Keeping an internal apostrophe also prevents "can" matching "can't".
    text = unicodedata.normalize("NFC", text).lower().replace("’", "'")
    return " ".join(_WORD.findall(text))


def _phrases(phrases: tuple[str, ...]) -> tuple[str, ...]:
    if (
        not isinstance(phrases, tuple)
        or not 1 <= len(phrases) <= 4
        or any(not isinstance(p, str) for p in phrases)
        or sum(len(p) for p in phrases) > 512
    ):
        return ()
    normalized = tuple(dict.fromkeys(_tokens(p) for p in phrases))
    if any(not p or not p.isascii() for p in normalized):
        return ()
    return normalized


def _contains(text: str, normalized: tuple[str, ...]) -> bool:
    haystack = f" {_tokens(text)} "
    return all(f" {phrase} " in haystack for phrase in normalized)


def phrase_matcher(phrases: tuple[str, ...]) -> Callable[[str], bool]:
    """Normalize a query once for a request-scoped SQLite callback."""
    normalized = _phrases(phrases)

    def matches(text: str) -> bool:
        return bool(normalized and isinstance(text, str) and _contains(text, normalized))

    return matches


def contains_phrases(text: str, phrases: tuple[str, ...]) -> bool:
    """Require every complete token sequence in one text. Separate phrases may be unordered."""
    return phrase_matcher(phrases)(text)


def _candidates(store: Any, normalized: tuple[str, ...], depth: int) -> list[_Cue]:
    # Meili proposes candidates. It may tolerate typos and drop terms even for
    # a nonempty response, so never accept its ranking as proof of a match.
    quoted = " ".join(f'"{phrase}"' for phrase in normalized)
    result = {}
    for query in (quoted, " ".join(normalized)):
        hits = store.search(query, top_k=depth, filters=_FILTER)
        if not isinstance(hits, list):
            raise SpokenUnavailable("Invalid speech search response")
        for hit in hits[:depth]:
            p = hit["payload"]
            if not isinstance(p, Mapping):
                raise SpokenUnavailable("Invalid speech document")
            if p["batch_id"] != _BATCH or p["kind"] != "asr":
                continue
            cue = _Cue(p["video_id"], p["segment_id"], p["start_ms"], p["end_ms"], p["text_nfc"])
            if (
                not isinstance(cue.video, str)
                or not re.fullmatch(r"[0-9]{5}", cue.video)
                or not isinstance(cue.segment, str)
                or not cue.segment.strip()
                or type(cue.start) is not int
                or type(cue.end) is not int
                or not 0 <= cue.start <= cue.end < 2**63 - _MAX_GAP_MS
                or not isinstance(cue.text, str)
                or not cue.text.strip()
            ):
                raise SpokenUnavailable("Invalid speech cue")
            if _contains(cue.text, normalized):
                result.setdefault((cue.video, cue.segment), cue)
        if result:
            break
    if not result and not store.is_available(filters=_FILTER):
        raise SpokenUnavailable("No indexed V3C speech")
    return list(result.values())


def _resolve(db: sqlite3.Connection, cues: Sequence[_Cue]) -> list[dict[str, Any]]:
    """Check current cue text, interval and readiness, then resolve one ready frame per cue."""
    values = ",".join("(?,?)" for _ in cues)
    # Keep the small request list on the outside of both indexed joins. The
    # interval is inclusive. Equidistant frames prefer earlier time, then ID.
    sql = f"""
        WITH wanted(video,segment) AS (VALUES {values})
        SELECT s.video_id,s.segment_id,s.text_nfc,s.start_ms,s.end_ms,
               f.source_frame_idx,f.keyframe_ordinal,f.timestamp_ms,f.shot_id
          FROM wanted w
          CROSS JOIN canonical_text_segments s
          CROSS JOIN canonical_frames f
         WHERE s.batch_id=? AND s.video_id=w.video AND s.segment_id=w.segment
           AND s.kind='asr' AND s.index_ready=1
           AND f.batch_id=s.batch_id AND f.video_id=s.video_id AND f.index_ready=1
           AND f.timestamp_ms BETWEEN s.start_ms-? AND s.end_ms+?
    """
    args = [value for c in cues for value in (c.video, c.segment)]
    best = {}
    for row in db.execute(sql, (*args, _BATCH, _MAX_GAP_MS, _MAX_GAP_MS)):
        video, segment, text, start, end, source, ordinal, ms, shot = row
        if (
            type(source) is not int
            or source < 0
            or type(ordinal) is not int
            or ordinal < 1
            or type(ms) is not int
            or ms < 0
            or not isinstance(shot, str)
            or not shot.strip()
        ):
            raise SpokenUnavailable("Invalid canonical speech frame")
        cue = _Cue(video, segment, start, end, text)
        # Twice the midpoint distance preserves half-millisecond ties exactly.
        candidate = (abs(2 * ms - start - end), ms, source, ordinal, shot)
        if cue not in best or candidate < best[cue]:
            best[cue] = candidate

    matches = []
    for cue in cues:
        # The key includes text and both times. Stale Meili receipts cannot
        # substitute another cue with the same ID, or a nearby spoken phrase.
        if cue not in best:
            continue
        _, ms, source, ordinal, shot = best[cue]
        matches.append(
            dict(
                batch_id=_BATCH,
                video_id=cue.video,
                source_frame_idx=source,
                keyframe_ordinal=ordinal,
                timestamp_ms=ms,
                shot_id=shot,
                segment_id=cue.segment,
                text=cue.text,
                start_ms=cue.start,
                end_ms=cue.end,
            )
        )
    return matches


def _catalog(context: Any) -> Path:
    if tuple(context.validate_batch_filters((_BATCH,))) != (_BATCH,):
        raise SpokenUnavailable("V3C is outside the active scope")
    path = Path(context.artifact_repository.path).absolute()
    if path.as_posix().startswith("//") or path.resolve(strict=True) != path or not path.is_file():
        raise SpokenUnavailable("Invalid V3C catalog path")
    return path


def _read(path: Path) -> sqlite3.Connection:
    return sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=3)


def search_spoken(
    context: Any, phrases: tuple[str, ...], *, limit: int = 50
) -> list[dict[str, Any]]:
    """Return matching speech cues and nearest ready frames, at most 1 s outside each cue."""
    if type(limit) is not int or not 1 <= limit <= 100:
        raise ValueError("Spoken result limit must be 1–100")
    normalized = _phrases(phrases)
    if not normalized:
        return []
    try:
        path = _catalog(context)
        (store,) = (c.store for c in context.pipeline.lexical_channels if c.name == "asr")
        cues = _candidates(store, normalized, max(50, 2 * limit))
        if not cues:
            return []
        results = []
        with closing(_read(path)) as db:
            db.execute("PRAGMA query_only=ON")
            db.execute("PRAGMA trusted_schema=OFF")
            step = max(25, limit)
            for i in range(0, len(cues), step):
                results.extend(_resolve(db, cues[i : i + step]))
                if len(results) >= limit:
                    break
        return results[:limit]
    except SpokenUnavailable:
        raise
    except Exception:
        # Store clients can expose URLs and credentials in low-level errors.
        raise SpokenUnavailable("V3C speech search unavailable") from None


def match_spoken(context: Any, frames: list[dict], phrases: tuple[str, ...]) -> list[dict]:
    """Intersect up to 100 verified OCR frames with speech at the exact frame time."""
    if len(frames) > 100:
        raise ValueError("At most 100 frames can be checked against speech")
    normalized = _phrases(phrases)
    if not frames or not normalized:
        return []
    selected = []
    for frame in frames:
        if frame.get("batch_id") != _BATCH:
            continue
        video = frame.get("video_id")
        source = frame.get("source_frame_idx")
        ms = frame.get("timestamp_ms")
        if (
            isinstance(video, str)
            and re.fullmatch("[0-9]{5}", video)
            and type(source) is int
            and 0 <= source < 2**63
            and type(ms) is int
            and 0 <= ms < 2**63
        ):
            selected.append(((video, source, ms), frame))
    if not selected:
        return []
    unique = dict.fromkeys(key for key, _ in selected)
    values = ",".join("(?,?,?)" for _ in unique)
    sql = f"""
        WITH wanted(video,source,ms) AS (VALUES {values})
        SELECT f.video_id,f.source_frame_idx,f.timestamp_ms,s.segment_id,
               s.text_nfc,s.start_ms,s.end_ms
          FROM wanted w
          CROSS JOIN canonical_frames f
          CROSS JOIN canonical_text_segments s
         WHERE f.batch_id=? AND f.video_id=w.video AND f.source_frame_idx=w.source
           AND f.index_ready=1 AND f.timestamp_ms=w.ms
           AND s.batch_id=f.batch_id AND s.video_id=f.video_id
           AND s.kind='asr' AND s.index_ready=1 AND s.start_ms<=w.ms AND s.end_ms>=w.ms
    """
    args = [value for key in unique for value in key]
    best = {}
    try:
        with closing(_read(_catalog(context))) as db:
            db.execute("PRAGMA query_only=ON")
            db.execute("PRAGMA trusted_schema=OFF")
            for video, source, ms, sid, text, start, end in db.execute(sql, (*args, _BATCH)):
                if not _contains(text, normalized):
                    continue
                key = video, source, ms
                candidate = (abs(2 * ms - start - end), start, sid, end, text)
                if key not in best or candidate < best[key]:
                    best[key] = candidate
    except SpokenUnavailable:
        raise
    except Exception:
        raise SpokenUnavailable("V3C speech verification unavailable") from None

    matches = []
    for key, frame in selected:
        if key in best:
            _, start, _, end, text = best[key]
            matches.append({**frame, "speech": dict(text=text, start_ms=start, end_ms=end)})
    return matches
