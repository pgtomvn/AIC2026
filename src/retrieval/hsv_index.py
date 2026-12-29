"""Bounded, optional VBS HSV sidecar. Reads never create or repair a database."""

from __future__ import annotations

import hashlib
import json
import math
import sqlite3
import stat
import struct
import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import PIL

from src.contracts import FrameRecord
from src.retrieval.batch_scope import VBS_BATCHES
from src.retrieval.qa_media import _ALLOWED_SUFFIXES, CanonicalImageResolver

CENTER_BOX = (2 / 7, 2 / 7, 5 / 7, 5 / 7)
HSV_VERSION = "hsv-color-v4-shared-hsv"
_COLORS = ("red", "blue", "yellow", "green", "black", "white", "pink", "purple")
_PAIR = struct.Struct("<16d")
_SCHEMA = (
    "CREATE TABLE hsv_v1 (frame BLOB PRIMARY KEY, revision BLOB NOT NULL, "
    "descriptor BLOB NOT NULL, checksum BLOB NOT NULL) WITHOUT ROWID"
)
_MAX_BATCH = 100
_Key = tuple[str, str, int]


def _digest(*values: object) -> bytes:
    return hashlib.sha256(json.dumps(values, separators=(",", ":")).encode()).digest()


def _key(frame: FrameRecord) -> _Key:
    return frame.batch_id, frame.video_id, frame.source_frame_idx


def fresh_resolver(resolver: CanonicalImageResolver) -> CanonicalImageResolver:
    """Normalize with identical limits but no cached JPEG from a replaced file."""
    return CanonicalImageResolver(
        resolver.allowed_roots,
        max_input_bytes=resolver.max_input_bytes,
        max_pixels=resolver.max_pixels,
        max_dimension=resolver.max_dimension,
        jpeg_quality=resolver.jpeg_quality,
        normalized_cache_entries=1,
    )


@dataclass(frozen=True, slots=True)
class HSVPair:
    """Full image and central 3/7 region, with lossless double precision."""

    full: dict[str, float]
    center: dict[str, float]

    def pack(self) -> bytes:
        return _PAIR.pack(*(roi[color] for roi in (self.full, self.center) for color in _COLORS))

    @classmethod
    def unpack(cls, data: bytes) -> HSVPair:
        values = _PAIR.unpack(data)
        if not all(math.isfinite(v) and 0 <= v <= 1 for v in values):
            raise ValueError("invalid HSV ratios")
        return cls(
            dict(zip(_COLORS, values[:8], strict=True)), dict(zip(_COLORS, values[8:], strict=True))
        )


class HSVIndex:
    """Versioned, request-batched index of local VBS image descriptors."""

    def __init__(self, path: str | Path, *, max_bytes: int = 1_073_741_824) -> None:
        if type(max_bytes) is not int or not 8192 <= max_bytes <= 2**40:
            raise ValueError("HSV database limit must be between 8 KiB and 1 TiB")
        self.path = Path(path)
        self.max_bytes = max_bytes

    @property
    def fingerprint(self) -> str:
        return _digest("hsv-index-v1", HSV_VERSION, PIL.__version__, CENTER_BOX, _COLORS).hex()

    def revision(self, frame: FrameRecord, resolver: CanonicalImageResolver) -> bytes:
        """Validate local access and identify the current file without decoding it."""
        if frame.batch_id not in VBS_BATCHES or "://" in frame.image_uri:
            raise ValueError("HSV indexing requires a local VBS frame")
        path = resolver._approved_path(frame.image_uri)
        info = path.stat()
        if (
            path.suffix.casefold() not in _ALLOWED_SUFFIXES
            or not stat.S_ISREG(info.st_mode)
            or not 1 <= info.st_size <= resolver.max_input_bytes
        ):
            raise ValueError("unsupported HSV source image")
        return _digest(
            self.fingerprint,
            resolver.fingerprint,
            _key(frame),
            frame.timestamp_ms,
            frame.keyframe_ordinal,
            frame.source_sha256,
            frame.extractor_version,
            frame.image_uri,
            str(path),
            info.st_size,
            info.st_mtime_ns,
            info.st_ctime_ns,
            info.st_dev,
            info.st_ino,
        )

    @contextmanager
    def _open(self, mode: str) -> Iterator[sqlite3.Connection]:
        if mode != "rwc" and self.path.stat().st_size > self.max_bytes:
            raise ValueError("HSV database exceeds configured limit")
        uri = self.path.absolute().as_uri() + "?mode=" + mode
        db = sqlite3.connect(uri, uri=True, timeout=0 if mode == "ro" else 1)
        try:
            db.execute("PRAGMA trusted_schema=OFF")
            db.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, 64 * 1024)
            if mode == "ro":
                db.execute("PRAGMA query_only=ON")
            else:
                pages = self.max_bytes // db.execute("PRAGMA page_size").fetchone()[0]
                if db.execute(f"PRAGMA max_page_count={pages}").fetchone()[0] > pages:
                    raise ValueError("HSV database exceeds configured limit")
            if mode == "rwc":
                db.execute("BEGIN IMMEDIATE")
                if not db.execute("SELECT 1 FROM sqlite_schema LIMIT 1").fetchone():
                    db.execute(_SCHEMA)
            if db.execute("SELECT sql FROM sqlite_schema LIMIT 2").fetchall() != [(_SCHEMA,)]:
                raise ValueError("incompatible HSV database")
            yield db
            if mode != "ro":
                db.commit()
        finally:
            db.close()

    def initialize(self) -> None:
        """Explicitly create or validate the sidecar. Never migrate unknown tables."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._open("rw" if self.path.exists() else "rwc"):
            pass

    def count(self) -> int:
        """Count persisted rows, including any stale versions not yet refreshed."""
        with self._open("ro") as db:
            return db.execute("SELECT count(*) FROM hsv_v1").fetchone()[0]

    def lookup(
        self,
        frames: Sequence[FrameRecord],
        resolver: CanonicalImageResolver,
        *,
        deadline: float | None = None,
    ) -> dict[_Key, HSVPair]:
        """Fetch at most 100 keys at once and accept only intact, current matches."""
        if not 1 <= len(frames) <= _MAX_BATCH:
            return {}
        requested = {}
        for frame in frames:
            if frame.batch_id not in VBS_BATCHES:
                continue
            key = _digest(*_key(frame))
            if key in requested and requested[key] != frame:
                # A single canonical identity cannot represent two source revisions.
                return {}
            requested[key] = frame
        if not requested or (deadline is not None and time.perf_counter() > deadline):
            return {}
        placeholders = ",".join("?" for _ in requested)
        try:
            with self._open("ro") as db:
                rows = db.execute(
                    "SELECT frame, revision, descriptor, checksum FROM hsv_v1 "
                    f"WHERE frame IN ({placeholders})",
                    tuple(requested),
                ).fetchall()
        except (OSError, ValueError, sqlite3.Error):
            return {}
        hits = {}
        for key, revision, data, checksum in rows:
            if deadline is not None and time.perf_counter() > deadline:
                break
            if not all(isinstance(v, bytes) for v in (key, revision, data, checksum)):
                continue
            frame = requested.get(key)
            if frame is None or len(data) != _PAIR.size or len(revision) != 32:
                continue
            if hashlib.sha256(key + revision + data).digest() != checksum:
                continue
            try:
                if self.revision(frame, resolver) == revision:
                    hits[_key(frame)] = HSVPair.unpack(data)
            except (OSError, RuntimeError, ValueError):
                continue
        return hits

    def write(
        self,
        frames: Sequence[FrameRecord],
        resolver: CanonicalImageResolver,
        *,
        skip_existing: bool = True,
    ) -> int:
        """Compute one bounded batch before acquiring a write lock, then commit atomically."""
        from src.retrieval.color_filter import HSVColorVerifier

        if not 1 <= len(frames) <= _MAX_BATCH or len({_key(f) for f in frames}) != len(frames):
            raise ValueError("expected 1..100 distinct VBS frame identities")
        hits = self.lookup(frames, resolver) if skip_existing else {}
        if len(hits) == len(frames):
            return 0
        verifier = HSVColorVerifier(fresh_resolver(resolver))
        verifier.begin_request()
        rows = []
        for frame in frames:
            if _key(frame) in hits:
                continue
            revision = self.revision(frame, resolver)
            full, _ = verifier.ratios(frame, box=None)
            center, _ = verifier.ratios(frame, box=CENTER_BOX)
            if self.revision(frame, resolver) != revision:
                raise ValueError("HSV image changed during normalization")
            key = _digest(*_key(frame))
            data = HSVPair(full, center).pack()
            rows.append((key, revision, data, hashlib.sha256(key + revision + data).digest()))
        if rows:
            with self._open("rw") as db:
                db.executemany("INSERT OR REPLACE INTO hsv_v1 VALUES (?,?,?,?)", rows)
        return len(rows)
