"""Build a bounded MVK1 ClipCap search index from active frame receipts."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sqlite3
import sys
import tempfile
from contextlib import closing
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.vbs_disk import PROJECT_RESERVE_GIB
from src import PROJECT_ROOT
from src.ingest.mvk_small import check_short_metadata, direct, parts
from src.ingest.vbs_importer import resolve_vbs_data_root
from src.ingest.vbs_state import vbs_state_config
from src.retrieval.mvk_captions import BATCH, DEFAULT_PATH, MAX_BYTES, VERSION, coverage, words
from src.utils.io_helpers import load_config

_SHORT = "NusaPenida_Jul2022_0100"
_SCHEMA = """
CREATE TABLE videos(video_id TEXT PRIMARY KEY,source_sha256 TEXT NOT NULL);
CREATE TABLE captions(id INTEGER PRIMARY KEY,text TEXT NOT NULL UNIQUE);
CREATE VIRTUAL TABLE terms USING fts5(words, tokenize='porter unicode61', content='');
CREATE TABLE frames(video_id TEXT NOT NULL,source_frame_idx INTEGER NOT NULL,
    keyframe_ordinal INTEGER NOT NULL,timestamp_ms INTEGER NOT NULL,caption_id INTEGER NOT NULL,
    PRIMARY KEY(video_id,source_frame_idx), UNIQUE(video_id,keyframe_ordinal));
CREATE INDEX by_caption ON frames(caption_id);
CREATE TABLE header(version INTEGER,batch_id TEXT,videos INTEGER,frames INTEGER);
"""


def _read_db(path: Path) -> sqlite3.Connection:
    db = sqlite3.connect(direct(path).as_uri() + "?mode=ro", uri=True, timeout=3)
    db.execute("PRAGMA query_only=ON")
    db.execute("PRAGMA trusted_schema=OFF")
    db.execute("PRAGMA temp_store=MEMORY")
    return db


def _pairs(metadata: dict, name: str, field: str) -> dict[str, str]:
    group = metadata.get(name)
    if not isinstance(group, list) or len(group) != 1 or not isinstance(group[0], dict):
        raise ValueError(f"Expected one {name} group")
    ids = group[0].get("id")
    values = group[0].get(field)
    if not isinstance(ids, list) or not isinstance(values, list) or len(ids) != len(values):
        raise ValueError(f"Misaligned {name} arrays")
    result = {}
    for key, value in zip(ids, values, strict=True):
        if not isinstance(key, str) or not re.fullmatch(r"[0-9]{5}", key) or key in result:
            raise ValueError(f"Invalid or duplicate {name} ID")
        if not isinstance(value, str) or not value.strip() or len(value) > 1024 or "\0" in value:
            raise ValueError(f"Invalid {field} value")
        result[key] = value
    return result


def _video(root: Path, db: sqlite3.Connection, video: str, sha: str, count: int) -> list:
    location, stem = parts(video)
    path = direct(root / "mvk/information/metadata" / location / f"{stem}.json")
    if not path.is_file() or not 0 < path.stat().st_size <= 16 << 20:
        raise ValueError("Missing or oversized MVK1 metadata")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != sha:
        raise ValueError("Stale MVK1 metadata")
    data = json.loads(raw)
    if not isinstance(data, dict) or data.get("filename") != f"{stem}.mp4":
        raise ValueError("Unexpected MVK1 filename")
    images = _pairs(data, "selected_frames", "path")
    captions = _pairs(data, "captions", "ClipCapCaption")
    if images.keys() != captions.keys():
        raise ValueError("MVK1 image and caption IDs differ")
    short = video == _SHORT and not images
    if short:
        check_short_metadata(video, data)
    if count != (1 if short else len(images)):
        raise ValueError("Unexpected MVK1 frame receipt count")
    rows = db.execute(
        """SELECT source_frame_idx,keyframe_ordinal,timestamp_ms,image_uri,source_sha256,
                  shot_id,extractor_version,index_ready
           FROM canonical_frames WHERE batch_id=? AND video_id=? ORDER BY keyframe_ordinal""",
        (BATCH, video),
    )
    result = []
    ordinal = 0
    previous_index = previous_ms = -1
    for ordinal, row in enumerate(rows, 1):
        idx, k, ms, uri, digest, shot, version, ready = row
        key = f"{ordinal:05d}"
        if (
            ready != 1
            or digest != sha
            or k != ordinal
            or shot != f"mvk1:{key}"
            or type(idx) is not int
            or idx <= previous_index
            or type(ms) is not int
            or ms < 0
            or ms < previous_ms
        ):
            raise ValueError("MVK1 canonical frame identity mismatch")
        previous_index, previous_ms = idx, ms
        if short:
            if (
                not re.fullmatch("vbs-mvk1-small-midpoint-v1-[a-f0-9]{16}", version)
                or Path(uri) != root / f"mvk/small-keyframes/MVK1/{video}.jpg"
            ):
                raise ValueError("Unexpected MVK1 midpoint")
            continue
        relative = f"information/selected_frames/{location}/{stem}_{key}.jpg"
        if (
            version != "vbs-mvk1-keyframes-v1"
            or images.get(key) != relative
            or Path(uri) != root / "mvk" / relative
        ):
            raise ValueError("MVK1 image, source version or ordinal mismatch")
        result.append((video, idx, k, ms, " ".join(captions[key].split())))
    if ordinal != count:
        raise ValueError("Missing or extra MVK1 canonical frames")
    return result


def _inventory(jobs: sqlite3.Connection, limit: int | None) -> list:
    rows = jobs.execute(
        """SELECT v.video_id,v.source_sha256,a.size_bytes,a.sha256
           FROM videos v
           JOIN stages f ON f.batch_id=v.batch_id AND f.video_id=v.video_id
                AND f.stage_name='vbs_frames' AND f.state='completed'
           JOIN artifacts a ON a.batch_id=v.batch_id AND a.video_id=v.video_id
                AND a.stage_name=f.stage_name AND a.fingerprint=f.fingerprint
                AND a.kind='vbs_frames'
           JOIN stages q ON q.batch_id=v.batch_id AND q.video_id=v.video_id
                AND q.stage_name='qdrant_vectors' AND q.state='completed'
           WHERE v.batch_id=? AND v.active=1 ORDER BY v.video_id LIMIT ?""",
        (BATCH, limit or 1374),
    ).fetchall()
    if (
        not rows
        or len({r[0] for r in rows}) != len(rows)
        or any(sha != art_sha or type(n) is not int or n <= 0 for _, sha, n, art_sha in rows)
    ):
        raise ValueError("Incomplete MVK1 ledger receipts")
    if limit is None and (len(rows) != 1373 or sum(r[2] for r in rows) != 43798):
        raise ValueError("Full MVK1 build requires 1,373 active videos and 43,798 frames")
    return rows


def _space(folder: Path) -> None:
    if shutil.disk_usage(folder).free <= (PROJECT_RESERVE_GIB << 30) + MAX_BYTES:
        raise OSError(f"Reserve {PROJECT_RESERVE_GIB} GiB free plus the MVK1 index budget")


def _populate(target: Path, root: Path, catalog: Path, artifacts: Path, limit: int | None) -> dict:
    with (
        closing(_read_db(catalog)) as jobs,
        closing(_read_db(artifacts)) as frames,
        closing(sqlite3.connect(target)) as db,
    ):
        db.execute("PRAGMA trusted_schema=OFF")
        db.execute("PRAGMA temp_store=MEMORY")
        db.execute("PRAGMA cache_size=-4096")
        db.execute("PRAGMA page_size=4096")
        db.execute(f"PRAGMA max_page_count={MAX_BYTES // 4096 - 1}")
        db.executescript("BEGIN IMMEDIATE;" + _SCHEMA)
        videos = _inventory(jobs, limit)
        skipped = []
        for i, (video, sha, count, _) in enumerate(videos):
            if i % 32 == 0:
                _space(target.parent)
            try:
                rows = _video(root, frames, video, sha, count)
            except (ValueError, TypeError, OSError) as exc:
                raise ValueError(f"{video}: {exc}") from exc
            if not rows:
                skipped.append(video)
                continue
            db.execute("INSERT INTO videos VALUES(?,?)", (video, sha))
            for vid, idx, k, ms, text in rows:
                db.execute("INSERT OR IGNORE INTO captions(text) VALUES(?)", (text,))
                (cid,) = db.execute("SELECT id FROM captions WHERE text=?", (text,)).fetchone()
                db.execute("INSERT INTO frames VALUES(?,?,?,?,?)", (vid, idx, k, ms, cid))
        if videos != _inventory(jobs, limit):
            raise ValueError("MVK1 ledger changed during the build")
        if limit is None and skipped != [_SHORT]:
            raise ValueError("Unexpected MVK1 caption exclusions")
        n = db.execute("SELECT count(*) FROM frames").fetchone()[0]
        if not n or (limit is None and n != 43797):
            raise ValueError("Unexpected indexed MVK1 frame count")
        # Process one distinct sentence at a time. Repeated captions retain every frame link.
        for cid, sentence in db.execute("SELECT id,text FROM captions ORDER BY id"):
            db.execute(
                "INSERT INTO terms(rowid,words) VALUES(?,?)", (cid, " ".join(words(sentence)))
            )
        db.execute("INSERT INTO terms(terms) VALUES('integrity-check')")
        db.execute(
            "INSERT INTO header VALUES(?,?,?,?)", (VERSION, BATCH, len(videos) - len(skipped), n)
        )
        db.commit()
        if db.execute("PRAGMA quick_check").fetchone() != ("ok",):
            raise ValueError("MVK1 index failed integrity checks")
        distinct = db.execute("SELECT count(*) FROM captions").fetchone()[0]
    return dict(distinct=distinct, excluded=skipped)


def build(config: dict, output: Path, *, limit: int | None = None, full: bool = False) -> dict:
    """Build a fresh sidecar. A partial build always requires a separate destination."""
    if full == (limit is not None) or (
        limit is not None and (type(limit) is not int or not 1 <= limit <= 100)
    ):
        raise ValueError("Choose full or a video limit in 1..100")
    target = direct(output.absolute())
    if not full and target == DEFAULT_PATH:
        raise ValueError("Provide a separate --output for a limited build")
    if target.is_symlink() or target.exists():
        raise FileExistsError(target)
    selected = vbs_state_config(config, BATCH)
    root = direct(resolve_vbs_data_root(selected).absolute())
    if target.is_relative_to(root):
        raise ValueError("Keep the caption index outside the VBS source directory")
    catalog, artifacts = (PROJECT_ROOT / selected["data"][k] for k in ("catalog_db", "artifact_db"))
    target.parent.mkdir(parents=True, exist_ok=True)
    _space(target.parent)
    with tempfile.NamedTemporaryFile(dir=target.parent, prefix=".mvk1-", delete=False) as tmp:
        scratch = Path(tmp.name)
    try:
        stats = _populate(scratch, root, catalog, artifacts, limit)
        stats.update(coverage(scratch), bytes=scratch.stat().st_size)
        _space(target.parent)
        # Windows rename never replaces a competing publisher, unlike POSIX rename.
        if os.name == "nt":
            scratch.rename(target)
        else:
            os.link(scratch, target)
        return stats
    finally:
        scratch.unlink(missing_ok=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    scope = parser.add_mutually_exclusive_group(required=True)
    scope.add_argument("--limit", type=int, help="Read the first 1..100 active videos")
    scope.add_argument(
        "--full", action="store_true", help="Require the full official MVK1 inventory"
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_PATH)
    args = parser.parse_args(argv)
    result = build(load_config(), args.output, limit=args.limit, full=args.full)
    print(json.dumps(dict(output=str(args.output), **result)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
