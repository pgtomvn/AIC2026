"""Build or incrementally refresh offline VBS chapter graphs from ready frames."""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import re
import sqlite3
import sys
import zipfile
from contextlib import ExitStack, closing
from pathlib import Path

import numpy as np
import yaml

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.prepare_mvk_objects import prepare
from scripts.rank_vbs_moments import _matrix, _metadata, _read
from src import PROJECT_ROOT
from src.embedding.siglip_encoder import SigLIP2Encoder
from src.graph.vbs_timeline import BATCHES, VERSION, TimelineGraph
from src.ingest.vbs_importer import VbsImporter, parse_duration_seconds
from src.ingest.vbs_state import vbs_embedding_root, vbs_state_config
from src.utils.io_helpers import load_config

_SCHEMA = """
CREATE TABLE header(version INTEGER, batch_id TEXT);
CREATE TABLE videos(video_id TEXT PRIMARY KEY, digest TEXT, manifest TEXT, title TEXT, description TEXT,
                    frames INTEGER, topics INTEGER, detections INTEGER);
CREATE TABLE topics(topic_id INTEGER PRIMARY KEY AUTOINCREMENT, video_id TEXT, ordinal INTEGER,
                    start_ms INTEGER, end_ms INTEGER, keyframe_ordinal INTEGER, source_frame_idx INTEGER,
                    timestamp_ms INTEGER, evidence_source TEXT, text TEXT, UNIQUE(video_id, ordinal));
CREATE VIRTUAL TABLE excerpts USING fts5(text,content='topics',content_rowid='topic_id');
CREATE TABLE detections(video_id TEXT,keyframe_ordinal INTEGER,source_frame_idx INTEGER,label TEXT,
                        confidence REAL,y0 REAL,x0 REAL,y1 REAL,x1 REAL);
CREATE INDEX boxes ON detections(video_id,keyframe_ordinal);
"""


def _open(path: Path, batch: str) -> sqlite3.Connection:
    if path.absolute() != path.resolve() or path.as_posix().startswith("//"):
        raise ValueError("Use a direct local graph path")
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path, timeout=5)
    try:
        db.execute("PRAGMA trusted_schema=OFF")
        db.execute("PRAGMA cache_size=-8192")
        db.execute("PRAGMA max_page_count=262144")
        if not db.execute("SELECT 1 FROM sqlite_master LIMIT 1").fetchone():
            db.executescript("BEGIN IMMEDIATE;" + _SCHEMA)
            db.execute("INSERT INTO header VALUES (?,?)", (VERSION, batch))
            db.commit()
        if db.execute("SELECT * FROM header").fetchall() != [(VERSION, batch)]:
            raise ValueError("Incompatible VBS chapter database")
        return db
    except Exception:
        db.close()
        raise


def _clean(text: str, limit: int) -> str:
    value = " ".join(html.unescape(re.sub(r"<[^>]*>", " ", str(text or ""))).split())
    return value if len(value) <= limit else value[: limit - 1] + "…"


def _description(
    importer: VbsImporter, batch: str, video: str, sha: str
) -> tuple[str, str, dict, int]:
    if batch == "vbs-v3c":
        info = importer._read_v3c_info(video)[0] or {}
        if info.get("v3cId") is not None and int(info["v3cId"]) != int(video):
            raise ValueError("V3C metadata mismatch")
        return _clean(info.get("title"), 120), _clean(info.get("description"), 280), {}, 0
    if batch == "vbs-mvk1":
        folder, stem = video.rsplit("_", 1)
        if folder in ("", ".", ".."):
            raise ValueError("Invalid MVK1 collection")
        raw = _read(
            importer.data_root / "mvk/information/metadata" / folder / f"{stem}.json", 16 << 20
        )
        if hashlib.sha256(raw).hexdigest() != sha:
            raise ValueError("Stale MVK1 metadata")
        payload = json.loads(raw)
        duration_ms = round(parse_duration_seconds(payload.get("duration")) * 1000)
        caps = (payload.get("captions") or [{}])[0]
        ids = caps.get("id") or []
        text = caps.get("ClipCapCaption") or []
        captions = {}
        if len(ids) == len(text) and len({int(i) for i in ids}) == len(ids):
            captions = {int(i): _clean(t, 180) for i, t in zip(ids, text, strict=True) if t}
        return folder.replace("_", " "), "", captions, duration_ms
    label = video.rsplit("_", 1)[0].replace("_", " ") if batch == "vbs-mvk2" else ""
    return label, "", {}, 0


def _objects(archive: zipfile.ZipFile | None, video: str, frames: list, duration_ms: int) -> list:
    detections = []
    if archive is None:
        return detections
    for ordinal, idx, ms, _ in frames:
        key = f"objects/{video}/{ordinal:03d}.json"
        if key not in archive.NameToInfo:
            continue
        row = json.loads(archive.read(key))
        # Use exactly the same endpoint clamp as VbsImporter._build_mvk1_video.
        expected = row["timestamp_ms"]
        if duration_ms > 0:
            expected = min(expected, duration_ms - 1)
        if idx != row["source_frame_idx"] or ms != expected:
            raise ValueError(f"Mismatched detector frame {video}/{ordinal}")
        for label, score, box in zip(
            row["detection_class_entities"],
            row["detection_scores"],
            row["detection_boxes"],
            strict=True,
        ):
            detections.append((video, ordinal, idx, label, score, *box))
    return detections


def _chapters(
    video: str,
    frames: list,
    vectors: np.ndarray,
    cues: list,
    captions: dict,
    title: str,
    description: str,
) -> list:
    """Medoid of each consecutive block by summed cosine similarity, without NxN."""
    count = len(frames)
    groups = min(count, 24, max(3, (count + 9) // 10))
    chapters = []
    cursor = start = 0
    # A shared timestamp belongs to exactly one chapter.
    a = 0
    for group in range(groups):
        b = (group + 1) * count // groups
        while b < count and frames[b - 1][2] == frames[b][2]:
            b += 1
        if b <= a:
            continue
        i = len(chapters)
        if b < count:
            stop = (frames[b - 1][2] + frames[b][2] + 1) // 2
        else:
            stop = max(frames[-1][2] + 1, max((c[1] for c in cues), default=0))
        part = vectors[a:b]
        center = np.einsum("ij,j->i", part, part.mean(axis=0))
        j = a + int(center.argmax())
        ordinal, idx, ms, _ = frames[j]
        lines = []
        while cursor < len(cues) and cues[cursor][0] < stop:
            line = " ".join(cues[cursor][2].split())
            if line and line not in lines and len(lines) < 8:
                lines.append(line)
            cursor += 1
        source, text = "visual", ""
        if lines:
            source, text = "asr", " ".join(lines)[:480]
        elif captions.get(ordinal):
            source, text = "clipcap", captions[ordinal]
        elif i == 0 and (title or description):
            source, text = "metadata", " ".join((title, description)).strip()
        chapters.append((video, i, start, stop, ordinal, idx, ms, source, text))
        a, start = b, stop
    return chapters


def _store(db: sqlite3.Connection, record: tuple, chapters: list, detections: list) -> None:
    video = record[0]
    with db:
        db.execute("BEGIN IMMEDIATE")
        db.execute(
            """INSERT INTO excerpts(excerpts,rowid,text) SELECT 'delete',topic_id,text FROM topics
                    WHERE video_id=? AND text<>''""",
            (video,),
        )
        db.execute("DELETE FROM topics WHERE video_id=?", (video,))
        db.execute("DELETE FROM detections WHERE video_id=?", (video,))
        db.executemany("INSERT INTO topics VALUES (NULL,?,?,?,?,?,?,?,?,?)", chapters)
        db.execute(
            "INSERT INTO excerpts(rowid,text) SELECT topic_id,text FROM topics WHERE video_id=? AND text<>''",
            (video,),
        )
        db.executemany("INSERT INTO detections VALUES (?,?,?,?,?,?,?,?,?)", detections)
        db.execute("INSERT OR REPLACE INTO videos VALUES (?,?,?,?,?,?,?,?)", record)


def _fingerprint() -> str:
    cfg = yaml.safe_load((PROJECT_ROOT / "config/settings.yaml").read_text(encoding="utf-8"))[
        "models"
    ]["visual"]
    return SigLIP2Encoder(
        cfg["model_name"],
        revision=cfg["revision"],
        device="cpu",
        cache_dir=PROJECT_ROOT / cfg["cache_dir"],
        local_files_only=True,
    ).fingerprint


def build(
    dataset: str,
    data_root: Path,
    videos: list[str] | None,
    *,
    database: Path | None = None,
    graph_root: Path = PROJECT_ROOT / "data/graphs",
    importer: VbsImporter | None = None,
    config: dict | None = None,
) -> dict:
    """Read ready canonical rows only. A failed video leaves its old graph intact."""
    batch = f"vbs-{dataset}"
    cfg = config if config is not None else load_config()
    if database is None:
        cfg = vbs_state_config(cfg, batch, root=data_root)
        database = PROJECT_ROOT / cfg["data"]["artifact_db"]
    graph = TimelineGraph(graph_root, batch)
    fp = _fingerprint()
    model_path = vbs_embedding_root(cfg, data_root) / batch / fp
    result = dict(
        batch_id=batch,
        videos=0,
        frames=0,
        topics=0,
        next_edges=0,
        detections=0,
        updated=0,
        reused=0,
    )
    importer = importer or VbsImporter(data_root=data_root)
    if importer.data_root.absolute() != data_root.absolute():
        raise ValueError("Mismatched VBS importer root")
    with ExitStack() as stack:
        repo = stack.enter_context(
            closing(sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True))
        )
        if videos is None:
            videos = [
                r[0]
                for r in repo.execute(
                    "SELECT DISTINCT video_id FROM canonical_frames WHERE batch_id=? AND index_ready=1 ORDER BY video_id",
                    (batch,),
                )
            ]
        if (
            not videos
            or len(set(videos)) != len(videos)
            or not all(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", v) for v in videos)
        ):
            raise ValueError("Expected unique ready VBS video IDs")
        archive = None
        if dataset == "mvk1":
            folder = graph.path.parent / "visione"
            prepare(data_root / "mvk/visione_mvk1", folder)
            archive = stack.enter_context(zipfile.ZipFile(folder / "objects.zip"))
        db = stack.enter_context(closing(_open(graph.path, batch)))
        for video in videos:
            args = (batch, video)
            with repo:
                repo.execute("BEGIN")
                frames = repo.execute(
                    """SELECT keyframe_ordinal,source_frame_idx,timestamp_ms,source_sha256
                    FROM canonical_frames WHERE batch_id=? AND video_id=? AND index_ready=1 ORDER BY keyframe_ordinal""",
                    args,
                ).fetchall()
                cues = repo.execute(
                    """SELECT start_ms,end_ms,text_nfc FROM canonical_text_segments WHERE
                    batch_id=? AND video_id=? AND kind='asr' AND index_ready=1 ORDER BY start_ms,end_ms,segment_id""",
                    args,
                ).fetchall()
            if not frames or len(frames) > 16384:
                raise ValueError(f"Missing or oversized timeline {video}")
            path = model_path / f"{video}.json"
            manifest = _read(path, 16 << 20)
            manifest_sha = hashlib.sha256(manifest).hexdigest()
            keys, indices = _metadata(path, fp)
            hashes = [f["source_sha256"] for f in json.loads(manifest)["frames"]]
            if [
                (k[2], idx, k[3], sha) for k, idx, sha in zip(keys, indices, hashes, strict=True)
            ] != frames or keys[0][:2] != args:
                raise ValueError(f"Stale manifest for {batch}/{video}")
            vectors = _matrix(model_path / f"{video}.npy", len(frames))
            title, desc, captions, duration_ms = _description(importer, batch, video, frames[0][3])
            detections = _objects(archive, video, frames, duration_ms)
            chapters = _chapters(video, frames, vectors, cues, captions, title, desc)
            del vectors
            digest = hashlib.sha256(
                json.dumps(
                    [manifest_sha, title, desc, chapters, detections], allow_nan=False
                ).encode()
            ).hexdigest()
            record = (
                video,
                digest,
                manifest_sha,
                title,
                desc,
                len(frames),
                len(chapters),
                len(detections),
            )
            if db.execute("SELECT * FROM videos WHERE video_id=?", (video,)).fetchone() == record:
                result["reused"] += 1
            else:
                _store(db, record, chapters, detections)
                result["updated"] += 1
            result["videos"] += 1
            result["frames"] += len(frames)
            result["topics"] += len(chapters)
            result["next_edges"] += len(chapters) - 1
            result["detections"] += len(detections)
    result["bytes"] = graph.path.stat().st_size
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=[b[4:] for b in BATCHES], required=True)
    parser.add_argument("--data-root", required=True, type=Path)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--videos", nargs="+")
    group.add_argument("--full", action="store_true", help="Process all ready videos in this batch")
    args = parser.parse_args()
    print(json.dumps(build(args.dataset, args.data_root, args.videos)))


if __name__ == "__main__":
    main()
