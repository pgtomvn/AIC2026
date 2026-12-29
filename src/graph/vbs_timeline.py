"""Read-only VBS chapters, representative images and optional detector evidence.

Adjacent chapter ordinals within one video encode NEXT. The compact SQLite
representation avoids loading millions of graph nodes for a single lookup.
"""

from __future__ import annotations

import re
import sqlite3
import threading
from array import array
from contextlib import closing, contextmanager
from pathlib import Path
from typing import Any, Iterator

import numpy as np

from src.graph.object_graph import FrameRef, ObjectGraphIndex

BATCHES = ("vbs-v3c", "vbs-mvk1", "vbs-mvk2", "vbs-lhe")
VERSION = 1


class NoDetections(FileNotFoundError):
    """A valid MVK1 snapshot with no detections."""


def _busy(error: sqlite3.Error) -> bool:
    # The low byte is the primary code, including for BUSY_SNAPSHOT and LOCKED_SHAREDCACHE.
    return getattr(error, "sqlite_errorcode", 0) & 0xFF in (
        sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED
    )


class TimelineGraph:
    def __init__(self, root: Path, batch: str) -> None:
        if batch not in BATCHES:
            raise ValueError("Unknown VBS batch")
        self.batch_id = batch
        self.path = root / batch / "timeline.sqlite3"
        self._watch_lock = threading.RLock()
        self._watcher: sqlite3.Connection | None = None
        self._identity: tuple[int, int] | None = None
        self._watch_epoch = 0

    def _direct_path(self) -> Path:
        path = self.path.resolve(strict=True)
        if self.path.absolute() != path or path.as_posix().startswith("//"):
            raise ValueError("Indirect chapter path")
        return path

    def close(self) -> None:
        """Release the change reader without interrupting independent snapshot readers."""
        with self._watch_lock:
            if self._watcher is not None:
                self._watcher.close()
                self._watcher = None
                self._identity = None

    def object_generation(self) -> tuple[int, int]:
        """Poll commits, including WAL reuse, without holding a read transaction."""
        with self._watch_lock:
            path = self._direct_path()
            stat = path.stat()
            identity = stat.st_dev, stat.st_ino
            try:
                if self._watcher is None or self._identity != identity:
                    self.close()
                    self._watcher = sqlite3.connect(
                        path.as_uri() + "?mode=ro",
                        uri=True,
                        timeout=0,
                        isolation_level=None,
                        check_same_thread=False,
                    )
                    self._watcher.execute("PRAGMA trusted_schema=OFF")
                    self._watcher.execute("PRAGMA query_only=ON")
                    self._identity = identity
                    # SQLite data_version is comparable only on the same connection.
                    self._watch_epoch += 1
                version = self._watcher.execute("PRAGMA data_version").fetchone()[0]
                return self._watch_epoch, version
            except sqlite3.Error as exc:
                if _busy(exc):
                    raise BlockingIOError("VBS timeline busy") from exc
                self.close()
                raise ValueError("Unreadable VBS timeline") from exc

    @contextmanager
    def connection(self) -> Iterator[sqlite3.Connection]:
        """Read one consistent generation even while the offline builder advances."""
        path = self._direct_path()
        try:
            with closing(
                sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=0.25)
            ) as conn:
                conn.row_factory = sqlite3.Row
                conn.execute("PRAGMA trusted_schema=OFF")
                conn.execute("BEGIN")
                header = conn.execute("SELECT version,batch_id FROM header").fetchall()
                if len(header) != 1 or tuple(header[0]) != (VERSION, self.batch_id):
                    raise ValueError("Incompatible timeline")
                yield conn
        except sqlite3.Error as exc:
            if _busy(exc):
                raise BlockingIOError("VBS timeline busy") from exc
            raise ValueError("Unreadable VBS timeline") from exc

    def _node(self, row: sqlite3.Row) -> dict[str, Any]:
        return dict(
            **row,
            batch_id=self.batch_id,
            id=f"t{row['topic_id']}",
            kind="topic",
            transcript=row["text"] if row["evidence_source"] == "asr" else "",
            entities=[],
        )

    def overview(self, video: str, manifest_sha256: str, frames: tuple) -> dict[str, Any] | None:
        """Hide stale summaries when the session timeline or visual model changed."""
        with self.connection() as conn:
            record = conn.execute(
                "SELECT title,description,topics FROM videos WHERE video_id=? AND manifest=? AND frames=?",
                (video, manifest_sha256, len(frames)),
            ).fetchone()
            if not record:
                return None
            chapters = conn.execute(
                "SELECT * FROM topics WHERE video_id=? ORDER BY ordinal LIMIT 25", (video,)
            ).fetchall()
        if not 1 <= len(chapters) == record["topics"] <= 24:
            raise ValueError("Incomplete chapter list")
        lookup = {(f.keyframe_ordinal, f.source_frame_idx, f.timestamp_ms) for f in frames}
        if any(
            (c["keyframe_ordinal"], c["source_frame_idx"], c["timestamp_ms"]) not in lookup
            for c in chapters
        ):
            return None
        return dict(
            title=record["title"],
            description=record["description"],
            chapters=[self._node(c) for c in chapters],
        )

    def context(self, anchors: dict[str, int]) -> tuple[list, list]:
        """Link each top result to its surrounding chapters without adding rank credit."""
        nodes, edges = [], []
        with self.connection() as conn:
            for video, ms in anchors.items():
                rows = conn.execute(
                    "SELECT * FROM topics WHERE video_id=? ORDER BY ordinal LIMIT 25", (video,)
                ).fetchall()
                center = next(
                    (i for i, r in enumerate(rows) if r["start_ms"] <= ms < r["end_ms"]), None
                )
                if center is None or len(rows) > 24:
                    continue
                prev = None
                for i in range(max(0, center - 1), min(center + 2, len(rows))):
                    node = self._node(rows[i])
                    key = f"{self.batch_id}:{node['id']}"
                    node.update(id=key, role="anchor" if i == center else "related")
                    nodes.append(node)
                    if prev is not None:
                        edges.append(dict(source=prev, target=key, relation="NEXT", weight=1.0))
                    prev = key
        return nodes, edges

    def chain(self, topic_id: int, radius: int) -> list[dict]:
        with self.connection() as conn:
            item = conn.execute(
                "SELECT video_id,ordinal FROM topics WHERE topic_id=?", (topic_id,)
            ).fetchone()
            if item is None:
                raise KeyError(topic_id)
            return [
                self._node(r)
                for r in conn.execute(
                    "SELECT * FROM topics WHERE video_id=? AND ordinal BETWEEN ? AND ? ORDER BY ordinal",
                    (item[0], item[1] - radius, item[1] + radius),
                )
            ]

    def search(self, query: str, limit: int, video_ids: list[str] | None = None) -> dict:
        """Look up indexed source excerpts and include one temporal neighbour per side."""
        words = re.findall(r"[^\W_]+", query)
        if not 1 <= len(words) <= 24:
            return {}
        expr = " AND ".join(f'"{word}"' for word in words)
        where = f"AND video_id IN ({','.join('?' for _ in video_ids)})" if video_ids else ""
        hits, nodes, edges = [], {}, {}
        with self.connection() as conn:
            rows = conn.execute(
                f"""SELECT topics.* FROM excerpts JOIN topics ON topic_id=excerpts.rowid
                WHERE excerpts MATCH ? {where} ORDER BY rank,topic_id LIMIT ?""",
                (expr, *(video_ids or []), limit),
            ).fetchall()
            for rank, row in enumerate(rows, 1):
                hit = self._node(row)
                hits.append(dict(**hit, rank=rank, score=1 / rank))
                nodes[hit["id"]] = dict(**hit, role="match")
                for neighbour in conn.execute(
                    "SELECT * FROM topics WHERE video_id=? AND ordinal IN (?,?)",
                    (row["video_id"], row["ordinal"] - 1, row["ordinal"] + 1),
                ):
                    node = self._node(neighbour)
                    nodes.setdefault(node["id"], dict(**node, role="related"))
                    left, right = (
                        (node, hit) if neighbour["ordinal"] < row["ordinal"] else (hit, node)
                    )
                    edges[left["id"]] = dict(
                        source=left["id"], target=right["id"], relation="NEXT", weight=1.0
                    )
        return dict(
            matches=hits,
            nodes=list(nodes.values()),
            edges=list(edges.values()),
            subgraph_size=len(nodes),
        )

    def objects(self) -> ObjectGraphIndex:
        """Only verified frames with boxes enter the MVK1 relation matcher."""
        labels, frames, detections = {}, [], array("d")
        with self.connection() as conn:
            for row in conn.execute("SELECT * FROM detections ORDER BY video_id,keyframe_ordinal"):
                frame = FrameRef(row[0], row[1], row[2])
                if not frames or frames[-1] != frame:
                    frames.append(frame)
                label = labels.setdefault(row[3], len(labels))
                detections.extend((len(frames) - 1, label, *row[4:]))
                # Seven doubles per row. The pinned release has 172,619 detections.
                if len(detections) > 7 * 200_000:
                    raise ValueError("Oversized MVK1 detector cache")
        if not detections:
            raise NoDetections("No indexed MVK1 detections")
        data = np.frombuffer(detections, dtype=np.float64).reshape(-1, 7)
        return ObjectGraphIndex(
            self.batch_id, list(labels), frames, data[:, 0], data[:, 1], data[:, 2], data[:, 3:]
        )
