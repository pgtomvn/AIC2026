"""Pack exact V3C trajectories in independently reusable, receipt-bound pages."""

from __future__ import annotations

import hashlib
import itertools
import json
import re
import shutil
import sqlite3
import threading
from bisect import bisect_right
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING

import numpy as np

from src.indexing.vector_receipt import mapping_fingerprint
from src.retrieval.trake_snapshot import TRAKETrajectorySnapshotStore

if TYPE_CHECKING:
    from src.retrieval.trake_trajectory_cache import _BatchTrajectories

_BATCH = "vbs-v3c"


class PagedVectors:
    """Expose only contiguous row ranges used by Stage A and exact per-video alignment."""

    SCORE_BUDGET_BYTES = 64 << 20

    def __init__(self, pages: list[np.ndarray]) -> None:
        self._pages = pages
        self._offsets = list(itertools.accumulate(map(len, pages), initial=0))
        self.shape = (self._offsets[-1], pages[0].shape[1])
        self.nbytes = sum(p.nbytes for p in pages)
        self._score_lock = threading.Lock()
        self._last_scores: tuple[bytes, np.ndarray] | None = None
        self._reverse_scan = False

    def score_frames(self, queries: np.ndarray) -> np.ndarray | None:
        """Score one immutable revision once across span edits, or request block fallback."""
        size = len(queries) * self.shape[0] * np.dtype(np.float32).itemsize
        if size > self.SCORE_BUDGET_BYTES or queries.dtype != np.float32:
            return None
        if queries.ndim != 2 or queries.shape[1] != self.shape[1]:
            raise ValueError("unexpected trajectory query dimensions")
        # Fixed width and dtype make the bytes identify every ordered variant.
        # Never retain rankings, lexical eligibility, or a prior alignment.
        key = queries.tobytes()
        with self._score_lock:
            if self._last_scores is not None and self._last_scores[0] == key:
                return self._last_scores[1]
            self._last_scores = None
            scores = np.empty((len(queries), self.shape[0]), dtype=np.float32)

            def score_page(index: int) -> None:
                # A fixed number of videos may straddle two mapped files and copy
                # tens of MiB. Read each physical page directly instead.
                first, page = self._offsets[index], self._pages[index]
                np.matmul(queries, page.T, out=scores[:, first : first + len(page)])

            # Overlap mapped reads with BLAS. Each worker owns disjoint columns.
            # Start the next miss at the end most likely still resident in RAM.
            order = range(len(self._pages))
            with ThreadPoolExecutor(max_workers=2) as pool:
                list(pool.map(score_page, order[::-1] if self._reverse_scan else order))
            self._reverse_scan = not self._reverse_scan
            scores.setflags(write=False)
            self._last_scores = (key, scores)
            return scores

    def __getitem__(self, key: slice) -> np.ndarray:
        start, stop, step = key.indices(self.shape[0])
        if step != 1:
            raise ValueError("trajectory ranges must be contiguous")
        if stop <= start:
            return self._pages[0][:0]
        parts = []
        i = bisect_right(self._offsets, start) - 1
        while start < stop:
            end = min(stop, self._offsets[i + 1])
            parts.append(self._pages[i][start - self._offsets[i] : end - self._offsets[i]])
            start = end
            i += 1
        result = parts[0] if len(parts) == 1 else np.concatenate(parts)
        result.setflags(write=False)
        return result


@dataclass(frozen=True)
class V3CSource:
    """Use only active video matrices covered by the writer's exact receipts."""

    ledger: Path
    folder: Path
    collection: str
    prefix: str

    def _inventory(self) -> list[tuple[str, str]]:
        with closing(sqlite3.connect(self.ledger.as_uri() + "?mode=ro", uri=True)) as db:
            rows = db.execute(
                """SELECT v.video_id,s.fingerprint FROM videos v LEFT JOIN stages s
                ON v.batch_id=s.batch_id AND v.video_id=s.video_id
                AND s.stage_name='qdrant_vectors' AND s.state='completed'
                WHERE v.batch_id=? AND v.active=1 ORDER BY v.video_id""",
                (_BATCH,),
            ).fetchall()
        if not rows or any(
            not re.fullmatch("[0-9]{5}", v) or not fp or not fp.startswith(self.prefix)
            for v, fp in rows
        ):
            raise ValueError("invalid or missing V3C receipt")
        return rows

    def _pack(
        self, chunk: list[tuple[str, str]], snapshots: TRAKETrajectorySnapshotStore, key: str
    ) -> None:
        from src.retrieval.trake_trajectory_cache import TRAKETrajectoryCache

        size = snapshots.vector_size
        offsets = [0]
        matrices, indices, times, shots = [], [], [], []
        for video, receipt in chunk:
            path = self.folder / video
            if (
                path.with_suffix(".json").stat().st_size > 32 << 20
                or path.with_suffix(".npy").stat().st_size > 32 << 20
            ):
                raise ValueError("oversized V3C mapping")
            doc = json.loads(path.with_suffix(".json").read_bytes())
            matrix = np.load(path.with_suffix(".npy"), allow_pickle=False)
            frames = doc["frames"]
            if (
                doc["batch_id"] != _BATCH
                or doc["video_id"] != video
                or doc["model_fingerprint"] != self.folder.name
                or not frames
                or matrix.dtype != np.float16
                or matrix.shape != (len(frames), size)
                or mapping_fingerprint(doc, matrix, self.collection, self.prefix) != receipt
            ):
                raise ValueError("V3C matrix differs from its vector receipt")
            vectors = matrix.astype(np.float32)
            norms = np.linalg.norm(vectors, axis=1)
            if not np.all(np.isfinite(norms) & (norms > 0)):
                raise ValueError("invalid V3C vector")
            vectors /= norms[:, None]
            matrices.append(vectors)
            last_idx = last_time = -1
            for frame in frames:
                idx, ms = frame["source_frame_idx"], frame["timestamp_ms"]
                if (
                    frame["batch_id"] != _BATCH
                    or frame["video_id"] != video
                    or not (idx > last_idx and ms > last_time)
                ):
                    raise ValueError("V3C coordinates must increase within a video")
                indices.append(idx)
                times.append(ms)
                shots.append(TRAKETrajectoryCache._shot_code(frame.get("shot_id"), idx))
                last_idx, last_time = idx, ms
            offsets.append(len(indices))
        if shutil.disk_usage(snapshots.root).free < (5 << 30) + len(indices) * (size * 4 + 24) + (
            1 << 20
        ):
            raise OSError("insufficient trajectory cache space")
        snapshots.publish(
            batch_id=_BATCH,
            fingerprint=key,
            video_ids=tuple(v for v, _ in chunk),
            source_point_count=len(indices),
            video_offsets=np.array(offsets),
            vectors=np.concatenate(matrices),
            source_frame_indices=np.array(indices),
            timestamps_ms=np.array(times),
            shot_codes=np.array(shots),
        )

    def load(
        self,
        snapshots: TRAKETrajectorySnapshotStore,
        fingerprint: str,
        point_count: int,
    ) -> tuple[_BatchTrajectories, str]:
        """Rebuild changed ID ranges only, then publish all ranges as one immutable view."""
        from src.retrieval.trake_trajectory_cache import _BatchTrajectories

        rows = self._inventory()
        pages = []
        slices = {}
        count = 0
        source = "disk"
        with snapshots.build_lock(_BATCH):
            for _, group in itertools.groupby(rows, key=lambda r: int(r[0]) // 64):
                chunk = list(group)
                identity = ["local-v3c-v1", self.folder.name, snapshots.cache_version, chunk]
                key = hashlib.sha256(json.dumps(identity).encode()).hexdigest()
                page = snapshots.load(_BATCH, key).snapshot
                if page is None:
                    self._pack(chunk, snapshots, key)
                    source = "local_embeddings"
                    page = snapshots.load(_BATCH, key).snapshot
                if page is None or page.video_ids != tuple(v for v, _ in chunk):
                    raise ValueError("invalid V3C trajectory page")
                for i, video in enumerate(page.video_ids):
                    slices[video] = slice(
                        count + int(page.video_offsets[i]), count + int(page.video_offsets[i + 1])
                    )
                count += len(page.vectors)
                pages.append(page)
        if count != point_count or rows != self._inventory():
            raise ValueError("V3C changed during trajectory warm-up")

        def join(name: str) -> np.ndarray:
            result = np.concatenate([getattr(page, name) for page in pages])
            result.setflags(write=False)
            return result

        return _BatchTrajectories(
            batch_id=_BATCH,
            fingerprint=fingerprint,
            vectors=PagedVectors([p.vectors for p in pages]),
            source_frame_indices=join("source_frame_indices"),
            timestamps_ms=join("timestamps_ms"),
            shot_codes=join("shot_codes"),
            video_slices=MappingProxyType(slices),
            source_point_count=count,
        ), source
