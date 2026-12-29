"""Rank already-qualified VBS evidence by its similarity to one scene description."""

from __future__ import annotations

from typing import Any

import numpy as np

from src.embedding.text_chunks import normalized_mean
from src.ingest.frame_identity import candidate_identity, image_identity
from src.retrieval.batch_scope import VBS_BATCHES
from src.search_timing import timed


class ClueRankUnavailable(RuntimeError):
    """The complete evidence set cannot be ranked safely by visual similarity."""


def _identity(row: dict, batch: str) -> tuple[str, int, int, int]:
    actual, video, index = image_identity(row)
    ordinal, timestamp = row["keyframe_ordinal"], row["timestamp_ms"]
    if (
        actual != batch
        or not video.strip()
        or type(ordinal) is not int
        or ordinal < 1
        or type(timestamp) is not int
        or timestamp < 0
    ):
        raise ValueError("Invalid evidence frame")
    return video, index, ordinal, timestamp


def _matrix(values: Any, count: int) -> np.ndarray:
    matrix = np.asarray(values)
    if (
        matrix.ndim != 2
        or matrix.shape[0] != count
        or not matrix.shape[1]
        or matrix.dtype.kind not in "fiu"
    ):
        raise ValueError("Incompatible visual embeddings")
    matrix = matrix.astype(np.float64, copy=False)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or (norms <= 0).any():
        raise ValueError("Unusable visual embeddings")
    return matrix / norms


def _vectors(store: Any, batch: str, frames: list[dict], keys: list[tuple[str, int]]) -> np.ndarray:
    retrieve = getattr(store, "retrieve_frame_vectors_by_id", None)
    if callable(retrieve):
        ids = [candidate_identity(row) for row in frames]
        points = retrieve(ids, batch_id=batch)
        for frame, key, point in zip(frames, ids, points, strict=True):
            if point["id"] != key or _identity(point["payload"], batch) != _identity(frame, batch):
                raise ValueError("Stale evidence vector")
        vectors = [p["vector"] for p in points]
    else:
        vectors = store.vectors_for_frames(keys, batch_id=batch)
    matrix = _matrix(vectors, len(frames))
    if matrix.shape[1] != getattr(store, "vector_size", matrix.shape[1]):
        raise ValueError("Unexpected visual vector size")
    return matrix


def _query(encoder: Any, text: str) -> np.ndarray:
    if getattr(encoder, "vbs_query_enabled", False) is True:
        ((vectors, diagnostics),) = encoder.encode_query_variants((text,))
    elif callable(getattr(encoder, "encode_text_with_diagnostics", None)):
        vectors, diagnostics = encoder.encode_text_with_diagnostics(text)
    else:
        vectors, diagnostics = encoder.encode_text(text), None
    if getattr(diagnostics, "dropped_tokens", 0):
        raise ValueError("Scene description was truncated")
    rows = np.asarray(vectors)
    if rows.ndim == 1:
        rows = rows[None, :]
    rows = _matrix(rows, len(rows))
    return normalized_mean(rows) if len(rows) > 1 else rows[0]


def _rank(frames: list[dict], matrix: np.ndarray, query: np.ndarray) -> list[dict]:
    scores = np.clip(matrix @ query, -1.0, 1.0)
    if not np.isfinite(scores).all():
        raise ValueError("Invalid scene scores")
    for frame, score in zip(frames, scores, strict=True):
        frame["scene_score"] = float(score)
    return sorted(frames, key=lambda frame: -frame["scene_score"])


def rank_clues(context: Any, batch: str, frames: list[dict], scene: str) -> list[dict]:
    """Score only the first 100 evidence matches. Reject incomplete scores as a group.

    The caller verifies repository readiness and text evidence. A blank scene preserves
    the evidence order without touching the visual model or vector store.
    """
    try:
        text = scene.strip()
        rows = [dict(frame) for frame in (frames[:100] if text else frames)]
        if batch not in VBS_BATCHES:
            raise ValueError("Unsupported batch")
        keys = [_identity(row, batch)[:2] for row in rows]
        if len(set(keys)) != len(keys):
            raise ValueError("Duplicate evidence frame")
        if not rows or not text:
            return rows

        (channel,) = (c for c in context.pipeline.dense_channels if c.name == "visual")
        encoder = channel.encoder
        if not getattr(encoder, "local_files_only", True):
            raise ValueError("Expected a local visual model")
        matrix = timed("qdrant", _vectors, channel.store, batch, rows, keys)
        release = getattr(
            getattr(context, "gpu_coordinator", None), "release_vlm_for_retrieval", None
        )
        if callable(release):
            release(batch)
        query = timed("encode", _query, encoder, text)
        return timed("fusion", _rank, rows, matrix, query)
    except Exception:
        # Backend failures may include query text, model paths or raw transport details.
        raise ClueRankUnavailable("Visual ranking is unavailable for these frames") from None
