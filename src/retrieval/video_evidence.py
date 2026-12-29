"""Exact, local visual retrieval over canonical frames from a single video."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from src import PROJECT_ROOT
from src.contracts import FrameRecord
from src.ingest.frame_identity import image_identity
from src.ingest.vbs_state import vbs_embedding_root


@dataclass(frozen=True)
class VideoVectors:
    """A pair of existing files produced by build_embeddings for one visual encoder."""

    manifest: Path
    matrix: Path
    fingerprint: str
    dimension: int
    manifest_sha256: str
    revision: tuple[tuple[int, int], ...]


def available_vectors(context: Any, batch: str, video: str) -> VideoVectors | None:
    """Probe files only. Missing model assets never prevent chronological browsing."""
    encoder = visual_encoder(context)
    fingerprint = getattr(encoder, "fingerprint", None)
    if not fingerprint or not getattr(encoder, "local_files_only", True):
        return None
    if not all(
        re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", s) for s in (batch, video, fingerprint)
    ):
        return None
    cfg = context.config
    if batch.startswith("vbs-"):
        root = vbs_embedding_root(cfg)
    else:
        root = PROJECT_ROOT / cfg.get("data", {}).get("embeddings", "data/embeddings")
    folder = root / batch / fingerprint
    try:
        meta, matrix = ((folder / f"{video}.{ext}").resolve() for ext in ("json", "npy"))
        if any(root.resolve() not in f.parents or not f.is_file() for f in (meta, matrix)):
            return None
        revision = tuple((s.st_size, s.st_mtime_ns) for s in (meta.stat(), matrix.stat()))
        manifest_sha256 = hashlib.sha256(meta.read_bytes()).hexdigest()
    except (OSError, RuntimeError):
        return None
    dim = cfg.get("models", {}).get("visual", {}).get("embedding_dim", 768)
    return VideoVectors(meta, matrix, fingerprint, int(dim), manifest_sha256, revision)


def visual_encoder(context: Any) -> Any:
    """Reuse the active visual encoder without creating a second model."""
    channels = getattr(getattr(context, "pipeline", None), "dense_channels", ())
    return next((c.encoder for c in channels if c.name == "visual"), None)


def rank_video(
    context: Any,
    vectors: VideoVectors,
    frames: Sequence[FrameRecord],
    anchor_index: int,
    available: set[int],
    questions: list[str],
) -> tuple[list[int], int]:
    """Rank the original question first, optionally interleaving a second phrasing."""
    anchor = frames[anchor_index]
    payload = vectors.manifest.read_bytes()
    if hashlib.sha256(payload).hexdigest() != vectors.manifest_sha256:
        raise ValueError("Matrix manifest changed during ranking")
    data = json.loads(payload)
    if (
        data["batch_id"] != anchor.batch_id
        or data["video_id"] != anchor.video_id
        or data["model_fingerprint"] != vectors.fingerprint
        or data["vector_dimension"] != vectors.dimension
        or not data["frames"]
    ):
        raise ValueError("Incompatible matrix manifest")
    positions = {image_identity(frame): i for i, frame in enumerate(frames)}
    aligned = {}
    for row, record in enumerate(data["frames"]):
        frame = FrameRecord.from_dict(record)
        i = positions.get(image_identity(frame))
        if i is None or frames[i] != frame or i in aligned:
            raise ValueError("Stale or duplicate matrix row")
        aligned[i] = row

    repository = context.artifact_repository
    iterator = (
        repository.iter_ordinal_frames if anchor.batch_id == "aic26-b2" else repository.iter_frames
    )
    ready = {
        image_identity(frame)
        for frame in iterator(
            batch_id=anchor.batch_id, video_id=anchor.video_id, index_ready_only=True
        )
    }
    usable = sorted(i for i in available if i in aligned and image_identity(frames[i]) in ready)
    candidates = [i for i in usable if i != anchor_index]
    if not candidates:
        raise ValueError("No other ready vectors for this video")
    raw = np.load(vectors.matrix, allow_pickle=False, mmap_mode="r")
    if raw.shape != (len(aligned), vectors.dimension) or raw.dtype.kind != "f":
        raise ValueError("Matrix shape or type mismatch")
    matrix = _unit(raw[[aligned[i] for i in candidates]])

    encoder = visual_encoder(context)
    release = getattr(getattr(context, "gpu_coordinator", None), "release_vlm_for_retrieval", None)
    if callable(release):
        release(anchor.batch_id)
    queries = _unit(encoder.encode_text(questions))
    if queries.shape != (len(questions), vectors.dimension):
        raise ValueError("Wrong text embedding shape")
    if vectors != available_vectors(context, anchor.batch_id, anchor.video_id):
        raise ValueError("Matrix changed during ranking")
    scores = queries @ matrix.T
    ranks = np.argsort(-scores, axis=1, kind="stable")
    return list(dict.fromkeys(candidates[i] for i in ranks.T.flat)), len(usable)


def _unit(values: np.ndarray) -> np.ndarray:
    matrix = np.asarray(values, dtype=np.float32)
    if matrix.ndim != 2:
        raise ValueError("Expected a matrix")
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or np.any(norms <= 0):
        raise ValueError("Invalid visual vectors")
    return matrix / norms


def select_evidence(
    frames: Sequence[FrameRecord],
    anchor: int,
    ranked: Sequence[int],
    available: set[int],
    budget: int,
) -> list[int]:
    """Protect two distinct centers, then add real neighboring shots within 12 seconds."""

    def near(i: int, j: int) -> bool:
        return abs(frames[i].timestamp_ms - frames[j].timestamp_ms) <= 12_000

    centers: list[int] = []
    seen: set[int] = set()
    for i in ranked:
        if not any(j in seen and near(i, j) for j in (i - 1, i + 1)):
            centers.append(i)
            seen.add(i)

    chosen = {anchor, *centers[:2]}
    for i in centers:
        if len(chosen) >= budget:
            break
        chosen.add(i)
        for j in (i - 1, i + 1):
            if (
                len(chosen) < budget
                and j in available
                and near(i, j)
                and abs(frames[i].keyframe_ordinal - frames[j].keyframe_ordinal) == 1
            ):
                chosen.add(j)
    for i in ranked:
        if len(chosen) >= budget:
            break
        chosen.add(i)
    return sorted(chosen)
