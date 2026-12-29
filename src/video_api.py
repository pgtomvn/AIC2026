"""Session-scoped local video browsing and evidence selection for Visual Q&A."""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import time
from collections import Counter
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, ConfigDict, Field

from src import PROJECT_ROOT
from src.contracts import FrameRecord, QACandidateFrame
from src.graph.vbs_timeline import BATCHES as VBS_BATCHES
from src.graph.vbs_timeline import TimelineGraph
from src.ingest.b02_presentation import present_ordinal_frame
from src.ingest.frame_identity import candidate_identity
from src.retrieval.video_evidence import (
    VideoVectors,
    available_vectors,
    rank_video,
    select_evidence,
)

BatchValidator = Callable[[Any, tuple[str, ...]], tuple[str, ...]]
_PREFIX = "/v1/qa/search/{search_id}/video"


class EvidenceRequest(BaseModel):
    """No batch, path, image, or model inputs can be supplied by the browser."""

    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)
    candidate_id: str = Field(min_length=1, max_length=384)
    snapshot_id: str = Field(min_length=1, max_length=64)
    question: str = Field(min_length=1, max_length=2048)
    alternate: str | None = Field(default=None, max_length=2048)
    budget: Literal[6, 10, 16] = 10


@dataclass(frozen=True)
class ScopedVideo:
    batch_id: str
    video_id: str
    frames: tuple[FrameRecord, ...]
    anchor_index: int
    snapshot_id: str
    vectors: VideoVectors | None


def _error(status: int, code: str) -> HTTPException:
    return HTTPException(status_code=status, detail={"code": code})


def scoped_video(
    context: Any,
    search_id: str,
    candidate_id: str,
    validate_batches: BatchValidator,
) -> ScopedVideo:
    """Resolve exactly one frozen session candidate against the current canonical timeline."""
    pipeline = getattr(context, "qa_pipeline", None)
    repo = getattr(context, "artifact_repository", None)
    if pipeline is None or repo is None:
        raise _error(503, "qa_video_unavailable")
    try:
        state = pipeline.get_search(search_id)
        if not state or state.get("session_id", search_id) != search_id:
            raise _error(404, "qa_search_missing")
        if state.get("state_version") != 3:
            raise _error(409, "legacy_qa_session_read_only")
        raw = next(
            (
                row
                for row in state.get("session_candidates", ())
                if isinstance(row, Mapping) and row.get("candidate_id") == candidate_id
            ),
            None,
        )
        if not raw:
            raise _error(404, "qa_candidate_outside_session")
        candidate = QACandidateFrame.from_dict(raw)
        batch, video = candidate.batch_id, candidate.video_id
        selected = getattr(context, "selected_batch_id", batch)
        active = getattr(getattr(context, "ledger", None), "is_batch_active", None)
        if (
            batch not in getattr(context, "default_search_batches", (selected,))
            or validate_batches(context, (batch,)) != (batch,)
            or (callable(active) and not active(batch))
            or not all(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", x) for x in (batch, video))
        ):
            raise _error(404, "qa_video_unavailable")
        source = repo.iter_ordinal_frames if batch == "aic26-b2" else repo.iter_frames
        frames = tuple(source(batch_id=batch, video_id=video))
        ids = [candidate_identity(f) for f in frames]
        if (
            candidate_id not in ids
            or len(ids) != len(set(ids))
            or any(f.batch_id != batch or f.video_id != video for f in frames)
        ):
            raise _error(409, "qa_video_changed")
        index = ids.index(candidate_id)
        anchor = frames[index]
        if (
            anchor.source_frame_idx != candidate.source_frame_idx
            or anchor.timestamp_ms != candidate.timestamp_ms
            or anchor.shot_id != candidate.shot_id
        ):
            raise _error(409, "qa_video_changed")
        vectors = available_vectors(context, batch, video)
        digest = hashlib.sha256(json.dumps([search_id, candidate_id, str(vectors)]).encode())
        for frame in frames:
            digest.update(json.dumps(frame.to_dict(), sort_keys=True).encode())
        return ScopedVideo(batch, video, frames, index, digest.hexdigest(), vectors)
    except (TypeError, ValueError, KeyError):
        raise _error(409, "qa_video_changed") from None
    except (AttributeError, OSError, RuntimeError, sqlite3.Error):
        raise _error(503, "qa_video_unavailable") from None


def _available(context: Any, frame: FrameRecord) -> bool:
    resolver = getattr(context, "qa_image_resolver", None)
    if resolver is None:
        return False
    try:
        probe = getattr(resolver, "probe", None) or resolver.resolve
        return probe(frame) is not None
    except (TypeError, ValueError, OSError, KeyError, RuntimeError):
        return False


def _rows(
    context: Any, scope: ScopedVideo, indices: list[int], available: set[int]
) -> list[dict[str, Any]]:
    """Resolve overlapping ASR once for this response without leaking source URIs."""
    get_text = getattr(context.artifact_repository, "iter_text_segments", None)
    try:
        segments = (
            [
                s
                for s in get_text(
                    batch_id=scope.batch_id,
                    video_id=scope.video_id,
                    kind="asr",
                    index_ready_only=True,
                )
                if s.batch_id == scope.batch_id and s.video_id == scope.video_id and s.kind == "asr"
            ]
            if callable(get_text)
            else None
        )
    except (OSError, ValueError, RuntimeError, sqlite3.Error):
        segments = None
    result = []
    for i in indices:
        frame = scope.frames[i]
        ms = frame.timestamp_ms
        asr = (
            ""
            if segments is None
            else " ".join(
                s.text_nfc
                for s in segments
                if s.start_ms <= ms < s.end_ms or s.start_ms == ms == s.end_ms
            )
        )
        attrs = {
            "batch_id": frame.batch_id,
            "video_id": frame.video_id,
            "source_frame_idx": frame.source_frame_idx,
            "keyframe_ordinal": frame.keyframe_ordinal,
            "timestamp_ms": ms,
            "index": i,
            "available": i in available,
            "asr": asr[:2000],
            "asr_unavailable": segments is None,
            "thumbnail_url": f"/v1/frames/{frame.batch_id}/{frame.video_id}/{frame.source_frame_idx}/image",
        }
        if frame.batch_id == "aic26-b2":
            attrs.update(present_ordinal_frame(frame))
        result.append(attrs)
    return result


def _info(scope: ScopedVideo) -> dict[str, Any]:
    return {
        "batch_id": scope.batch_id,
        "video_id": scope.video_id,
        "snapshot_id": scope.snapshot_id,
        "anchor_index": scope.anchor_index,
        "total": len(scope.frames),
        "first_ms": scope.frames[0].timestamp_ms,
        "last_ms": scope.frames[-1].timestamp_ms,
        "search_supported": scope.vectors is not None,
    }


def _chapter_summary(context: Any, scope: ScopedVideo) -> dict[str, Any] | None:
    """A missing or stale optional graph must never block chronological browsing."""
    if scope.batch_id not in VBS_BATCHES or scope.vectors is None:
        return None
    settings = getattr(context, "config", {}).get("graph", {})
    if not settings.get("enabled", True):
        return None
    try:
        root = PROJECT_ROOT / Path(settings.get("root", "data/graphs"))
        graph = TimelineGraph(root, scope.batch_id)
        return graph.overview(scope.video_id, scope.vectors.manifest_sha256, scope.frames)
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _overview(context: Any, scope: ScopedVideo) -> dict[str, Any]:
    """Pick short, attributable speech excerpts and representative saved frames."""
    get_text = getattr(context.artifact_repository, "iter_text_segments", None)
    cues: list[tuple[int, str]] = []
    seen: set[str] = set()
    if callable(get_text):
        try:
            for row in get_text(
                batch_id=scope.batch_id, video_id=scope.video_id, kind="asr", index_ready_only=True
            ):
                if (row.batch_id, row.video_id, row.kind) != (scope.batch_id, scope.video_id, "asr"):
                    continue
                text = " ".join(row.text_nfc.split())
                if not text or text.casefold() in seen or row.start_ms < 0:
                    continue
                seen.add(text.casefold())
                cues.append((row.start_ms, text[:177] + "…" if len(text) > 180 else text))
        except (OSError, ValueError, RuntimeError, sqlite3.Error):
            cues.clear()
    cues.sort()
    words = [set(re.findall(r"[^\W\d_]{4,}", text.casefold())) for _, text in cues]
    counts = Counter(term for terms in words for term in terms)
    # Prefer words recurring in several lines over filler common to almost every cue.
    scores = [
        sum(1 + min(4, counts[w]) for w in terms if counts[w] * 2 <= len(cues))
        / max(1, len(terms)) ** 0.5
        for terms in words
    ]
    highlights = []
    for i in range(min(3, len(cues))):
        k = min(3, len(cues))
        start = i * len(cues) // k
        stop = (i + 1) * len(cues) // k
        j = max(range(start, stop), key=lambda idx: scores[idx])
        highlights.append({"start_ms": cues[j][0], "text": cues[j][1]})
    frames = scope.frames
    positions = sorted({0, len(frames) // 2, len(frames) - 1})
    summary = _chapter_summary(context, scope)
    if summary:
        chapters = summary["chapters"]
        index = {f.keyframe_ordinal: i for i, f in enumerate(frames)}
        positions = [index[chapters[i]["keyframe_ordinal"]]
                     for i in sorted({0, len(chapters) // 2, len(chapters) - 1})]
    visible = [i for i in positions if _available(context, frames[i])]
    return {
        "video_id": scope.video_id,
        "batch_id": scope.batch_id,
        "total": len(frames),
        "highlights": highlights,
        **({"summary": summary} if summary else {}),
        "samples": [
            {
                "video_id": scope.video_id,
                "batch_id": scope.batch_id,
                "source_frame_idx": frames[i].source_frame_idx,
                "keyframe_ordinal": frames[i].keyframe_ordinal,
                "timestamp_ms": frames[i].timestamp_ms,
            }
            for i in visible
        ],
    }


def register_video_routes(
    app: FastAPI,
    context: Any,
    *,
    validate_batches: BatchValidator,
    can_transfer: Callable[[str, str], bool] | None = None,
    search_enabled: bool = True,
) -> None:
    """Register read-only video routes without touching models or storage."""

    @app.get(_PREFIX + "/overview")
    def video_overview(
        search_id: str,
        candidate_id: str = Query(min_length=1, max_length=384),
    ) -> dict[str, Any]:
        return _overview(context, scoped_video(context, search_id, candidate_id, validate_batches))

    @app.get(_PREFIX + "/frames")
    def video_frames(
        search_id: str,
        candidate_id: str = Query(min_length=1, max_length=384),
        offset: int | None = Query(default=None, ge=0),
        limit: int = Query(default=24, ge=1, le=64),
        at_ms: int | None = Query(default=None, ge=0),
        snapshot_id: str | None = Query(default=None, max_length=64),
    ) -> dict[str, Any]:
        if offset is not None and at_ms is not None:
            raise _error(422, "qa_video_ambiguous_offset")
        scope = scoped_video(context, search_id, candidate_id, validate_batches)
        if snapshot_id is not None and snapshot_id != scope.snapshot_id:
            raise _error(409, "qa_video_changed")
        frames = scope.frames
        nearest = scope.anchor_index
        if at_ms is not None:
            nearest = min(
                range(len(frames)),
                key=lambda i: (abs(frames[i].timestamp_ms - at_ms), frames[i].timestamp_ms, i),
            )
        if offset is None:
            offset = nearest // limit * limit
        if offset >= len(frames):
            raise _error(422, "qa_video_invalid_offset")
        end = min(offset + limit, len(frames))
        indices = list(range(offset, end))
        available = {i for i in indices if _available(context, frames[i])}
        ms = frames[nearest].timestamp_ms
        return {
            **_info(scope),
            "search_supported": search_enabled and scope.vectors is not None,
            "offset": offset,
            "limit": limit,
            "next_offset": end if end < len(frames) else None,
            "nearest_index": nearest,
            "nearest_ms": ms,
            "delta_ms": ms - at_ms if at_ms is not None else 0,
            "transfer_enabled": bool(can_transfer and can_transfer(scope.batch_id, scope.video_id)),
            "frames": _rows(context, scope, indices, available),
        }

    if not search_enabled:
        return

    @app.post(_PREFIX + "/evidence")
    def video_evidence(search_id: str, payload: EvidenceRequest) -> dict[str, Any]:
        start = time.perf_counter()
        scope = scoped_video(context, search_id, payload.candidate_id, validate_batches)
        if payload.snapshot_id != scope.snapshot_id:
            raise _error(409, "qa_video_changed")
        if scope.vectors is None:
            raise _error(503, "qa_video_vectors_unavailable")
        available = {i for i, frame in enumerate(scope.frames) if _available(context, frame)}
        if scope.anchor_index not in available:
            raise _error(409, "qa_video_anchor_unavailable")
        questions = [payload.question]
        if payload.alternate and payload.alternate != payload.question:
            questions.append(payload.alternate)
        try:
            ranked, inspected = rank_video(
                context, scope.vectors, scope.frames, scope.anchor_index, available, questions
            )
        except (
            ValueError,
            TypeError,
            AttributeError,
            KeyError,
            OSError,
            EOFError,
            RuntimeError,
            sqlite3.Error,
        ):
            raise _error(503, "qa_video_search_unavailable") from None
        selected = select_evidence(
            scope.frames, scope.anchor_index, ranked, available, payload.budget
        )
        rows = _rows(context, scope, list(dict.fromkeys(ranked[:50] + selected)), available)
        by_index = {row["index"]: row for row in rows}
        return {
            **_info(scope),
            "inspected": inspected,
            "viewable": len(available),
            "ranked": [by_index[i] for i in ranked[:50]],
            "selected": [by_index[i] for i in selected],
            "elapsed_ms": round((time.perf_counter() - start) * 1000, 2),
        }
