"""Explicit English text lookups over optional, frame-aligned VBS indexes."""

from __future__ import annotations

import math
import re
import sqlite3
from collections.abc import Callable
from itertools import zip_longest
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ConfigDict, Field, field_validator

from src import PROJECT_ROOT
from src.ingest.artifacts import ArtifactRepositoryError
from src.retrieval import clue_rank, frame_captions, mvk_captions, spoken_phrase, v3c_ocr
from src.retrieval.batch_scope import VBS_BATCHES
from src.search_timing import timed

_ROOT = PROJECT_ROOT / "data" / "state" / "frame-text"
_SOURCES = {
    "caption": ("vbs-mvk1", "mvk1.sqlite3", mvk_captions),
    "ocr": ("vbs-v3c", "v3c.sqlite3", v3c_ocr),
}


class _Scope(BaseModel):
    """The caller selects a collection, never a file or an SQL expression."""

    model_config = ConfigDict(extra="forbid")
    query_id: str = Field(default_factory=lambda: f"text-{uuid4().hex}", max_length=128)
    batch_filters: list[str] = Field(default_factory=list, max_length=4)
    top_k: int = Field(default=50, ge=1, le=100, strict=True)


class FrameTextRequest(_Scope):
    """Original single-source keyword API."""

    source: Literal["ocr", "caption"]
    query: str = Field(min_length=1, max_length=512)

    @field_validator("query")
    @classmethod
    def keywords(cls, value: str) -> str:
        words = set(re.findall("[a-z0-9]+", value.lower()))
        if (
            not 1 <= len(words) <= 12
            or ">>" in value
            or any(c.isalnum() and not c.isascii() for c in value)
        ):
            raise ValueError("Use 1 to 12 English keywords")
        return value.strip()


class ClueRequest(_Scope):
    """Mandatory phrases and an optional visual preference parsed by the browser."""

    scene: str = Field(default="", max_length=16386)
    ocr: tuple[str, ...] = Field(default=(), max_length=4)
    asr: tuple[str, ...] = Field(default=(), max_length=4)
    caption: tuple[str, ...] = Field(default=(), max_length=4)

    @field_validator("ocr", "asr", "caption")
    @classmethod
    def phrases(cls, values: tuple[str, ...]) -> tuple[str, ...]:
        if not values:
            return ()
        joined = " ".join(values)
        if len(joined) > 512 or any(not re.search("[A-Za-z0-9]", value) for value in values):
            raise ValueError("Expected nonempty English phrases up to 512 characters")
        FrameTextRequest.keywords(joined)
        return tuple(value.strip() for value in values)

    @field_validator("scene")
    @classmethod
    def single_scene(cls, value: str) -> str:
        if ">>" in value:
            raise ValueError("Use a single scene with phrase filters")
        return value.strip()


def _speech_frames(context: Any, phrases: tuple[str, ...]) -> list[dict]:
    frames = {}
    for cue in timed("lexical", spoken_phrase.search_spoken, context, phrases, limit=100):
        key = (cue["video_id"], cue["source_frame_idx"])
        if key in frames:
            continue
        rank = len(frames) + 1
        frames[key] = {
            **cue,
            "speech": {k: cue[k] for k in ("text", "start_ms", "end_ms")},
            "channel_ranks": {"asr": rank},
            "fused_score": 1 / rank,
        }
    return list(frames.values())


def install_frame_text_route(
    router: APIRouter,
    context: Any,
    *,
    validate_batches: Callable,
    public_hits: Callable,
    require_search: Callable | None = None,
) -> None:
    """Install both routes without inspecting a database on startup."""

    def check_scope(request: _Scope, batch: str | None) -> tuple[str, ...]:
        try:
            scope = validate_batches(context, tuple(request.batch_filters))
        except (TypeError, ValueError):
            raise HTTPException(status_code=422, detail="search_batch_invalid") from None
        if not scope or (batch and batch not in scope) or any(b not in VBS_BATCHES for b in scope):
            raise HTTPException(status_code=422, detail="frame_text_wrong_collection")
        return tuple(dict.fromkeys(scope))

    def lookup(
        request: FrameTextRequest,
        phrases: tuple[str, ...] = (),
        *,
        extra: tuple[str, Path] | None = None,
        anchors: list[dict] | None = None,
    ) -> dict[str, Any]:
        batch, filename, source = _SOURCES[request.source]
        repository = getattr(context, "artifact_repository", None)
        path = _ROOT / filename
        if extra:
            batch, path = extra
        check_scope(request, batch)
        if repository is None or not path.is_file() or path.is_symlink():
            raise HTTPException(status_code=503, detail="frame_text_unavailable")
        try:
            counts = (
                timed("lexical", frame_captions.coverage, path, batch)
                if extra
                else timed("lexical", source.coverage, path)
            )
            if any(type(counts[k]) is not int or counts[k] < 0 for k in ("videos", "frames")):
                raise ValueError("invalid frame coverage")
            if extra:
                if batch == "vbs-v3c" and path.name == "vbs-v3c-v2.sqlite3":
                    if counts["engine"] != frame_captions.V3C_V2_ENGINE:
                        raise ValueError("Unexpected V3C caption version")
                elif not counts["engine"].startswith("siglip2-template-v1:"):
                    raise ValueError("Unexpected caption source")
                matches = (
                    timed("lexical", frame_captions.match_anchors, path, batch, phrases, anchors)
                    if anchors is not None
                    else timed(
                        "lexical",
                        frame_captions.search_phrases,
                        path,
                        batch,
                        phrases,
                        limit=request.top_k,
                    )
                )
            elif phrases and request.source == "caption":
                matches = timed(
                    "lexical", mvk_captions.search_phrases, path, phrases, limit=request.top_k
                )
            elif phrases:
                matches = timed(
                    "lexical",
                    v3c_ocr.search,
                    path,
                    request.query,
                    limit=request.top_k,
                    phrases=phrases,
                )
            else:
                matches = timed("lexical", source.search, path, request.query, limit=request.top_k)
            keys = [(m["video_id"], m["source_frame_idx"]) for m in matches]
            frames = (
                timed("sqlite", repository.get_frames, batch, keys, index_ready_only=True)
                if keys
                else {}
            )
            hits = []
            for key, match in zip(keys, matches, strict=True):
                frame = frames.get(key)
                if (
                    frame is None
                    or frame.batch_id != batch
                    or match.get("batch_id", batch) != batch
                    or (frame.video_id, frame.source_frame_idx) != key
                    or frame.timestamp_ms != match["timestamp_ms"]
                    or frame.keyframe_ordinal != match["keyframe_ordinal"]
                    or (request.source == "caption" and "source_sha256" not in match)
                    or ("source_sha256" in match and match["source_sha256"] != frame.source_sha256)
                    or not math.isfinite(match["score"])
                    or not isinstance(match["text"], str)
                ):
                    continue
                rank = len(hits) + 1
                raw = dict(
                    batch_id=batch,
                    video_id=frame.video_id,
                    source_frame_idx=frame.source_frame_idx,
                    keyframe_ordinal=frame.keyframe_ordinal,
                    timestamp_ms=frame.timestamp_ms,
                    shot_id=frame.shot_id,
                    rank=rank,
                    fused_score=match["score"],
                    channel_ranks={request.source: rank},
                )
                for hit in public_hits([raw]):
                    hits.append(
                        {
                            **hit,
                            "rank": rank,
                            "sources": [request.source],
                            "frame_text": match["text"][:1024],
                        }
                    )
        except (sqlite3.Error, OSError, ArtifactRepositoryError, ValueError, KeyError, TypeError):
            raise HTTPException(
                status_code=503,
                detail="frame_caption_unavailable" if extra else "frame_text_unavailable",
            ) from None
        return {
            "query_id": request.query_id,
            "hits": hits,
            "frame_text": {
                "source": request.source,
                "batch_id": batch,
                "videos": counts["videos"],
                "frames": counts["frames"],
                "skipped": len(matches) - len(hits),
            },
        }

    @router.post("/v1/search/frame-text")
    def frame_text(request: FrameTextRequest) -> dict[str, Any]:
        return lookup(request)

    def caption_candidates(
        request: ClueRequest, anchors: list[dict] | None, info: dict
    ) -> list[dict]:
        scope = check_scope(request, "vbs-v3c" if request.ocr or request.asr else None)
        if request.ocr or request.asr:
            scope = ("vbs-v3c",)
        repo_path = getattr(getattr(context, "artifact_repository", None), "path", None)
        directory = (
            Path(repo_path).parent / "frame-captions"
            if isinstance(repo_path, (str, Path))
            else None
        )
        query = FrameTextRequest(
            source="caption",
            query=" ".join(request.caption),
            batch_filters=request.batch_filters,
            top_k=100,
        )
        groups = []
        indexed = set()
        by_key = {(f["video_id"], f["source_frame_idx"]): f for f in anchors or []}
        for batch in scope:
            indexes = []
            if batch == "vbs-mvk1" and (_ROOT / "mvk1.sqlite3").is_file():
                indexes.append(("ClipCap", None))
            if directory is not None:
                path = directory / f"{batch}.sqlite3"
                if path.is_file():
                    engine = "SigLIP2 templates"
                    if batch == "vbs-v3c":
                        preferred = timed(
                            "lexical", frame_captions.preferred_v3c_index, path, request.caption
                        )
                        if preferred != path:
                            path, engine = preferred, "SigLIP2 templates v2"
                    indexes.append((engine, (batch, path)))
            for engine, extra in indexes:
                result = lookup(query, request.caption, extra=extra, anchors=anchors)
                details = result["frame_text"]
                if not details["videos"]:
                    continue
                indexed.add(batch)
                info["coverage"].append(
                    dict(
                        kind="caption",
                        engine=engine,
                        batch_id=batch,
                        videos=details["videos"],
                        frames=details["frames"],
                    )
                )
                info["skipped"] += details["skipped"]
                info["bounded"] |= len(result["hits"]) + details["skipped"] == 100
                group = []
                for frame in result["hits"]:
                    text = frame["frame_text"]
                    if anchors is not None:
                        original = by_key[(frame["video_id"], frame["source_frame_idx"])]
                        frame = {
                            **original,
                            "channel_ranks": {
                                **original["channel_ranks"],
                                **frame["channel_ranks"],
                            },
                        }
                    group.append(dict(frame, caption_text=text, caption_engine=engine))
                groups.append(group)
        if not indexed:
            raise HTTPException(status_code=503, detail="frame_caption_unavailable")
        info["missing"] = [b for b in scope if b not in indexed]
        info["batch_id"] = next(iter(indexed)) if len(indexed) == 1 else None
        if len(info["coverage"]) == 1:
            info.update(videos=info["coverage"][0]["videos"], frames=info["coverage"][0]["frames"])
        # Rotate sources before the shared budget. Very common MVK1 captions
        # must not suppress a smaller collection or the one midpoint video.
        unique = {}
        for row in zip_longest(*groups):
            for f in row:
                if f:
                    unique.setdefault((f["batch_id"], f["video_id"], f["source_frame_idx"]), f)
        info["bounded"] |= len(unique) > 100
        return list(unique.values())[:100]

    @router.post("/v1/search/clues")
    def clues(request: ClueRequest) -> dict[str, Any]:
        if not (request.ocr or request.asr or request.caption):
            raise HTTPException(status_code=422, detail="missing_phrase")
        sources = [name for name in ("ocr", "asr", "caption") if getattr(request, name)]
        info = dict(batch_id="vbs-v3c", skipped=0, bounded=False, coverage=[])
        frames = []
        try:
            if request.ocr:
                result = lookup(
                    FrameTextRequest(
                        source="ocr",
                        query=" ".join(request.ocr),
                        batch_filters=request.batch_filters,
                        top_k=100,
                    ),
                    request.ocr,
                )
                frames = result["hits"]
                info.update(result["frame_text"])
                info["coverage"].append(
                    dict(
                        kind="ocr",
                        engine="RapidOCR",
                        batch_id="vbs-v3c",
                        videos=info["videos"],
                        frames=info["frames"],
                    )
                )
                info["bounded"] = len(frames) + info["skipped"] == 100
            if request.caption:
                frames = caption_candidates(request, frames if request.ocr else None, info)
            if request.asr:
                if request.caption or request.ocr:
                    if frames:
                        frames = timed(
                            "sqlite", spoken_phrase.match_spoken, context, frames, request.asr
                        )
                else:
                    check_scope(request, "vbs-v3c")
                    frames = _speech_frames(context, request.asr)
                    info["bounded"] = len(frames) == 100
            if request.scene and frames:
                batches = tuple(dict.fromkeys(f["batch_id"] for f in frames))
                if require_search:
                    require_search(context, "kis", batches=batches)
                # Same model and vector space. Preserve the rotation on tied scores.
                order = {
                    (f["batch_id"], f["video_id"], f["source_frame_idx"]): i
                    for i, f in enumerate(frames)
                }
                ranked = []
                for batch in batches:
                    subset = [f for f in frames if f["batch_id"] == batch]
                    ranked.extend(clue_rank.rank_clues(context, batch, subset, request.scene))
                frames = sorted(
                    ranked,
                    key=lambda f: (
                        -f["scene_score"],
                        order[(f["batch_id"], f["video_id"], f["source_frame_idx"])],
                    ),
                )
        except spoken_phrase.SpokenUnavailable:
            raise HTTPException(status_code=503, detail="speech_unavailable") from None
        except clue_rank.ClueRankUnavailable:
            raise HTTPException(status_code=503, detail="clue_rank_unavailable") from None

        hits = []
        for frame in frames[: request.top_k]:
            rank = len(hits) + 1
            if request.scene:
                frame["fused_score"] = frame["scene_score"]
                frame["channel_ranks"] = {**frame["channel_ranks"], "visual": rank}
            for hit in public_hits([frame]):
                hit.update(rank=rank, sources=sources + (["visual"] if request.scene else []))
                if request.ocr or request.caption:
                    hit["frame_text"] = frame["frame_text"]
                if request.caption:
                    hit.update(
                        caption_text=frame["caption_text"], caption_engine=frame["caption_engine"]
                    )
                if request.asr:
                    speech = frame["speech"]
                    hit["speech"] = {**speech, "text": speech["text"][:2048]}
                hits.append(hit)
        info.update(
            source="+".join(sources),
            scene=bool(request.scene),
            candidates=len(frames),
        )
        return {"query_id": request.query_id, "hits": hits, "frame_text": info}
