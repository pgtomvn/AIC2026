"""Local video review and explicit, single-use consent for a bounded image set."""

from __future__ import annotations

import hashlib
import json
import secrets
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from typing import Any

from fastapi import FastAPI, HTTPException

from src.retrieval.qa_media import CanonicalImageError
from src.video_api import register_video_routes, scoped_video
from src.vlm.gemini_video import GeminiVideoReasoner, VideoQAError

_TTL_SECONDS = 90
_FIELDS = {"candidate_id", "snapshot_id", "question", "indices"}
_CONFIRM = {"consent_token", "allow_external_frame_transfer"}
_ERRORS = {
    "transfer_disabled": 403,
    "invalid_selection": 422,
    "payload_too_large": 413,
    "busy": 429,
    "rate_limited": 429,
    "timeout": 504,
    "not_configured": 503,
}


def _reject(code: str, status: int = 422) -> HTTPException:
    return HTTPException(status_code=status, detail={"code": code})


class _Previews:
    """Keep only hashes. New previews supersede older ones in the same session."""

    def __init__(self) -> None:
        self._items: OrderedDict[str, tuple[str, float]] = OrderedDict()
        self._lock = threading.Lock()

    def issue(self, session: str, digest: str) -> str:
        token = secrets.token_urlsafe(32)
        with self._lock:
            key = hashlib.sha256((token + digest).encode()).hexdigest()
            self._items[session] = (key, time.monotonic() + _TTL_SECONDS)
            self._items.move_to_end(session)
            if len(self._items) > 128:
                self._items.popitem(last=False)
        return token

    def consume(self, session: str, token: str, digest: str) -> None:
        with self._lock:
            expected, expiry = self._items.get(session, ("", 0))
            key = hashlib.sha256((token + digest).encode()).hexdigest()
            if time.monotonic() >= expiry or not secrets.compare_digest(key, expected):
                raise _reject("video_preview_changed", 409)
            del self._items[session]


def _provider(config: dict[str, Any]) -> GeminiVideoReasoner:
    settings = config.get("video_qa", {})
    source_pairs = settings.get("allowed_sources") or []
    enabled = settings.get("allow_gemini") is True
    if not enabled:
        return GeminiVideoReasoner(api_key=None)
    if not isinstance(source_pairs, list) or not all(
        isinstance(pair, list)
        and len(pair) == 2
        and all(isinstance(s, str) and s.strip() for s in pair)
        for pair in source_pairs
    ):
        raise ValueError("video_qa.allowed_sources requires exact [batch_id, video_id] pairs")
    gemini = config.get("services", {}).get("gemini_vlm", {})
    return GeminiVideoReasoner(
        api_key=gemini.get("api_key"),
        model_name=gemini.get("model", "gemini-3.1-flash-lite"),
        enabled=True,
        allowed_sources=[(batch, video) for batch, video in source_pairs],
        timeout_seconds=min(float(gemini.get("timeout_seconds", 15)), 15.0),
        ip_family=gemini.get("ip_family", "ipv4"),
    )


def install_video_review(
    app: FastAPI, context: Any, *, validate_batches: Callable[..., Any]
) -> None:
    """Register review independently of the existing one-frame QA workflow."""
    reasoner = _provider(context.config)
    register_video_routes(
        app,
        context,
        validate_batches=validate_batches,
        can_transfer=reasoner.permitted,
        search_enabled=context.config.get("video_qa", {}).get("search") is True,
    )
    previews = _Previews()

    def process(search_id: str, payload: dict[str, Any], *, send: bool) -> dict[str, Any]:
        fields = _FIELDS | _CONFIRM if send else _FIELDS
        if set(payload) != fields or not all(
            isinstance(payload[k], str) and 0 < len(payload[k].strip()) <= 2048
            for k in ("question", "candidate_id", "snapshot_id")
        ):
            raise _reject("invalid_selection")
        if send and (
            payload["allow_external_frame_transfer"] is not True
            or not isinstance(payload["consent_token"], str)
            or len(payload["consent_token"]) != 43
        ):
            raise _reject("transfer_disabled", 403)
        scope = scoped_video(context, search_id, payload["candidate_id"], validate_batches)
        if not reasoner.permitted(scope.batch_id, scope.video_id):
            raise _reject("transfer_disabled", 403)
        if scope.snapshot_id != payload["snapshot_id"]:
            raise _reject("video_preview_changed", 409)
        indices = payload["indices"]
        if (
            not isinstance(indices, list)
            or not 2 <= len(indices) <= 16
            or any(type(i) is not int or not 0 <= i < len(scope.frames) for i in indices)
            or indices != sorted(set(indices))
            or scope.anchor_index not in indices
        ):
            raise _reject("invalid_selection")
        try:
            images = []
            total = 0
            resolver = getattr(context, "qa_image_resolver", None)
            if resolver is None:
                raise _reject("video_frame_unavailable", 409)
            for index in indices:
                frame = scope.frames[index]
                image = resolver.resolve(frame)
                if image is None:
                    raise _reject("video_frame_unavailable", 409)
                if (
                    image.source_frame_idx != frame.source_frame_idx
                    or image.timestamp_ms != frame.timestamp_ms
                ):
                    raise _reject("video_preview_changed", 409)
                total += len(image.data)
                if total > 4 * 1024 * 1024:
                    raise _reject("payload_too_large", 413)
                images.append(image)
            args = dict(
                batch_id=scope.batch_id,
                video_id=scope.video_id,
                question=payload["question"],
                images=images,
                anchor_index=indices.index(scope.anchor_index) + 1,
            )
            size = reasoner.payload_size(**args)
            # Bind consent to the actual transmitted content, including the anchor.
            bound = [
                search_id,
                scope.batch_id,
                scope.video_id,
                scope.anchor_index,
                reasoner.model_name,
                {k: payload[k] for k in sorted(_FIELDS)},
                [
                    (
                        im.content_sha256,
                        im.timestamp_ms,
                        im.source_frame_idx,
                        im.mime_type,
                        im.source_revision,
                        im.resolver_fingerprint,
                    )
                    for im in images
                ],
            ]
            digest = hashlib.sha256(json.dumps(bound).encode()).hexdigest()
            if not send:
                return {
                    "model": reasoner.model_name,
                    "consent_token": previews.issue(search_id, digest),
                    "expires_in_seconds": _TTL_SECONDS,
                    "payload_bytes": size,
                    "indices": indices,
                }
            previews.consume(search_id, payload["consent_token"], digest)
            return reasoner.reason(**args, allow_external_frame_transfer=True)
        except (CanonicalImageError, OSError):
            raise _reject("video_frame_unavailable", 409) from None
        except VideoQAError as error:
            raise _reject(error.code, _ERRORS.get(error.code, 502)) from None

    @app.post("/v1/qa/search/{search_id}/video/preview")
    def preview(search_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        return process(search_id, payload, send=False)

    @app.post("/v1/qa/search/{search_id}/video/answer")
    def answer(search_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        return process(search_id, payload, send=True)
