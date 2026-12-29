"""Exercise consent through FastAPI and the real serializer, without network or media."""

from __future__ import annotations

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from functools import partial
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src import video_answer_api as api
from src.retrieval.qa_media import CanonicalImageError, ResolvedCanonicalImage
from src.vlm.gemini_video import GeminiVideoReasoner

_BASE = "/v1/qa/search/session/video"
_REQUEST = {
    "candidate_id": "candidate",
    "snapshot_id": "revision",
    "indices": [0, 1],
    "question": "What is in the cup?",
}


def _image(i: int, data: bytes | None = None) -> ResolvedCanonicalImage:
    data = data or f"synthetic-{i}".encode()
    return ResolvedCanonicalImage(
        "sample", "demo", 10 + i, i * 500, hashlib.sha256(data).hexdigest(), 8, 8, "image/png", data
    )


@pytest.fixture
def review(monkeypatch, request):
    images = [_image(i) for i in range(4)]
    scope = SimpleNamespace(
        batch_id="sample",
        video_id="demo",
        anchor_index=1,
        snapshot_id="revision",
        frames=tuple(images),
    )
    state = SimpleNamespace(
        scope=scope,
        images=images,
        attempts=[],
        reads=[],
        now=10.0,
        status=200,
    )
    config = {
        "video_qa": {
            "allow_gemini": True,
            "allowed_sources": [["sample", "demo"]],
            **getattr(request, "param", {}),
        },
        "services": {"gemini_vlm": {"api_key": "test-only"}},
    }

    def resolve(frame):
        state.reads.append(frame.source_frame_idx)
        image = images[frame.source_frame_idx - 10]
        if isinstance(image, Exception):
            raise image
        return image

    def post(url, headers, payload, timeout):
        state.attempts.append(payload)
        answer = {
            "status": "supported",
            "answer": "Water",
            "missing": [],
            "next_query": None,
            "observations": [{"claim": "Water in cup", "evidence_ids": ["E02"]}],
        }
        content = {"parts": [{"text": json.dumps(answer)}]}
        return state.status, {"candidates": [{"finishReason": "STOP", "content": content}]}

    context = SimpleNamespace(config=config, qa_image_resolver=SimpleNamespace(resolve=resolve))
    state.context = context
    monkeypatch.setattr(api, "time", SimpleNamespace(monotonic=lambda: state.now))
    monkeypatch.setattr(api, "scoped_video", lambda *args: scope)
    monkeypatch.setattr(api, "GeminiVideoReasoner", partial(GeminiVideoReasoner, http_post=post))
    app = FastAPI()
    api.install_video_review(app, context, validate_batches=lambda _, ids: ids)
    with TestClient(app) as client:
        state.client = client
        yield state


def _preview(review):
    response = review.client.post(f"{_BASE}/preview", json=_REQUEST)
    assert response.status_code == 200
    return response.json()


def _confirm(preview):
    return dict(
        _REQUEST, consent_token=preview["consent_token"], allow_external_frame_transfer=True
    )


def _rejected(response, status, code):
    assert response.status_code == status
    assert response.json() == {"detail": {"code": code}}


@pytest.mark.parametrize(
    "review",
    [
        {"allow_gemini": False},
        {"allow_gemini": 1},
        {"allowed_sources": []},
        {"allowed_sources": [["other", "demo"]]},
        {"allowed_sources": [["sample", "other"]]},
    ],
    indirect=True,
)
def test_denied_by_server_before_resolving_images(review):
    confirm = _confirm({"consent_token": "a" * 43})
    for route, data in [("preview", _REQUEST), ("answer", confirm)]:
        response = review.client.post(f"{_BASE}/{route}", json=data)
        _rejected(response, 403, "transfer_disabled")
    assert not review.reads and not review.attempts


def test_explicit_confirmation_and_private_preview(review):
    preview = _preview(review)
    assert review.reads == [10, 11] and not review.attempts
    assert preview["indices"] == [0, 1] and preview["payload_bytes"] > 0
    assert "question" not in preview and "images" not in preview
    valid = _confirm(preview)
    for body in (_REQUEST, dict(valid, images=["unsafe"]), dict(valid, asr="no")):
        _rejected(review.client.post(f"{_BASE}/answer", json=body), 422, "invalid_selection")
    for change in (
        {"allow_external_frame_transfer": 1},
        {"allow_external_frame_transfer": False},
        {"consent_token": ""},
    ):
        response = review.client.post(f"{_BASE}/answer", json={**valid, **change})
        _rejected(response, 403, "transfer_disabled")
    assert review.reads == [10, 11] and not review.attempts


def test_invalid_indices_are_rejected_before_any_read(review):
    for indices in (
        None,
        "01",
        [],
        [1],
        [0, 2],
        [1, 0],
        [1, 1],
        [False, 1],
        [-1, 1],
        [1, 4],
        list(range(17)),
    ):
        response = review.client.post(f"{_BASE}/preview", json=dict(_REQUEST, indices=indices))
        _rejected(response, 422, "invalid_selection")
    assert not review.reads and not review.attempts


@pytest.mark.parametrize(
    "change",
    [
        {"candidate_id": "other"},
        {"snapshot_id": "other"},
        {"question": "What colour is the cup?"},
        {"indices": [1, 2]},
        {"consent_token": "x" * 43},
    ],
)
def test_confirmation_cannot_rebind_request(review, change):
    body = {**_confirm(_preview(review)), **change}
    _rejected(review.client.post(f"{_BASE}/answer", json=body), 409, "video_preview_changed")
    assert not review.attempts


@pytest.mark.parametrize("change", ["session", "snapshot", "anchor", "image"])
def test_confirmation_rechecks_scope_and_resolves_current_images(review, change):
    body = _confirm(_preview(review))
    path = f"{_BASE}/answer"
    if change == "session":
        path = path.replace("session", "other")
    elif change == "snapshot":
        review.scope.snapshot_id = "changed"
    elif change == "anchor":
        review.scope.anchor_index = 0
    else:
        review.images[0] = _image(0, b"different")
    _rejected(review.client.post(path, json=body), 409, "video_preview_changed")
    assert not review.attempts


@pytest.mark.parametrize(
    "change",
    [
        {"timestamp_ms": 42},
        {"source_frame_idx": 123},
        {"mime_type": "image/jpeg"},
        {"source_revision": "new-revision"},
        {"resolver_fingerprint": "new-resolver"},
    ],
)
def test_changed_image_metadata_invalidates_permission_even_when_bytes_match(review, change):
    body = _confirm(_preview(review))
    review.images[0] = replace(review.images[0], **change)
    _rejected(review.client.post(f"{_BASE}/answer", json=body), 409, "video_preview_changed")
    assert not review.attempts


def test_unavailable_frame_or_resolver(review):
    for image in [None, CanonicalImageError("private path")]:
        review.images[0] = image
        response = review.client.post(f"{_BASE}/preview", json=_REQUEST)
        _rejected(response, 409, "video_frame_unavailable")
    review.context.qa_image_resolver = None
    response = review.client.post(f"{_BASE}/preview", json=_REQUEST)
    _rejected(response, 409, "video_frame_unavailable")
    assert not review.attempts


def test_preview_over_encoded_limit(review):
    review.images[0] = _image(0, b"x" * (3 * 1024 * 1024))
    response = review.client.post(f"{_BASE}/preview", json=_REQUEST)
    _rejected(response, 413, "payload_too_large")
    assert not review.attempts


def test_same_session_supersedes_previous_preview_and_expires_at_deadline(review):
    old = _confirm(_preview(review))
    fresh = _preview(review)
    assert old["consent_token"] != fresh["consent_token"]
    _rejected(review.client.post(f"{_BASE}/answer", json=old), 409, "video_preview_changed")
    review.now += fresh["expires_in_seconds"]
    response = review.client.post(f"{_BASE}/answer", json=_confirm(fresh))
    _rejected(response, 409, "video_preview_changed")
    assert not review.attempts


def test_only_one_concurrent_confirmation_sends_the_exact_preview(review):
    preview = _preview(review)
    send = partial(review.client.post, f"{_BASE}/answer", json=_confirm(preview))
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(send) for _ in range(2)]
        success, replay = sorted((f.result() for f in futures), key=lambda r: r.status_code)
    assert success.status_code == 200
    answer = success.json()
    assert answer["model"] == preview["model"] and answer["answer"] == "Water"
    assert answer["usage"]["payload_bytes"] == preview["payload_bytes"]
    assert answer["citations"] == {"E02": 500}
    _rejected(replay, 409, "video_preview_changed")
    (payload,) = review.attempts
    parts = payload["contents"][0]["parts"]
    assert parts[0]["text"] == _REQUEST["question"] and parts[3]["text"].endswith("(anchor)")
    assert len(parts) == 5


def test_provider_failure_consumes_permission_before_retry(review):
    review.status = 429
    body = _confirm(_preview(review))
    _rejected(review.client.post(f"{_BASE}/answer", json=body), 429, "rate_limited")
    review.status = 200
    _rejected(review.client.post(f"{_BASE}/answer", json=body), 409, "video_preview_changed")
    assert len(review.attempts) == 1
    response = review.client.post(f"{_BASE}/answer", json=_confirm(_preview(review)))
    assert response.status_code == 200 and len(review.attempts) == 2
