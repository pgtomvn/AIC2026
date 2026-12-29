"""Exercise multi-image transfer boundaries with synthetic images and fake HTTP only."""

from __future__ import annotations

import base64
import hashlib
import io
import json
import threading
import time
from dataclasses import replace

import httpx
import pytest
from PIL import Image

from src.retrieval.qa_media import ResolvedCanonicalImage
from src.vlm.gemini_video import GeminiVideoReasoner, VideoQAError

_SOURCE = ("test-batch", "private-video")
_OBS = {"claim": "A blue cup appears.", "evidence_ids": ["E02"]}
_OK = {
    "status": "supported",
    "answer": "blue",
    "observations": [_OBS],
    "missing": [],
    "next_query": None,
}


def _image(i=1, data=None):
    if data is None:
        with io.BytesIO() as buf:
            Image.new("RGB", (8, 8), "blue" if i == 2 else "white").save(buf, format="PNG")
            data = buf.getvalue()
    return ResolvedCanonicalImage(
        *_SOURCE, i + 200, i * 500, hashlib.sha256(data).hexdigest(), 8, 8, "image/png", data
    )


def _body(text=None):
    part = {"text": json.dumps(_OK) if text is None else text}
    return {"candidates": [{"finishReason": "STOP", "content": {"parts": [part]}}]}


def _provider(post, **options):
    args = dict(api_key="private-key", enabled=True, allowed_sources=[_SOURCE], http_post=post)
    return GeminiVideoReasoner(**{**args, **options})


def _args(**kwargs):
    return {
        "batch_id": _SOURCE[0],
        "video_id": _SOURCE[1],
        "question": "What colour is the cup?",
        "anchor_index": 1,
        "images": [_image(), _image(2)],
        **kwargs,
    }


def _send(adapter, **kwargs):
    return adapter.reason(allow_external_frame_transfer=True, **_args(**kwargs))


def test_real_serialization_is_exactly_previewed_without_sending_private_metadata(monkeypatch):
    calls = []

    def handler(request):
        calls.append(request)
        metadata = {
            "totalTokenCount": 50,
            "candidatesTokenCount": -5,
            "promptTokenCount": False,
            "thoughtsTokenCount": "private",
            "unrecognized": 12,
        }
        return httpx.Response(200, json={**_body(), "usageMetadata": metadata})

    transports = []

    def transport(**options):
        transports.append(options)
        return httpx.MockTransport(handler)

    monkeypatch.setattr(httpx, "HTTPTransport", transport)
    adapter = _provider(None)
    args = _args(anchor_index=2)
    size = adapter.payload_size(**args)
    assert adapter.permitted(*_SOURCE) and calls == transports == []
    answer = adapter.reason(**args, allow_external_frame_transfer=True)
    assert answer["answer"] == "blue"
    assert answer["sent_ids"] == ["E01", "E02"] and answer["citations"] == {"E02": 1000}
    assert transports == [{"retries": 0, "local_address": "0.0.0.0", "trust_env": False}]
    (req,) = calls
    assert req.method == "POST" and req.url.host == "generativelanguage.googleapis.com"
    assert req.headers["x-goog-api-key"] == "private-key"
    assert len(req.content) == size
    assert answer["usage"] == {
        "images": 2,
        "image_bytes": sum(len(image.data) for image in args["images"]),
        "payload_bytes": size,
        "totalTokenCount": 50,
    }
    for secret in (*_SOURCE, "private-key", args["images"][0].content_sha256):
        assert secret not in req.content.decode() and secret not in str(req.url)
    body = json.loads(req.content)
    assert "tools" not in body and body["generationConfig"]["maxOutputTokens"] == 512
    schema = body["generationConfig"]["responseJsonSchema"]
    ids = schema["$defs"]["_Observation"]["properties"]["evidence_ids"]
    assert ids["items"]["enum"] == ["E01", "E02"]
    parts = body["contents"][0]["parts"]
    assert parts[1]["text"] == "E01 at 500 ms" and parts[3]["text"] == "E02 at 1000 ms (anchor)"
    assert base64.b64decode(parts[4]["inlineData"]["data"]) == _image(2).data


@pytest.mark.parametrize(
    "status,content,code",
    [
        (307, b"", "provider_error"),
        (200, b" " * 65536 + json.dumps(_body()).encode(), "invalid_response"),
        (200, b'{"candidates":[],' + json.dumps(_body()).encode()[1:], "invalid_response"),
    ],
    ids=["redirect", "oversized", "duplicate"],
)
def test_redirects_and_unbounded_or_ambiguous_responses_fail_closed(
    monkeypatch, status, content, code
):
    attempts = []

    def handler(request):
        attempts.append(request.url.host)
        return httpx.Response(
            status, headers={"location": "https://example.invalid/"}, content=content
        )

    monkeypatch.setattr(httpx, "HTTPTransport", lambda **kwargs: httpx.MockTransport(handler))
    with pytest.raises(VideoQAError, match=code):
        _send(_provider(None))
    assert attempts == ["generativelanguage.googleapis.com"]


def test_disabled_or_mismatched_source_cannot_transfer():
    calls = []
    for config in (
        {"enabled": False},
        {"enabled": 1},
        {"allowed_sources": []},
        {"allowed_sources": [(_SOURCE[0], "*")]},
        {"api_key": None},
    ):
        adapter = _provider(lambda *a: calls.append(a), **config)
        assert not adapter.permitted(*_SOURCE)
        with pytest.raises(VideoQAError, match="transfer_disabled|not_configured"):
            _send(adapter)
    adapter = _provider(lambda *a: calls.append(a))
    for args in [{}, {"allow_external_frame_transfer": 1}]:
        with pytest.raises(VideoQAError, match="transfer_disabled"):
            adapter.reason(**_args(), **args)
    for bad in [{"batch_id": "other"}, {"video_id": "wrong"}]:
        with pytest.raises(VideoQAError, match="transfer_disabled"):
            _send(adapter, **bad)
    assert not calls


def test_bad_selection_and_base64_overhead_are_rejected_before_http():
    calls = []
    adapter = _provider(lambda *a: calls.append(a))
    for images in (
        [],
        [_image(), _image()],
        [_image(2), _image()],
        [_image(i) for i in range(17)],
        [replace(_image(), batch_id="different")],
        [replace(_image(), video_id="different")],
        [replace(_image(), data=b"changed")],
        [replace(_image(), timestamp_ms=-1)],
    ):
        with pytest.raises(VideoQAError, match="invalid_selection"):
            _send(adapter, images=images)
    for invalid in ({"anchor_index": True}, {"anchor_index": 3}, {"question": " "}):
        with pytest.raises(VideoQAError, match="invalid_selection"):
            _send(adapter, **invalid)
    huge = [_image(data=b"a" * (3 * 1024 * 1024))]
    with pytest.raises(VideoQAError, match="payload_too_large"):
        adapter.payload_size(**_args(images=huge))
    with pytest.raises(VideoQAError, match="payload_too_large"):
        _send(adapter, images=huge)
    assert not calls


@pytest.mark.parametrize("status", ["insufficient", "partial"])
def test_inconclusive_response_does_not_invent_an_answer(status):
    value = dict(_OK, status=status, answer=None, missing=["A view of the hand"])
    if status == "insufficient":
        value["observations"] = []
    output = _send(_provider(lambda *a: (200, _body(json.dumps(value)))))
    assert output["status"] == status and output["answer"] is None


@pytest.mark.parametrize(
    "text",
    [
        "{",
        '{"answer":"wrong",' + json.dumps(_OK)[1:],
        json.dumps(dict(_OK, observations=[])),
        json.dumps(dict(_OK, status="partial")),
        json.dumps(dict(_OK, status="partial", observations=[], answer=None, missing=["view"])),
        json.dumps(dict(_OK, status="insufficient", answer=None)),
        json.dumps(dict(_OK, answer="")),
        json.dumps(dict(_OK, answer=" ")),
        json.dumps(dict(_OK, answer="x" * 161)),
        json.dumps(dict(_OK, missing=["who"])),
        json.dumps(dict(_OK, observations=[dict(_OBS, evidence_ids=[])])),
        json.dumps(dict(_OK, observations=[dict(_OBS, evidence_ids=["E03"])])),
        json.dumps(dict(_OK, observations=[dict(_OBS, evidence_ids=[" E02 "])])),
        json.dumps(dict(_OK, observations=[dict(_OBS, evidence_ids=["E01", "E01"])])),
        json.dumps(dict(_OK, observations=[dict(_OBS, timestamp_ms=1)])),
    ],
)
def test_rejects_unverified_citations_or_inconsistent_status(text):
    with pytest.raises(VideoQAError, match="invalid_response"):
        _send(_provider(lambda *a: (200, _body(text))))


@pytest.mark.parametrize(
    "response,code",
    [
        ((200, {"promptFeedback": {"blockReason": "SAFETY"}}), "refused"),
        ((200, {"candidates": [{"finishReason": "SAFETY"}]}), "refused"),
        ((200, {"candidates": [{"finishReason": "MAX_TOKENS"}]}), "invalid_response"),
        ((429, {}), "rate_limited"),
        ((503, {}), "provider_error"),
        (httpx.ConnectError("private-key"), "network_unreachable"),
        (TimeoutError("private-key"), "timeout"),
    ],
)
def test_provider_errors_have_no_retry_or_private_text(response, code):
    calls = []

    def post(*args):
        calls.append(1)
        if isinstance(response, Exception):
            raise response
        return response

    with pytest.raises(VideoQAError) as error:
        _send(_provider(post))
    assert str(error.value) == error.value.code == code
    assert calls == [1]


def test_deadline_prevents_late_success_and_does_not_free_busy_slot():
    release = threading.Event()
    started = threading.Event()

    def stall(*args):
        started.set()
        release.wait(5)
        return 200, _body()

    adapter = _provider(stall, timeout_seconds=0.2)
    start = time.monotonic()
    try:
        with pytest.raises(VideoQAError, match="timeout"):
            _send(adapter)
        assert started.is_set() and time.monotonic() - start < 3
        with pytest.raises(VideoQAError, match="busy"):
            _send(adapter)
    finally:
        release.set()
