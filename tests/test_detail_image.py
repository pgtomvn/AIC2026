"""Local browser renditions must preserve exact media identity and QA semantics."""

from __future__ import annotations

import hashlib
import io
import zipfile
from concurrent.futures import ThreadPoolExecutor, wait
from dataclasses import replace
from pathlib import Path
from threading import Event
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from src.api import create_app
from src.contracts import FrameRecord
from src.detail_image import DetailImageResolver
from src.retrieval.qa_media import CanonicalImageResolver

FRAME = "/v1/frames/vbs-v3c/17410/7531/image"
DETAIL = FRAME + "?rendition=detail"


def _frame(path: Path) -> FrameRecord:
    return FrameRecord(
        batch_id="vbs-v3c",
        video_id="17410",
        keyframe_ordinal=163,
        source_frame_idx=7531,
        pts=314125,
        time_base="1/1000",
        timestamp_ms=314125,
        fps_num=24,
        fps_den=1,
        shot_id="s",
        sampling_reasons=("test",),
        image_uri=str(path),
        video_uri="reference://vbs-v3c/17410",
        source_sha256="0" * 64,
        extractor_version="fixture",
    )


def _context(root: Path, frame: FrameRecord, **limits) -> SimpleNamespace:
    return SimpleNamespace(
        config={},
        pipeline=SimpleNamespace(),
        artifact_repository=SimpleNamespace(get_source_frame=lambda *args: frame),
        qa_image_resolver=CanonicalImageResolver((root,), max_dimension=768, **limits),
    )


def test_busy_detail_rejects_three_requests_without_blocking_preview(tmp_path, monkeypatch):
    path = tmp_path / "image.jpg"
    Image.new("RGB", (32, 16)).save(path)
    ctx = _context(tmp_path, _frame(path))
    started, release = Event(), Event()
    decodes = []
    resolve = CanonicalImageResolver.resolve

    def slow_detail(self, frame):
        if self is not ctx.qa_image_resolver:
            decodes.append(frame.source_frame_idx)
            started.set()
            assert release.wait(10)
        return resolve(self, frame)

    monkeypatch.setattr(CanonicalImageResolver, "resolve", slow_detail)
    with TestClient(create_app(ctx)) as client, ThreadPoolExecutor(max_workers=4) as pool:
        first = pool.submit(client.get, DETAIL)
        try:
            assert started.wait(5)
            others = [pool.submit(client.get, DETAIL) for _ in range(3)]
            done, _ = wait(others, timeout=3)
            assert [request.result().status_code for request in done] == [429] * 3
            assert client.get(FRAME).status_code == 200
        finally:
            release.set()
        assert first.result().status_code == 200
        assert decodes == [7531]


@pytest.mark.parametrize(
    "size, preview_size, detail_size",
    [
        ((384, 216), (384, 216), (384, 216)),
        ((1280, 720), (768, 432), (1280, 720)),
        ((3840, 2160), (768, 432), (3840, 2160)),
        ((512, 4096), (96, 768), (480, 3840)),
    ],
)
def test_detail_preserves_dimensions_without_changing_qa(tmp_path, size, preview_size, detail_size):
    path = tmp_path / ("img.webp" if size[0] == 384 else "img.jpg")
    Image.new("RGB", size, "green").save(path)
    frame = _frame(path)
    ctx = _context(tmp_path, frame)
    qa = ctx.qa_image_resolver.resolve(frame)
    with TestClient(create_app(ctx)) as client:
        preview = client.get(FRAME)
        detail = client.get(DETAIL)
        assert preview.status_code == detail.status_code == 200
        assert preview.content == qa.data == client.get(FRAME).content
        assert detail.headers["content-type"] == "image/jpeg"
        assert detail.headers["x-content-type-options"] == "nosniff"
        assert detail.headers["etag"] == f'"{hashlib.sha256(detail.content).hexdigest()}"'
        with Image.open(io.BytesIO(preview.content)) as image:
            assert image.size == preview_size
        with Image.open(io.BytesIO(detail.content)) as image:
            assert image.format == "JPEG" and image.size == detail_size
    assert ctx.qa_image_resolver.resolve(frame) is qa


def test_detail_b02_preserves_ordinal_even_with_colliding_pts(tmp_path):
    archive = tmp_path / "Keyframes_S01.zip"
    frames = {}
    with zipfile.ZipFile(archive, "w") as zf:
        for ordinal in (1, 2):
            buf = io.BytesIO()
            Image.new("RGB", (1024, 32 * ordinal), "gray").save(buf, format="JPEG")
            zf.writestr(f"keyframes/S01-V001/{ordinal:04d}.jpg", buf.getvalue())
            frames[ordinal] = replace(
                _frame(archive),
                batch_id="aic26-b2",
                video_id="S01-V001",
                keyframe_ordinal=ordinal,
                image_uri=f"zip://{archive}!/keyframes/S01-V001/{ordinal:03d}.jpg",
            )
    ctx = _context(tmp_path, frames[1])
    ctx.artifact_repository.get_ordinal_frame = lambda b, v, n: frames.get(n)
    with TestClient(create_app(ctx)) as client:
        url = "/v1/keyframes/aic26-b2/S01-V001/{}/image?rendition=detail"
        for n in (1, 2):
            res = client.get(url.format(n))
            assert res.status_code == 200
            with Image.open(io.BytesIO(res.content)) as image:
                assert image.size == (1024, 32 * n)
        assert client.get(url.format(3)).status_code == 404
        wrong_route = "/v1/frames/aic26-b2/S01-V001/7531/image?rendition=detail"
        assert client.get(wrong_route).status_code == 422


def test_bad_request_scope_missing_source_and_identity_mismatch(tmp_path):
    path = tmp_path / "image.jpg"
    Image.new("RGB", (24, 12)).save(path)
    frame = _frame(path)
    ctx = _context(tmp_path, frame)
    with TestClient(create_app(ctx)) as client:
        assert client.get(FRAME + "?rendition=raw").status_code == 422
        ctx.validate_batch_filters = lambda batches: ("other",)
        assert client.get(DETAIL).status_code == 422
        ctx.validate_batch_filters = lambda batches: batches
        assert client.get(DETAIL.replace("/7531/", "/7532/")).status_code == 422
        assert client.get(DETAIL.replace("/17410/", "/17411/")).status_code == 422
        ctx.artifact_repository.get_source_frame = lambda *args: None
        assert client.get(DETAIL).status_code == 404
        ctx.qa_image_resolver = None
        assert client.get(DETAIL).status_code == 503


@pytest.mark.parametrize("case", ["outside", "missing", "corrupt", "bytes", "pixels"])
def test_detail_fails_closed_under_source_media_policy(tmp_path, case):
    root = tmp_path / "media"
    root.mkdir()
    path = (tmp_path if case == "outside" else root) / "private-name.jpg"
    if case == "corrupt":
        path.write_bytes(b"not an image")
    elif case != "missing":
        Image.new("RGB", (64, 64)).save(path)
    limits = {"bytes": {"max_input_bytes": 20}, "pixels": {"max_pixels": 4095}}.get(case, {})
    with TestClient(create_app(_context(root, _frame(path), **limits))) as client:
        res = client.get(DETAIL)
        assert res.status_code == 422 and "private-name" not in res.text


def test_detail_cache_respects_revision_and_changes_in_access_policy(tmp_path):
    path = tmp_path / "image.jpg"
    Image.new("RGB", (24, 12)).save(path)
    frame = _frame(path)
    key = (frame.batch_id, frame.video_id, frame.source_frame_idx)
    source = CanonicalImageResolver((tmp_path,))
    detail = DetailImageResolver()
    try:
        first = detail.resolve(source, frame, key)
        assert detail.resolve(source, frame, key) is first
        Image.new("RGB", (256, 256)).save(path)
        assert detail.resolve(source, frame, key).width == 256
        source.max_pixels = 128
        with pytest.raises(ValueError):
            detail.resolve(source, frame, key)
        with pytest.raises(ValueError):
            detail.resolve(CanonicalImageResolver((tmp_path / "other",)), frame, key)
    finally:
        detail.close()
