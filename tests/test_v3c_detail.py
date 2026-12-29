"""CPU-only V3C sidecar provenance, bounds and fallback checks."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from types import SimpleNamespace

import pytest
from PIL import Image

from scripts import prepare_v3c_detail as build
from src.contracts import FrameRecord
from src.detail_image import DetailImageResolver
from src.retrieval.qa_media import CanonicalImageResolver


@pytest.fixture
def pilot(tmp_path, monkeypatch):
    originals = tmp_path / "source"
    folder = originals / "17236"
    folder.mkdir(parents=True)
    path = folder / "17236_8704.webp"
    pic = Image.new("RGB", (480, 210), "green")
    pic.resize((384, 168)).save(path, "WEBP", quality=80, method=4)
    manifest = originals / "17236.json"
    shot = {"file": path.name, "start_ms": 0, "frame_ms": 680, "end_ms": 1400}
    meta = {
        "source": "/V3C/small/17236.mp4",
        "video_id": "17236",
        "max_width": 384,
        "shots": [shot],
    }
    manifest.write_text(json.dumps(meta), encoding="utf-8")
    video = originals / "17236.mp4"
    video.write_bytes(b"stub")
    decoded = [(8704, 680, SimpleNamespace(to_image=lambda: pic))]
    monkeypatch.setattr(build, "decode", lambda path: iter(decoded))
    out = tmp_path / "output"
    monkeypatch.setenv("AIC_V3C_DETAIL_ROOT", str(out))
    frame = FrameRecord(
        batch_id="vbs-v3c",
        video_id="17236",
        source_frame_idx=17,
        keyframe_ordinal=1,
        pts=680,
        time_base="1/1000",
        timestamp_ms=680,
        fps_num=25,
        fps_den=1,
        shot_id="shot:1:0-1400",
        sampling_reasons=("vbs_msb_midpoint",),
        image_uri=str(path),
        video_uri="reference://vbs-v3c/17236",
        source_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
        extractor_version="vbs-v3c-keyframes-v1",
    )
    source = CanonicalImageResolver((originals,))
    detail = DetailImageResolver()

    def resolve(record=frame):
        return detail.resolve(
            source, record, (record.batch_id, record.video_id, record.source_frame_idx)
        )

    yield SimpleNamespace(
        frame=frame,
        source=source,
        resolve=resolve,
        decoded=decoded,
        pic=pic,
        path=path,
        manifest=manifest,
        meta=meta,
        out=out,
        args=(video, manifest, out),
    )
    detail.close()
    source.close()


def test_prepare_only_a_late_shot_with_its_original_ordinal(pilot):
    p = pilot
    p.meta["shots"] *= 164
    p.manifest.write_text(json.dumps(p.meta), encoding="utf-8")
    digest = hashlib.sha256(p.manifest.read_bytes()).hexdigest()
    for n in (0, True, 165):
        with pytest.raises(ValueError, match="ordinal"):
            build.prepare(*p.args, start_ordinal=n)
    result = build.prepare(*p.args, start_ordinal=163, limit=1)
    assert result["verified"] == result["created"] == 1
    for n in (1, 162, 163, 164):
        frame = replace(p.frame, source_sha256=digest, keyframe_ordinal=n)
        assert p.resolve(frame).width == (480 if n == 163 else 384)


def test_verified_and_idempotent(pilot, monkeypatch):
    p = pilot
    assert p.resolve().width == 384
    assert build.prepare(*p.args)["created"] == 1
    assert build.prepare(*p.args)["created"] == 0
    image = p.resolve()
    assert image.width == 480 and image.height == 210 and image.mime_type == "image/jpeg"
    assert image.content_sha256 == hashlib.sha256(image.data).hexdigest()
    assert p.source.resolve(p.frame).width == 384
    for root in ("", "relative", "//server/share"):
        monkeypatch.setenv("AIC_V3C_DETAIL_ROOT", root)
        assert p.resolve().width == 384


@pytest.mark.parametrize(
    "change",
    [
        {"pts": 681},
        {"timestamp_ms": 712, "pts": 712},
        {"time_base": "1/100"},
        {"source_sha256": "f" * 64},
        {"batch_id": "vbs-mvk1"},
        {"extractor_version": "other"},
        {"video_id": "17235"},
        {"keyframe_ordinal": 2},
    ],
)
def test_exact_identity_only(pilot, change):
    build.prepare(*pilot.args)
    assert pilot.resolve(replace(pilot.frame, **change)).width == 384


@pytest.mark.parametrize(
    "case", ["pts", "ms", "bytes", "count", "escape", "source", "webp", "frame"]
)
def test_invalid_input_never_published(pilot, case):
    p = pilot
    kwargs = {}
    if case == "pts":
        p.decoded[0] = (8705, 680, p.decoded[0][2])
    elif case == "ms":
        p.decoded[0] = (8704, 681, p.decoded[0][2])
    elif case == "bytes":
        kwargs["max_bytes"] = 1
    elif case == "count":
        kwargs["limit"] = 129
    elif case == "webp":
        p.path.write_bytes(b"corrupt")
    elif case == "frame":
        p.pic.paste("red", (0, 0, 100, 100))
    else:
        if case == "escape":
            p.meta["shots"][0]["file"] = "../17236_8704.webp"
        else:
            p.meta["source"] = "/V3C/small/17237.mp4"
        p.manifest.write_text(json.dumps(p.meta), encoding="utf-8")
    with pytest.raises(ValueError):
        build.prepare(*p.args, **kwargs)
    assert not p.out.exists()


def test_corrupt_or_different_sidecar_is_ignored_and_not_replaced(pilot):
    p = pilot
    build.prepare(*p.args)
    target = next(p.out.iterdir())
    Image.new("RGB", (480, 210), "red").save(target)
    assert p.resolve().width == 384
    target.write_bytes(b"bad")
    assert p.resolve().width == 384
    with pytest.raises(ValueError, match="differs"):
        build.prepare(*p.args)
    assert target.read_bytes() == b"bad"


def test_sidecar_cannot_relax_policy(pilot):
    p = pilot
    build.prepare(*p.args)
    p.source.max_pixels = 384 * 168
    assert p.resolve().width == 384
    p.source.max_pixels = 480 * 210
    p.source.max_input_bytes = p.path.stat().st_size
    assert p.resolve().width == 384
    p.source.allowed_roots = (p.out,)
    with pytest.raises(ValueError):
        p.resolve()


def test_changed_canonical_misses(pilot):
    p = pilot
    build.prepare(*p.args)
    assert p.resolve().width == 480
    Image.new("RGB", (384, 168), "red").save(p.path, "WEBP", quality=70)
    assert p.resolve().width == 384
