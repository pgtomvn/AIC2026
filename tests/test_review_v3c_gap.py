"""Offline review of the T-11 gap grid with a variable-rate presentation clock."""

import hashlib
import json
import sys
from contextlib import nullcontext
from fractions import Fraction
from types import SimpleNamespace

import pytest
from PIL import Image

from scripts import review_v3c_gap as gap


@pytest.fixture
def source(tmp_path, monkeypatch):
    video = tmp_path / "00101.mp4"
    raw = b"local test video"
    digest = hashlib.sha256(raw).hexdigest()
    video.write_bytes(raw)
    manifest = video.with_suffix(".json")
    folder = tmp_path / video.stem
    folder.mkdir()
    doc = dict(video_id=video.stem, source="/V3C/small/00101.mp4", max_width=384, shots=[], n_msb=3)
    for i, t in enumerate([0, 2000, 5000], 1):
        name = f"00101_{t * 10}.webp"
        doc["shots"].append(dict(shot=i, frame_ms=t, start_ms=t, end_ms=t, file=name, inside=True))
        with Image.new("RGB", (4, 3), (i * 20, 0, 0)) as image:
            image.save(folder / name, "WEBP", quality=80, method=4)
    manifest.write_text(json.dumps(doc))
    base = Fraction(1, 10000)
    frames = [
        SimpleNamespace(
            pts=t,
            time_base=base,
            width=4,
            height=3,
            is_corrupt=False,
            to_image=lambda i=i: Image.new("RGB", (4, 3), (i * 20, 0, 0)),
        )
        for t, i in [
            (0, 1),
            (20000, 2),
            (24997, 4),
            (25003, 5),
            (34970, 6),
            (35008, 7),
            (44980, 8),
            (45005, 9),
            (50000, 3),
        ]
    ]
    stream = SimpleNamespace(time_base=base)
    media = SimpleNamespace(streams=SimpleNamespace(video=[stream]), decode=lambda s: iter(frames))

    def fake_open(src, *, options, format, **kw):
        assert format == "mp4" and options == {"enable_drefs": "0"} and src.read() == raw
        return nullcontext(media)

    monkeypatch.setitem(sys.modules, "av", SimpleNamespace(open=fake_open))
    return (video, manifest, digest), frames


def test_no_write_by_default_and_boundaries(source, tmp_path):
    args, _ = source
    report = gap.review(*args)
    assert report["verified_anchors"] == 3
    assert report["review_only"] and report["time_base"] == "1/10000"
    assert report["source_sha256"] == args[2]
    assert report["manifest_sha256"] == hashlib.sha256(args[1].read_bytes()).hexdigest()
    # Exact 2 s excluded. 24997 and 25003 are tied. Prefer the earlier real frame.
    assert [r["grid_ms"] for r in report["frames"]] == [2500, 3500, 4500]
    assert [r["pts"] for r in report["frames"]] == [24997, 35008, 45005]
    assert [r["timestamp_ms"] for r in report["frames"]] == [2500, 3501, 4500]
    assert all(r["bounds_ms"] == [2000, 5000] for r in report["frames"])
    assert len(list(tmp_path.iterdir())) == 3


def test_exact_grid_limits():
    # A whole-second half offset can itself be an anchor. Do not include it.
    assert gap._grid({1: 500, 2: 3500}) == [(1500, 500, 3500), (2500, 500, 3500)]
    assert gap._grid({1: 499, 2: 2500}) == [(500, 499, 2500), (1500, 499, 2500)]
    assert gap._grid({1: 500, 2: 2500}) == []
    with pytest.raises(ValueError, match="Too many"):
        gap._grid({1: 0, 2: 3_000_000})


def test_output_is_repeatable_but_not_overwritten(source, tmp_path):
    args, _ = source
    output = tmp_path / "review"
    first = gap.review(*args, output=output)
    assert json.loads((output / "manifest.json").read_bytes()) == first
    assert gap.review(*args, output=output) == first
    frame = output / first["frames"][0]["file"]
    assert hashlib.sha256(frame.read_bytes()).hexdigest() == first["frames"][0]["sha256"]
    frame.write_bytes(b"changed")
    with pytest.raises(ValueError, match="Existing gap"):
        gap.review(*args, output=output)
    assert frame.read_bytes() == b"changed"


@pytest.mark.parametrize(
    "field,value",
    [
        ("file", "../00101_0.webp"),
        ("inside", False),
        ("frame_ms", False),
        ("shot", True),
        ("shot", 8),
        ("end_ms", -1),
        ("start_ms", 1),
    ],
)
def test_bad_manifest(source, field, value):
    args, _ = source
    meta = json.loads(args[1].read_bytes())
    meta["shots"][0][field] = value
    args[1].write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="anchor"):
        gap.review(*args)


@pytest.mark.parametrize(
    "field,value",
    [
        ("pts", None),
        ("pts", 20000),
        ("pts", -1),
        ("time_base", Fraction(1, 30)),
        ("is_corrupt", True),
        ("width", 3840 * 2160),
    ],
)
def test_bad_clock_or_frame(source, field, value):
    args, frames = source
    setattr(frames[3], field, value)
    with pytest.raises(ValueError, match="frame sequence"):
        gap.review(*args)


def test_wrong_mp4_or_video_id(source):
    (video, manifest, digest), _ = source
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        gap.review(video, manifest, "0" * 64)
    wrong = json.loads(manifest.read_bytes())
    wrong["video_id"] = "00102"
    manifest.write_text(json.dumps(wrong))
    with pytest.raises(ValueError, match="matching"):
        gap.review(video, manifest, digest)


def test_no_output_if_tail_anchor_missing_or_wrong(source, tmp_path):
    args, frames = source
    output = tmp_path / "review"
    last = frames.pop()
    with pytest.raises(ValueError, match="Missing T-11"):
        gap.review(*args, output=output)
    assert not output.exists()
    last.to_image = lambda: Image.new("RGB", (4, 3), "blue")
    frames.append(last)
    with pytest.raises(ValueError, match="Anchor mismatch"):
        gap.review(*args, output=output)
    assert not output.exists()


def test_resizing_and_output_budget(source, tmp_path, monkeypatch):
    args, frames = source
    frames[2].to_image = lambda: Image.new("RGB", (480, 270), "blue")
    output = tmp_path / "review"
    monkeypatch.setattr(gap, "_MAX_OUTPUT", 1)
    with pytest.raises(ValueError, match="budget"):
        gap.review(*args, output=output)
    assert not output.exists()
