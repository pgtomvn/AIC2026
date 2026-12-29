"""Offline tests with a deliberately irregular presentation clock."""

import hashlib
import sys
from contextlib import nullcontext
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from scripts.review_lhe_window import review


@pytest.fixture
def sample(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    video = tmp_path / "LHE41.mp4"
    video.write_bytes(b"test MP4")
    checksum = hashlib.sha256(video.read_bytes()).hexdigest()
    video.with_name("vbslhe-SHA256.txt").write_text(f"LHE41.mp4 {checksum}\n")
    stream = SimpleNamespace(start_time=0, time_base=Fraction(1, 3000), duration=12000)
    frames = [
        SimpleNamespace(
            pts=pts,
            time_base=stream.time_base,
            duration=60,
            width=4,
            height=3,
            is_corrupt=False,
            to_image=lambda: Image.new("RGB", (4, 3)),
        )
        for pts in [0, 2999, 3001, 3030, 3060, 3149, 3150, 3151, 6100]
    ]
    media = SimpleNamespace(
        streams=SimpleNamespace(video=[stream]),
        seek=lambda *args, **kwargs: None,
        decode=lambda track: iter(frames),
    )

    def fake_open(source, **kwargs):
        assert source.read() == b"test MP4"
        return nullcontext(media)

    monkeypatch.setitem(sys.modules, "av", SimpleNamespace(open=fake_open))
    return video, frames


def test_exact_boundary_and_whole_second_grid(sample):
    video, _ = sample
    report = review(video, (1000, 2000), focus_ms=1030, radius_ms=20)
    assert report["time_base"] == "1/3000"
    assert report["fine_ms"] == [1010, 1050]
    assert report["nearest_fine_pts"] == 3060
    assert [r["pts"] for r in report["frames"]] == [3001, 3030, 3060, 3149, 3150]
    assert [r["pts"] for r in report["frames"] if r["coarse"]] == [3001]
    assert [r["pts"] for r in report["frames"] if r["fine"]] == [3030, 3060, 3149, 3150]
    assert list(video.parent.glob("*.html")) == []


def test_clip_and_deduplicate(sample):
    video, _ = sample
    report = review(video, (1000, 1020))
    assert report["focus_ms"] == 1010 and report["fine_ms"] == [1000, 1020]
    rows = report["frames"]
    assert [r["pts"] for r in rows] == [3001, 3030, 3060]
    assert rows[0]["coarse"] and rows[0]["fine"]


def test_empty_focus_does_not_select_outside_frame(sample):
    video, _ = sample
    report = review(video, (1000, 2000), radius_ms=1)
    assert report["nearest_fine_pts"] is None
    assert all(not row["fine"] for row in report["frames"])


def test_local_html_is_explicit_and_exclusive(sample):
    video, _ = sample
    page = video.with_name("review.html")
    report = review(video, (1000, 1020), focus_ms=1015, review_html=page)
    # Break ties in favor of the earlier frame.
    assert report["nearest_fine_pts"] == 3030
    assert "data:image" not in str(report)
    html = page.read_text(encoding="utf-8")
    assert html.count("data:image/jpeg;base64,") == 3
    assert html.count(" checked") == 1 and 'value="3030" checked' in html
    assert "<script" not in html and "default-src 'none'" in html
    with pytest.raises(ValueError, match="new local"):
        review(video, (1000, 1020), review_html=page)
    assert page.read_text(encoding="utf-8") == html


@pytest.mark.parametrize("name", ["LHE00.mp4", "LHE76.mp4", "LHE1.mp4", "LHE41.mp4.zip"])
def test_reject_invalid_name(sample, name):
    video, _ = sample
    with pytest.raises(ValueError, match="Expected LHE"):
        review(video.with_name(name), (0, 1000))


def test_single_matching_catalog_row_required(sample):
    video, _ = sample
    catalog = video.with_name("vbslhe-SHA256.txt")
    row = catalog.read_text()
    for text in [row * 2, row.replace("LHE41", "LHE42"), "LHE41.mp4 badsha"]:
        catalog.write_text(text)
        with pytest.raises(ValueError, match="one SHA-256"):
            review(video, (0, 1000))
    catalog.write_text(row)
    video.write_bytes(b"changed before verification")
    with pytest.raises(ValueError, match="mismatch"):
        review(video, (0, 1000))


@pytest.mark.parametrize(
    "window, focus, radius",
    [
        ((-1, 1), 0, 1),
        ((1, 1), 1, 1),
        ((0, 30001), 1, 1),
        ((0, 1), 2, 1),
        ((0, 1), 0, 0),
        ((0, 1), 1, 1001),
        ((0, 4000), 1, 1),
    ],
)
def test_bounded_request(sample, window, focus, radius):
    video, _ = sample
    with pytest.raises(ValueError):
        review(video, window, focus_ms=focus, radius_ms=radius)


@pytest.mark.parametrize(
    "key,value",
    [
        ("pts", None),
        ("pts", 2999),
        ("pts", 3001),
        ("time_base", Fraction(1, 1000)),
        ("is_corrupt", True),
        ("width", 720),
    ],
)
def test_bad_frame_fails_without_output(sample, key, value):
    video, frames = sample
    setattr(frames[3], key, value)
    page = video.with_name("review.html")
    with pytest.raises(ValueError):
        review(video, (1000, 1100), review_html=page)
    assert not page.exists()


def test_missing_start_or_incomplete_decode(sample):
    video, frames = sample
    frames.pop()
    with pytest.raises(ValueError, match="Incomplete"):
        review(video, (1000, 1500))
    del frames[:2]
    with pytest.raises(ValueError, match="Missing window start"):
        review(video, (1000, 1050))
