"""Fine review has no model, network or decoder dependency in the offline suite."""

import base64
import hashlib

import pytest
from PIL import Image

from scripts import vbs_fine_review as fine


class _Frame:
    def to_image(self):
        return Image.new("RGB", (8, 4), "blue")


def test_fine_grid_uses_first_real_pts_and_clips_before_and_after(monkeypatch, tmp_path):
    times = (0, 240, 400, 500, 766, 1000, 1250, 1500, 1760, 2000)
    monkeypatch.setattr(fine, "_decode", lambda path: ((ms, _Frame()) for ms in times))
    images = fine.fine_previews(tmp_path / "00001.mp4", {1000}, seek=False)
    assert [x for x, _ in fine.fine_grid(1000, images, (500, 1750))] == [500, 766, 1000, 1250, 1500]
    assert 250 not in images
    with pytest.raises(ValueError, match="Missing original"):
        fine.fine_grid(1000, images, (0, 999))
    with pytest.raises(ValueError, match="missing"):
        fine.fine_previews(tmp_path / "00001.mp4", {999}, seek=False)
    with pytest.raises(ValueError, match="at most 60"):
        fine.fine_previews(tmp_path / "00001.mp4", set(range(61)), seek=False)


def test_offline_step_sheet_binds_digest_and_escapes_phrases(tmp_path, monkeypatch):
    video = tmp_path / "00001.mp4"
    video.write_bytes(b"frame clock")
    sha = hashlib.sha256(video.read_bytes()).hexdigest()
    dest = tmp_path / "fine.html"
    args = (
        video,
        ['<script>alert("x")</script>', "B"],
        {
            "video_id": "00001",
            "review_only": True,
            "max_span_ms": 1200,
            "review_options": [{"steps": [{"timestamp_ms": 250}, {"timestamp_ms": 1000}]}],
        },
        dest,
    )
    for invalid in ["", "f" * 64]:
        with pytest.raises(ValueError, match="SHA-256"):
            fine.write_fine_review(*args, expected_sha256=invalid)
        assert not dest.exists()

    def selected(path, targets, *, fallback):
        assert 0 in targets and 1250 in targets and 2000 in targets
        yield from ((ms, _Frame()) for ms in sorted(targets))

    monkeypatch.setattr(fine, "seek_previews", selected)
    fine.write_fine_review(*args, expected_sha256=sha.upper(), seek=True)
    html = dest.read_text(encoding="utf-8")
    assert html.count("<script>") == 1 and "&lt;script&gt;" in html
    script = html.split("<script>")[1].split("</script>")[0]
    digest = base64.b64encode(hashlib.sha256(script.encode()).digest()).decode()
    assert f"script-src 'sha256-{digest}'" in html
    assert html.count("<article ") == 2 and html.count(" · Start") == 2
    assert str(tmp_path) not in html and sha not in html
    with pytest.raises(ValueError, match="new .html"):
        fine.write_fine_review(*args, expected_sha256=sha)


def test_fine_review_detects_mp4_replaced_during_decode(tmp_path, monkeypatch):
    path = tmp_path / "00001.mp4"
    path.write_bytes(b"input")
    sha = hashlib.sha256(path.read_bytes()).hexdigest()

    def replace(video):
        video.write_bytes(b"wrong")
        for t in (0, 500):
            yield t, _Frame()

    monkeypatch.setattr(fine, "_decode", replace)
    result = dict(
        review_only=True,
        video_id=path.stem,
        steps=[dict(timestamp_ms=0), dict(timestamp_ms=500)],
        max_span_ms=1000,
    )
    output = tmp_path / "output.html"
    with pytest.raises(ValueError, match="mismatch"):
        fine.write_fine_review(path, ["A", "B"], result, output, expected_sha256=sha)
    assert not output.exists()
