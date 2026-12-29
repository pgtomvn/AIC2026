"""Inspect one verified LHE small MP4 on its presentation clock, offline."""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import re
from fractions import Fraction
from pathlib import Path
from string import Template
from typing import Any, BinaryIO

_MAX_SELECTED = 160  # 31 coarse points and up to 2 seconds at 60 Hz, with headroom.


def _direct(path: Path) -> Path:
    if path.as_posix().startswith("//") or path.absolute() != path.resolve():
        raise ValueError("Use a direct local path")
    return path


def _expected(video: Path) -> str:
    if not re.fullmatch(r"LHE(0[1-9]|[1-6][0-9]|7[0-5])\.mp4", video.name):
        raise ValueError("Expected LHE01.mp4 to LHE75.mp4")
    if not _direct(video).is_file():
        raise ValueError("Missing local LHE small MP4")
    catalog = _direct(video.with_name("vbslhe-SHA256.txt"))
    if not catalog.is_file() or catalog.stat().st_size > 64 * 1024:
        raise ValueError("Missing or invalid vbslhe-SHA256.txt")
    rows = [r.split() for r in catalog.read_text(encoding="utf-8-sig").splitlines() if r.strip()]
    matches = [r for r in rows if r[0] == video.name]
    if (
        len(matches) != 1
        or len(matches[0]) != 2
        or not re.fullmatch("[a-fA-F0-9]{64}", matches[0][1])
    ):
        raise ValueError("Expected one SHA-256 entry for this video")
    return matches[0][1].lower()


def _jpeg(frame: Any) -> str:
    with frame.to_image() as image, io.BytesIO() as data:
        image.save(data, format="JPEG", quality=90)
        return base64.b64encode(data.getvalue()).decode("ascii")


def _scan(
    source: BinaryIO, lo: int, hi: int, focus: int, radius: int, images: dict[int, str] | None
) -> dict:
    try:
        import av
    except ImportError as exc:
        raise RuntimeError("PyAV is required. Use the local competition runtime.") from exc

    rows = []
    nearest = None
    # Compare exact times before rounding, including at both ends of the focus window.
    mark = ((lo + 999) // 1000) * 1000
    left, right = max(lo, focus - radius), min(hi, focus + radius)
    with av.open(source, format="mp4", options={"enable_drefs": "0"}) as media:
        if not media.streams.video:
            raise ValueError("Missing video track")
        stream = media.streams.video[0]
        stream.thread_count = 1
        if stream.start_time != 0 or not stream.time_base or stream.time_base <= 0:
            raise ValueError("Expected a zero-based LHE small presentation clock")
        base = Fraction(stream.time_base)
        if not stream.duration or hi >= stream.duration * base * 1000:
            raise ValueError("Window exceeds video duration")
        key = int(Fraction(max(0, lo - 1000), 1000) / base)
        media.seek(key, stream=stream, backward=True, any_frame=False)
        last = None
        for count, frame in enumerate(media.decode(stream), 1):
            if count > 4000:
                raise ValueError("Seek did not bound the decoded region")
            if frame.pts is None or frame.time_base != base or frame.is_corrupt:
                raise ValueError("Invalid frame or timestamp")
            t = frame.pts * base * 1000
            if t < 0 or (last is None and t > lo) or (last is not None and t <= last):
                raise ValueError("Missing window start or unordered presentation clock")
            last = t
            if t > hi:
                break
            if t < lo:
                continue
            coarse = t >= mark
            if coarse:
                mark = (t // 1000 + 1) * 1000
            fine = left <= t <= right
            if not (coarse or fine):
                continue
            if len(rows) >= _MAX_SELECTED or not (
                0 < frame.width <= 480 and 0 < frame.height <= 480
            ):
                raise ValueError("Selected frames exceed LHE small limits")
            if images is not None:
                images[frame.pts] = _jpeg(frame)
            if fine:
                candidate = abs(t - focus), frame.pts
                if nearest is None or candidate < nearest:
                    nearest = candidate
            rows.append(dict(pts=frame.pts, ms=round(float(t), 6), coarse=coarse, fine=fine))
        else:
            if last is None or (last < hi and last + (frame.duration or 0) * base * 1000 <= hi):
                raise ValueError("Incomplete decoded coverage for the requested window")
    return dict(
        time_base=str(base),
        window_ms=[lo, hi],
        focus_ms=focus,
        fine_ms=[left, right],
        nearest_fine_pts=nearest[1] if nearest else None,
        frames=rows,
    )


def _html(report: dict, images: dict[int, str]) -> str:
    cards = []
    for row in report["frames"]:
        pts = row["pts"]
        checked = " checked" if pts == report["nearest_fine_pts"] else ""
        mode = (
            "1 Hz + fine" if row["coarse"] and row["fine"] else "1 Hz" if row["coarse"] else "Fine"
        )
        cards.append(
            f'<label><img alt="" src="data:image/jpeg;base64,{images[pts]}">'
            f'<input type="radio" name="pts" value="{pts}"{checked}>'
            f"<span>{mode}</span><b>{row['ms']:.3f} ms</b><small>PTS {pts}</small></label>"
        )
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    return Template(template).substitute(
        video=report["video_id"],
        clock=report["time_base"],
        focus=report["focus_ms"],
        left=report["fine_ms"][0],
        right=report["fine_ms"][1],
        status="No frames in focus." if report["nearest_fine_pts"] is None else "",
        cards="".join(cards),
    )


def review(
    video: Path,
    window_ms: tuple[int, int],
    *,
    focus_ms: int | None = None,
    radius_ms: int = 250,
    review_html: Path | None = None,
) -> dict:
    """Pick whole-second context and all local frames around a user-chosen time."""
    lo, hi = window_ms
    if type(lo) is not int or type(hi) is not int or not 0 <= lo < hi or hi - lo > 30_000:
        raise ValueError("Use an increasing nonnegative window of at most 30000 ms")
    focus = (lo + hi) // 2 if focus_ms is None else focus_ms
    if type(focus) is not int or not lo <= focus <= hi:
        raise ValueError("Focus must be inside the window")
    if type(radius_ms) is not int or not 1 <= radius_ms <= 1000:
        raise ValueError("Use a radius from 1 to 1000 ms")
    if review_html is not None and (
        review_html.suffix.lower() != ".html" or _direct(review_html).exists()
    ):
        raise ValueError("Choose a new local .html file")
    expected = _expected(video)
    before = video.stat()
    images = {} if review_html is not None else None
    with video.open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != expected:
            raise ValueError("LHE small SHA-256 mismatch")
        source.seek(0)
        result = _scan(source, lo, hi, focus, radius_ms, images)
    after = video.stat()
    if (
        before.st_ino != after.st_ino
        or before.st_size != after.st_size
        or before.st_mtime_ns != after.st_mtime_ns
    ):
        raise ValueError("Video changed during inspection")
    result.update(video_id=video.stem, sha256=expected, review_only=True)
    if review_html is not None and images is not None:
        html = _html(result, images)
        with review_html.open("x", encoding="utf-8") as dest:
            dest.write(html)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--video", type=Path, required=True, help="Local MP4 with vbslhe-SHA256.txt"
    )
    parser.add_argument("--window-ms", type=int, nargs=2, required=True, metavar=("START", "END"))
    parser.add_argument(
        "--focus-ms", type=int, help="Inspect this instant, defaulting to the midpoint"
    )
    parser.add_argument("--radius-ms", type=int, default=250, help="Fine radius in ms, 1 to 1000")
    parser.add_argument("--review-html", type=Path, help="New private local page containing images")
    try:
        print(json.dumps(review(**vars(parser.parse_args()))))
    except (ValueError, RuntimeError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
