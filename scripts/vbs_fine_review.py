"""Local, independent adjustment of each step on the source presentation clock."""

from __future__ import annotations

import base64
import hashlib
import re
from collections.abc import Sequence
from html import escape
from pathlib import Path
from string import Template

from scripts.vbs_sequence_decode import seek_previews
from scripts.vbs_sequence_review import _clock, _decode, _previews

FINE_OFFSETS = tuple(range(-1000, 1001, 250))


def verify_video(video: Path, expected: str) -> None:
    """Check a previously recorded digest before using the selected MP4."""
    if not re.fullmatch(r"[0-9]{5}\.mp4", video.name, re.IGNORECASE) or not video.is_file():
        raise ValueError("Expected a local five-digit V3C MP4 filename")
    if not re.fullmatch("[a-fA-F0-9]{64}", expected):
        raise ValueError("Expected the 64-digit SHA-256 of the selected MP4")
    with video.open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != expected.lower():
            raise ValueError("MP4 SHA-256 mismatch")


def fine_previews(
    video: Path, centers: set[int], *, seek: bool
) -> dict[int, tuple[int, str]]:
    """Bound the grid to three paths of up to twenty steps, with exact centers."""
    if not 1 <= len(centers) <= 60:
        raise ValueError("Expected at most 60 distinct center times")
    targets = {t + d for t in centers for d in FINE_OFFSETS if t + d >= 0}
    frames = seek_previews(video, targets, fallback=_decode) if seek else _decode(video)
    return _previews(frames, centers, offsets=FINE_OFFSETS)


def fine_grid(
    center: int, images: dict[int, tuple[int, str]], interval: Sequence[int] | None
) -> list[tuple[int, str]]:
    """Include only actually decoded times inside the selected clip."""
    entries = {}
    for offset in FINE_OFFSETS:
        if center + offset in images:
            ms, data = images[center + offset]
            if interval is None or interval[0] <= ms <= interval[1]:
                entries[ms] = data
    if center not in entries:
        raise ValueError("Missing original frame in review interval")
    return sorted(entries.items())


def _step(
    n: int, phrase: str, center: int, grid: list[tuple[int, str]]
) -> str:
    pictures = []
    for ms, data in grid:
        marker = ' aria-pressed="true"' if ms == center else ' aria-pressed="false"'
        pictures.append(
            f'<button data-ms="{ms}"{marker} title="Step {n} at {_clock(ms)}">'
            f'<img alt="" src="data:image/jpeg;base64,{data}"><time>{_clock(ms)}</time>'
            f'{" · Start" if ms == center else ""}</button>'
        )
    return (
        f'<article data-center="{center}"><h3>{n:02} · {escape(phrase)}</h3>'
        f'<div class="film">{"".join(pictures)}</div></article>'
    )


def write_fine_review(
    video: Path,
    stages: Sequence[str],
    result: dict,
    output: Path,
    *,
    expected_sha256: str,
    seek: bool = False,
) -> None:
    """Export a self-contained local worksheet without modifying any ranking."""
    if output.suffix.lower() != ".html" or output.exists():
        raise ValueError("Choose a new .html path for the review")
    if result["video_id"] != video.stem or result["review_only"] is not True:
        raise ValueError("Expected a review for the selected video")
    paths = result.get("review_options") or result.get("candidates") or [result]
    if not 1 <= len(paths) <= 3 or not 2 <= len(stages) <= 20:
        raise ValueError("Expected 1–3 paths of 2–20 stages")
    if any(len(path["steps"]) != len(stages) for path in paths):
        raise ValueError("Every option must cover every stage")
    verify_video(video, expected_sha256)
    centers = {s["timestamp_ms"] for path in paths for s in path["steps"]}
    images = fine_previews(video, centers, seek=seek)
    sections = []
    for i, path in enumerate(paths, 1):
        steps = []
        for n, (phrase, step) in enumerate(zip(stages, path["steps"], strict=True), 1):
            t = step["timestamp_ms"]
            grid = fine_grid(t, images, result.get("repeat_ms"))
            steps.append(_step(n, phrase, t, grid))
        sections.append(
            f'<section><h2>Option {i}</h2>{"".join(steps)}'
            '<footer><button class="reset">Restore original</button>'
            '<output aria-live="polite"></output></footer></section>'
        )
    template = Path(__file__).with_name("vbs_fine_review.html").read_text(encoding="utf-8")
    # Only the fixed local viewer code is executable, even when the query contains HTML.
    script = template.split("<script>")[1].split("</script>")[0]
    digest = base64.b64encode(hashlib.sha256(script.encode()).digest()).decode("ascii")
    html = Template(template).substitute(
        digest=digest,
        video=escape(video.stem),
        span=int(result["max_span_ms"]),
        sections="".join(sections),
    )
    verify_video(video, expected_sha256)
    with output.open("x", encoding="utf-8") as file:
        file.write(html)
