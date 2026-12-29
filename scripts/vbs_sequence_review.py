"""Write a self-contained sequence comparison with real frames and no network access."""

from __future__ import annotations

import base64
from collections.abc import Iterable, Iterator, Sequence
from html import escape
from io import BytesIO
from pathlib import Path
from string import Template
from typing import Any

_OFFSETS = (-1000, -500, 0, 500, 1000)
_NAMES = {
    "indexed": "Indexed shots",
    "gap-fill": "Gap fill",
    "local": "Local frames",
    "local-compact": "Short sequence",
    "local-spaced": "Spaced sequence",
    "local-4hz": "Local frames · 4 Hz",
    "uniform": "Full timeline",
}


def _decode(video: Path) -> Iterator[tuple[int, Any]]:
    try:
        import av
    except ImportError as exc:
        raise RuntimeError("PyAV is required to preview the local video") from exc
    with av.open(str(video), metadata_errors="ignore") as media:
        if not media.streams.video:
            raise ValueError("MP4 has no video track")
        stream = media.streams.video[0]
        stream.thread_count = 1
        for frame in media.decode(stream):
            if frame.pts is not None:
                yield round(frame.pts * frame.time_base * 1000), frame


def _previews(
    frames: Iterable[tuple[int, Any]], centers: set[int], *, offsets: Sequence[int] = _OFFSETS
) -> dict[int, tuple[int, str]]:
    """Require exact centers. At offsets accept the next frame within 125 ms."""
    pending = sorted({t + d for t in centers for d in offsets if t + d >= 0}, reverse=True)
    images = {}
    for ms, frame in frames:
        if not pending:
            break
        encoded = None
        while pending and pending[-1] <= ms:
            t = pending.pop()
            if ms - t > (0 if t in centers else 125):
                continue
            if encoded is None:
                with frame.to_image() as image, BytesIO() as data:
                    image.thumbnail((512, 288))
                    image.save(data, format="JPEG", quality=85)
                    encoded = base64.b64encode(data.getvalue()).decode("ascii")
            images[t] = (ms, encoded)
    if centers.difference(images):
        raise ValueError("A suggested timestamp is missing from this MP4. Check the video clock")
    return images


def _clock(ms: int) -> str:
    minutes, rest = divmod(ms, 60_000)
    return f"{minutes:02d}:{rest // 1000:02d}.{rest % 1000:03d}"


def _card(step: dict, phrase: str, images: dict[int, tuple[int, str]]) -> str:
    t = step["timestamp_ms"]
    index = int(step["stage_index"])
    pictures = []
    for i, offset in enumerate(_OFFSETS):
        if t + offset in images:
            ms, data = images[t + offset]
            item = (
                f'<img alt="Step {index} at {_clock(ms)}" src="data:image/jpeg;base64,{data}">'
                f"<time>{_clock(ms)}</time>"
            )
        else:
            item = "<span>Frame unavailable</span>"
        pictures.append(f'<div class="frame f{i}">{item}</div>')
    source = "Shot" if step["source"] == "indexed" else "Sample"
    return (
        f"<figure>{''.join(pictures)}<figcaption><b>{index:02d}</b>"
        f"<div>{escape(phrase)}<small>{source} · {_clock(t)}</small></div></figcaption></figure>"
    )


def write_review(
    video: Path, stages: Sequence[str], result: dict, output: Path, *, seek: bool = False
) -> None:
    """Create a new local HTML file from one refine() result. Never overwrite a file."""
    if output.suffix.lower() != ".html" or output.exists():
        raise ValueError("Choose a new .html path for the review")
    if result["video_id"] != video.stem or result["review_only"] is not True:
        raise ValueError("Expected a review for the selected video")
    options = result.get("review_options") or result.get("candidates") or [result]
    paths = [option["steps"] for option in options]
    if any(len(path) != len(stages) for path in paths):
        raise ValueError("Every option must cover every stage")
    centers = {s["timestamp_ms"] for path in paths for s in path}
    if seek:
        from scripts.vbs_sequence_decode import seek_previews

        targets = {t + d for t in centers for d in _OFFSETS if t + d >= 0}
        frames = seek_previews(video, targets, fallback=_decode)
    else:
        frames = _decode(video)
    images = _previews(frames, centers)
    sections = []
    for i, (option, path) in enumerate(zip(options, paths, strict=True), 1):
        method = option.get("sampling", result.get("sampling", "uniform"))
        span = path[-1]["timestamp_ms"] - path[0]["timestamp_ms"]
        cards = "".join(_card(s, text, images) for s, text in zip(path, stages, strict=True))
        sections.append(
            f"<section><h2><b>{i:02d}</b>{_NAMES[method]}"
            f'<small>{span / 1000:.3f} s</small></h2><div class="steps">{cards}</div></section>'
        )
    template = Path(__file__).with_name("vbs_sequence_review.html")
    html = Template(template.read_text(encoding="utf-8")).substitute(
        video=escape(video.stem),
        stages=len(stages),
        options=len(options),
        sections="".join(sections),
    )
    with output.open("x", encoding="utf-8") as file:
        file.write(html)
