"""Seek to local H.264 windows on the original presentation clock, offline only."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections.abc import Callable, Iterator, Sequence
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


class _SequentialOnly(Exception):
    """Unknown packet layout. Raised only before any frame is delivered."""


def _is_idr(packet: bytes, prefix: int) -> bool:
    """MP4 AVC uses length-prefixed NAL units. A sync flag alone can mean an open GOP."""
    offset = 0
    while offset + prefix < len(packet):
        size = int.from_bytes(packet[offset : offset + prefix], "big")
        offset += prefix
        if size < 1 or offset + size > len(packet):
            return False
        kind = packet[offset] & 31
        if 1 <= kind <= 5:
            return kind == 5
        offset += size
    return False


def _clock(media: Any, stream: Any) -> tuple[list[int], list[int]]:
    """Read compressed packets once, including the tail. B-frames can reorder PTS."""
    header = stream.codec_context.extradata
    if (
        stream.name != "h264"
        or not header
        or len(header) < 5
        or header[0] != 1
        or not stream.time_base
        or not stream.frames
    ):
        raise _SequentialOnly
    prefix = (header[4] & 3) + 1
    pts, keys = [], []
    for packet in media.demux(stream):
        if not packet.size:
            continue  # decoder flush
        if packet.is_corrupt:
            raise ValueError("Corrupt MP4 packet")
        if packet.pts is None or packet.is_discard:
            raise _SequentialOnly
        pts.append(packet.pts)
        if packet.is_keyframe and _is_idr(bytes(packet), prefix):
            keys.append(packet.pts)
    if len(pts) != stream.frames:
        raise ValueError("Incomplete MP4 packet table. Check for a truncated video")
    pts.sort()
    keys.sort()
    if not keys or keys[0] != pts[0] or len(pts) != len(set(pts)):
        raise _SequentialOnly
    return pts, keys


def _ranges(
    pts: list[int], keys: list[int], scale: Fraction, selected: list[int]
) -> Iterator[tuple[int, int]]:
    """Merge close samples and those sharing a preceding independent frame."""
    start = end = None
    for i in selected:
        key = keys[bisect_right(keys, pts[i]) - 1]
        if start is None:
            start = bisect_left(pts, key)
        elif key > pts[end] and (pts[i] - pts[end]) * scale > 1250:
            yield start, end
            start = bisect_left(pts, key)
        end = i
    if start is not None:
        yield start, end


def _selected(
    path: Path, select: Callable[[list[int], Fraction], list[int]]
) -> Iterator[tuple[int, Any]]:
    try:
        import av
    except ImportError as exc:
        raise RuntimeError("PyAV is required. Use the local competition runtime.") from exc
    with av.open(str(path), metadata_errors="ignore") as media:
        if not media.streams.video:
            raise ValueError("MP4 has no video track")
        stream = media.streams.video[0]
        stream.thread_count = 1
        pts, keys = _clock(media, stream)
        scale = stream.time_base * 1000
        selected = select(pts, scale)
        wanted = set(selected)
        for start, end in _ranges(pts, keys, scale, selected):
            media.seek(pts[start], stream=stream, backward=True, any_frame=False)
            # On VFR sources the demuxer may land on an earlier IDR. Decode
            # from that point and suppress overlap with the previous range.
            i = None
            for frame in media.decode(stream):
                if i is None:
                    if not frame.key_frame or frame.pts not in keys or frame.pts > pts[start]:
                        raise ValueError("Unexpected seek position. Retry sequentially")
                    i = bisect_left(pts, frame.pts)
                if frame.pts != pts[i] or frame.time_base != stream.time_base or frame.is_corrupt:
                    raise ValueError("Unexpected frame after seek. Retry sequentially")
                if i >= start and i in wanted:
                    yield round(pts[i] * scale), frame
                if i == end:
                    break
                i += 1
            else:
                raise ValueError("Missing frames after seek. Check the MP4")


def seek_local(
    path: Path,
    indexed: Sequence[int],
    windows: Sequence[tuple[int, int]],
    interval: int,
    sample_budget: int | None,
    *,
    fallback: Callable[..., Iterator[tuple[int, Image.Image]]],
) -> Iterator[tuple[int, Image.Image]]:
    """Match the sequential sampling grid before limiting the new frame budget."""

    def select(pts: list[int], scale: Fraction) -> list[int]:
        occupied = set(indexed) if sample_budget is not None else set()
        available = []
        boundary = min(500, interval)
        last = None
        for i, stamp in enumerate(pts):
            # Compare before rounding, including on VFR material.
            if stamp * scale.numerator < boundary * scale.denominator:
                continue
            ms = stamp * scale
            if ms - boundary >= interval:
                raise ValueError("Video has missing timestamps or a shifted start")
            last = round(ms)
            if last not in occupied and any(a <= last <= b for a, b in windows):
                available.append(i)
            boundary += interval
        if last is None or indexed[-1] > last + 1500:
            raise ValueError(
                "Insufficient video coverage. Check the MP4 against the indexed timeline"
            )
        if sample_budget is None or sample_budget >= len(available):
            return available
        return [available[i] for i in np.linspace(0, len(available) - 1, sample_budget, dtype=int)]

    try:
        for t, frame in _selected(path, select):
            yield t, frame.to_image()
    except _SequentialOnly:
        yield from fallback(path, indexed, windows, interval, sample_budget)


def seek_previews(
    path: Path, targets: set[int], *, fallback: Callable[[Path], Iterator[tuple[int, Any]]]
) -> Iterator[tuple[int, Any]]:
    """Feed the first rounded PTS at or after each preview target to the usual checks."""

    def select(pts: list[int], scale: Fraction) -> list[int]:
        chosen = set()
        for target in targets:
            i = bisect_left(pts, target, key=lambda stamp: round(stamp * scale))
            if i < len(pts):
                chosen.add(i)
        return sorted(chosen)

    try:
        yield from _selected(path, select)
    except _SequentialOnly:
        yield from fallback(path)
