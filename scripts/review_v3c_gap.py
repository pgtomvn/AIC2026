"""Review unindexed moments between T-11 keyframes from one local V3C small MP4."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import sys
from fractions import Fraction
from pathlib import Path
from typing import Any, BinaryIO

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.v3c_detail import MAX_BYTES, MAX_PIXELS, local

_MAX_SAMPLES = 1800
_MAX_OUTPUT = 64 * 1024**2


def _anchors(raw: bytes, vid: str) -> dict[int, int]:
    doc = json.loads(raw)
    if (
        not isinstance(doc, dict)
        or doc.get("video_id") != vid
        or doc.get("source") != f"/V3C/small/{vid}.mp4"
        or doc.get("max_width") != 384
        or not isinstance(doc.get("shots"), list)
        or len(doc["shots"]) < 2
        or type(doc.get("n_msb")) is not int
        or doc.get("n_msb") != len(doc["shots"])
    ):
        raise ValueError("Expected a complete matching T-11 manifest")
    anchors = {}
    last_pts = last_ms = -1
    for i, row in enumerate(doc["shots"], 1):
        if not isinstance(row, dict) or not isinstance(row.get("file"), str):
            raise ValueError("Invalid T-11 shot")
        match = re.fullmatch(rf"{vid}_(0|[1-9][0-9]{{0,18}})\.webp", row["file"])
        start, ms, end = (row.get(k) for k in ("start_ms", "frame_ms", "end_ms"))
        if not (
            match
            and type(row.get("shot")) is int
            and row.get("shot") == i
            and row.get("inside") is True
            and all(type(t) is int for t in (start, ms, end))
            and 0 <= start <= ms <= end
            and ms > last_ms
            and int(match[1]) > last_pts
        ):
            raise ValueError("Invalid T-11 anchor or timeline")
        last_pts, last_ms = int(match[1]), ms
        anchors[last_pts] = ms
    return anchors


def _grid(anchors: dict[int, int]) -> list[tuple[int, int, int]]:
    ticks = list(anchors.values())
    targets = []
    for left, right in zip(ticks, ticks[1:]):
        if right - left > 2000:
            first = ((left + 500) // 1000) * 1000 + 500
            for tick in range(first, right, 1000):
                if len(targets) >= _MAX_SAMPLES:
                    raise ValueError("Too many gap samples")
                targets.append((tick, left, right))
    return targets


def _preview(frame: Any) -> bytes:
    # Reproduce the T-11 resize and WebP encoder, including sources already <=384 px.
    with frame.to_image() as rgb, io.BytesIO() as data:
        if rgb.width > 384:
            with rgb.resize((384, round(rgb.height * 384 / rgb.width))) as small:
                small.save(data, "WEBP", quality=80, method=4)
        else:
            rgb.save(data, "WEBP", quality=80, method=4)
        return data.getvalue()


def _scan(
    source: BinaryIO, folder: Path, vid: str, anchors: dict[int, int], images: dict[str, bytes]
) -> dict:
    try:
        import av
    except ImportError as exc:
        raise RuntimeError("PyAV is required. Use the local competition runtime.") from exc

    targets = _grid(anchors)
    rows = []
    verified = set()
    pos = used = 0
    previous = None
    with av.open(
        source, format="mp4", options={"enable_drefs": "0"}, metadata_errors="ignore"
    ) as media:
        if len(media.streams.video) != 1:
            raise ValueError("Expected a single video stream")
        stream = media.streams.video[0]
        stream.thread_count = 1
        if not stream.time_base or stream.time_base <= 0:
            raise ValueError("Invalid presentation clock")
        base = Fraction(stream.time_base)
        scale = base * 1000
        for count, frame in enumerate(media.decode(stream), 1):
            if (
                count > 250_000
                or frame.is_corrupt
                or frame.pts is None
                or frame.pts < 0
                or frame.time_base != base
                or (previous is not None and frame.pts <= previous.pts)
                or not 0 < frame.width * frame.height <= MAX_PIXELS
            ):
                raise ValueError("Invalid or unbounded decoded frame sequence")
            stamp = frame.pts * scale
            if frame.pts in anchors:
                canonical = local(folder / vid / f"{vid}_{frame.pts}.webp")
                if (
                    round(stamp) != anchors[frame.pts]
                    or not canonical.is_file()
                    or not 0 < canonical.stat().st_size <= MAX_BYTES
                    or canonical.read_bytes() != _preview(frame)
                ):
                    raise ValueError(f"Anchor mismatch at PTS {frame.pts}")
                verified.add(frame.pts)
            while pos < len(targets) and targets[pos][0] <= stamp:
                tick, left, right = targets[pos]
                pos += 1
                if previous is None:
                    raise ValueError("Missing frame before sample")
                # Use the original clock, including on variable frame rate sources.
                candidate = previous if tick - previous.pts * scale <= stamp - tick else frame
                pts = candidate.pts
                ms = round(pts * scale)
                if not left < ms < right or (rows and ms == rows[-1]["timestamp_ms"]):
                    continue
                name = f"{vid}_{pts}.webp"
                payload = _preview(candidate)
                used += len(payload)
                if used > _MAX_OUTPUT:
                    raise ValueError("WebP output exceeds budget")
                images[name] = payload
                rows.append(
                    dict(
                        file=name,
                        pts=pts,
                        timestamp_ms=ms,
                        grid_ms=tick,
                        bounds_ms=[left, right],
                        sha256=hashlib.sha256(payload).hexdigest(),
                    )
                )
            previous = frame
            if len(verified) == len(anchors):
                break
        if verified != anchors.keys() or pos != len(targets):
            raise ValueError("Missing T-11 anchor or incomplete gap coverage")
    return dict(
        time_base=str(base),
        verified_anchors=len(verified),
        grid_points=len(targets),
        webp_bytes=used,
        frames=rows,
    )


def _save(output: Path, report: dict, images: dict[str, bytes]) -> None:
    files = {"manifest.json": json.dumps(report, indent=2).encode(), **images}
    if output.exists():
        if not output.is_dir():
            raise ValueError("Expected a dedicated output folder")
        for name, data in files.items():
            path = local(output / name)
            if not path.is_file() or path.stat().st_size != len(data) or path.read_bytes() != data:
                raise ValueError("Existing gap review differs or is incomplete")
        return
    output.mkdir()
    # Only a complete review gets a manifest.
    for name in (*images, "manifest.json"):
        with (output / name).open("xb") as f:
            f.write(files[name])


def review(video: Path, manifest: Path, sha256: str, *, output: Path | None = None) -> dict:
    """Verify the MP4 and every anchor before exposing any supplemental frame."""
    video, manifest = local(video), local(manifest)
    if output is not None:
        output = local(output)
    if not (
        re.fullmatch(r"[0-9]{5}\.mp4", video.name)
        and re.fullmatch(r"[0-9a-fA-F]{64}", sha256)
        and manifest.name == video.stem + ".json"
        and manifest.is_file()
        and 0 < manifest.stat().st_size <= 4 * 1024**2
        and video.is_file()
        and 0 < video.stat().st_size <= 512 * 1024**2
    ):
        raise ValueError("Expected a local V3C small MP4, matching T-11 JSON and SHA-256")
    raw = manifest.read_bytes()
    anchors = _anchors(raw, video.stem)
    images: dict[str, bytes] = {}
    before = video.stat()
    with video.open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != sha256.lower():
            raise ValueError("MP4 SHA-256 mismatch")
        source.seek(0)
        report = _scan(source, manifest.parent, video.stem, anchors, images)
    after = video.stat()
    if (before.st_ino, before.st_mtime_ns, before.st_size) != (
        after.st_ino,
        after.st_mtime_ns,
        after.st_size,
    ) or raw != manifest.read_bytes():
        raise ValueError("Source changed during inspection")
    report.update(
        video_id=video.stem,
        source_sha256=sha256.lower(),
        manifest_sha256=hashlib.sha256(raw).hexdigest(),
        review_only=True,
    )
    if output is not None:
        _save(output, report, images)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--sha256", required=True, help="Expected SHA-256 of the local MP4")
    parser.add_argument(
        "--output", type=Path, help="Optional dedicated folder for private WebP review"
    )
    try:
        print(json.dumps(review(**vars(parser.parse_args()))))
    except (ValueError, RuntimeError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
