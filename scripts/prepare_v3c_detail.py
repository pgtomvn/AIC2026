"""Prepare verified higher-resolution browser frames from one local T-11 MP4."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import sys
from collections.abc import Iterator
from itertools import islice
from pathlib import Path
from typing import Any

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.v3c_detail import MAX_BYTES, MAX_PIXELS, filename, local, replay

BUDGET = 64 * 1024 * 1024
COUNT = 128


def decode(video: Path) -> Iterator[tuple[int, int, Any]]:
    """Decode a local MP4 only, without network protocols or external references."""
    try:
        import av
    except ImportError as exc:
        raise RuntimeError("PyAV is required. Use the local competition runtime.") from exc
    with video.open("rb") as f, av.open(f, format="mp4", options={"enable_drefs": "0"}) as media:
        if not media.streams.video:
            raise ValueError("Expected a video stream")
        stream = media.streams.video[0]
        stream.thread_count = 1
        for frame in media.decode(stream):
            if frame.pts is not None:
                if frame.width * frame.height > MAX_PIXELS:
                    raise ValueError("Source exceeds pixel limit")
                yield frame.pts, round(frame.pts * frame.time_base * 1000), frame


def prepare(
    video: Path,
    manifest: Path,
    output: Path,
    limit: int = 32,
    max_bytes: int = BUDGET,
    *,
    start_ordinal: int = 1,
) -> dict:
    """Validate a bounded range of shots, then create only missing files."""
    if not (1 <= limit <= COUNT and 1 <= max_bytes <= BUDGET):
        raise ValueError("Invalid count or byte budget")
    video, manifest, output = map(local, (video, manifest, output))
    vid = video.stem
    if not (
        re.fullmatch(r"[0-9]{5}\.mp4", video.name)
        and manifest.name == f"{vid}.json"
        and video.is_file()
        and manifest.is_file()
        and manifest.stat().st_size <= 4 * 1024 * 1024
    ):
        raise ValueError("Expected matching local 5-digit MP4 and T-11 JSON")
    raw = manifest.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    meta = json.loads(raw)
    if not (
        meta["video_id"] == vid
        and meta["source"] == f"/V3C/small/{vid}.mp4"
        and meta["max_width"] == 384
        and isinstance(meta["shots"], list)
        and meta["shots"]
    ):
        raise ValueError("Incompatible T-11 manifest")
    if type(start_ordinal) is not int or not 1 <= start_ordinal <= len(meta["shots"]):
        raise ValueError("Start ordinal is outside the manifest")
    start = start_ordinal - 1
    chosen = meta["shots"][start : start + limit]
    slots = {}
    for n, shot in enumerate(chosen, start_ordinal):
        file, ms = shot["file"], shot["frame_ms"]
        m = re.fullmatch(rf"{vid}_([0-9]{{1,19}})\.webp", file)
        if not (m and type(ms) is int and 0 <= shot["start_ms"] <= ms <= shot["end_ms"]):
            raise ValueError("Invalid T-11 shot")
        path = local(manifest.parent / vid / file)
        if not path.is_file() or not 0 < path.stat().st_size <= MAX_BYTES:
            raise ValueError("Invalid canonical file")
        expected = hashlib.sha256(path.read_bytes()).hexdigest()
        slots.setdefault(int(m[1]), []).append(
            (ms, expected, filename(file, ms, n, digest, expected))
        )
    existing = list(islice(output.iterdir(), COUNT + 1)) if output.exists() else []
    if len(existing) > COUNT or any(not local(p).is_file() for p in existing):
        raise ValueError("Expected a dedicated, bounded output folder")
    used = sum(p.stat().st_size for p in existing)
    if used > max_bytes:
        raise ValueError("Existing folder exceeds budget")
    pending = {}
    for pts, ts, frame in decode(video):
        if pts not in slots:
            continue
        pic = frame.to_image()
        actual = replay(pic)
        buf = io.BytesIO()
        pic.save(buf, format="PNG")
        data = buf.getvalue()
        for ms, expected, name in slots.pop(pts):
            if ts != ms or actual != expected:
                raise ValueError(f"Timestamp or WebP mismatch at PTS {pts}")
            target = local(output / name)
            if target.exists():
                if target.read_bytes() != data:
                    raise ValueError("Existing sidecar differs")
                continue
            used += len(data)
            if used > max_bytes or len(data) > MAX_BYTES or len(existing) + len(pending) >= COUNT:
                raise ValueError("Sidecar budget exceeded")
            pending[target] = data
        if not slots:
            break
    if slots:
        raise ValueError("Missing exact PTS")
    output.mkdir(parents=True, exist_ok=True)
    for target, data in pending.items():
        with target.open("xb") as dest:
            dest.write(data)
    return {
        "video": vid,
        "verified": len(chosen),
        "created": len(pending),
        "folder_bytes": used,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("video", "manifest", "output"):
        parser.add_argument("--" + arg, required=True, type=Path)
    parser.add_argument("--start-ordinal", type=int, default=1, help="First shot, counting from 1")
    parser.add_argument("--limit", type=int, default=32)
    parser.add_argument("--max-bytes", type=int, default=BUDGET)
    try:
        print(json.dumps(prepare(**vars(parser.parse_args()))))
    except (ValueError, KeyError, TypeError, OSError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
