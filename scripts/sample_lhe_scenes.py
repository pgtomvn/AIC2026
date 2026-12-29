"""Build private LHE scene and uniform sidecars alongside the existing 24 anchors."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
import tempfile
from collections import deque
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import Any, BinaryIO, Iterator

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.prepare_lhe_keyframes import _persist, sample_indices
from scripts.review_lhe_window import _direct, _expected

_CELLS = 24
_GRID = 5 * _CELLS
_MIN_DELTA = 8  # Mean absolute RGB change on a 0..255 scale.


def _check_anchors(root: Path, video: str, metadata: dict, anchors: list[int], step: int) -> str:
    path = _direct(root / "keyframes" / f"{video}.json")
    if not 0 < path.stat().st_size <= 1 << 20:
        raise ValueError("Invalid anchor manifest size")
    raw = path.read_bytes()
    record = json.loads(raw)
    if not isinstance(record, dict) or any(record.get(k) != v for k, v in metadata.items()):
        raise ValueError("Anchor metadata differs from the verified video")
    frames = record.get("frames", [])
    if not isinstance(frames, list) or len(frames) != _CELLS:
        raise ValueError("Expected the 24 original LHE anchors")
    for number, (idx, item) in enumerate(zip(anchors, frames, strict=True), 1):
        name = f"{number:05d}.webp"
        image = _direct(path.parent / video / name)
        if (
            not isinstance(item, dict)
            or item.get("file") != name
            or type(item.get("source_frame_idx")) is not int
            or item.get("source_frame_idx") != idx
            or type(item.get("pts")) is not int
            or item.get("pts") != idx * step
            or not 0 < image.stat().st_size <= 2 << 20
            or item.get("sha256") != hashlib.sha256(image.read_bytes()).hexdigest()
        ):
            raise ValueError(f"Unexpected anchor or SHA-256 mismatch at {number}")
    return hashlib.sha256(raw).hexdigest()


def _small(frame: Any, track: Any, step: int) -> int:
    if (
        frame.is_corrupt
        or frame.time_base != track.time_base
        or frame.pts is None
        or frame.pts % step
        or not 0 <= frame.pts // step < track.frames
        or not (0 < frame.width <= 480 and 0 < frame.height <= 480)
    ):
        raise ValueError("Invalid LHE small frame or presentation timestamp")
    return frame.pts // step


def _thumbnail(frame: Any) -> Any:
    return frame.reformat(width=48, height=27, format="rgb24").to_ndarray().astype("int16")


def _peaks(media: Any, track: Any, step: int) -> dict[int, tuple[float, int, int]]:
    """Check every packet PTS while decoding only random-access frames."""
    seen = bytearray(track.frames)
    track.codec_context.skip_frame = "NONKEY"
    peaks = {}
    previous = None
    last = -1
    for packet in media.demux(track):
        if packet.size:
            pts = packet.pts
            if pts is None or pts % step or not 0 <= pts // step < len(seen) or seen[pts // step]:
                raise ValueError("Invalid or duplicate packet timestamp")
            seen[pts // step] = 1
        for frame in packet.decode():
            i = _small(frame, track, step)
            if i <= last:
                raise ValueError("Unordered presentation clock")
            rgb = _thumbnail(frame)
            if previous is not None:
                cell = i * _CELLS // track.frames
                delta = float(abs(rgb - previous).mean())
                if delta > peaks.get(cell, (0,))[0]:
                    peaks[cell] = (delta, last, i)
            last, previous = i, rgb
    if not all(seen) or previous is None:
        raise ValueError("Incomplete packet clock or missing random-access frames")
    track.codec_context.skip_frame = "DEFAULT"
    return peaks


def _decode(media: Any, track: Any, step: int, start: int, end: int) -> Iterator[tuple[int, Any]]:
    media.seek(start * step, stream=track, backward=True, any_frame=False)
    last = None
    for frame in media.decode(track):
        i = _small(frame, track, step)
        if (last is None and not start - 600 <= i <= start) or (last is not None and i != last + 1):
            raise ValueError("Seek missed the requested frame or skipped a timestamp")
        last = i
        if i >= start:
            yield i, frame
        if i == end:
            return
    raise ValueError("Incomplete decode")


def _select(media: Any, track: Any, step: int, grid: list[int]) -> tuple[set[int], set[int], int]:
    """Keep both outer fifths and the existing center, adapt the inner pair."""
    peaks = _peaks(media, track, step)
    uniform = set(grid) - set(grid[2::5])
    scene = set(uniform)
    lag = max(1, round(track.average_rate / 4))
    adapted = 0
    for cell, (coarse, left, right) in peaks.items():
        if coarse < _MIN_DELTA:
            continue
        start = max(left - lag, right - round(2 * track.average_rate), 0)
        end = min(track.frames - 1, right + lag)
        window = deque(maxlen=lag)
        base = cell * 5
        fixed = set(grid[base : base + 5 : 2])
        best, pair = 0.0, None
        for i, frame in _decode(media, track, step, start, end):
            rgb = _thumbnail(frame)
            if (
                len(window) == lag
                and (i - lag) * _CELLS // track.frames == cell == i * _CELLS // track.frames
                and not fixed.intersection((i - lag, i))
            ):
                delta = float(abs(rgb - window[0]).mean())
                if delta > best:
                    best, pair = delta, (i - lag, i)
            window.append(rgb)
        if pair and best >= _MIN_DELTA:
            scene.difference_update(grid[base + 1 : base + 4 : 2])
            scene.update(pair)
            adapted += 1
    return scene, uniform, adapted


def _sample(media: Any, root: Path, video: str, digest: str) -> tuple[dict, dict]:
    if len(media.streams.video) != 1:
        raise ValueError("Expected one video stream")
    track = media.streams.video[0]
    track.thread_count = 2
    fps, tb = track.average_rate, track.time_base
    if (
        not fps
        or not 1 <= fps <= 60
        or not tb
        or tb <= 0
        or track.start_time != 0
        or (1 / tb / fps).denominator != 1
    ):
        raise ValueError("Expected a zero-based constant frame rate")
    step = int(1 / tb / fps)
    grid = sample_indices(track.frames, _GRID)
    manifest = dict(
        video_id=video,
        source_sha256=digest,
        time_base=str(tb),
        fps_num=fps.numerator,
        fps_den=fps.denominator,
    )
    parent = _check_anchors(root, video, manifest, grid[2::5], step)
    scene, uniform, adapted = _select(media, track, step, grid)
    if len(scene) != _GRID - _CELLS or scene.intersection(grid[2::5]):
        raise ValueError("Scene sampling violated the frame budget")
    images, rows = {}, []
    for idx in sorted(scene | uniform):
        _, frame = next(_decode(media, track, step, idx, idx))
        with io.BytesIO() as buf, frame.to_image() as image:
            image.save(buf, format="WEBP", quality=85, method=4)
            raw = buf.getvalue()
        name = f"pts-{frame.pts}.webp"
        images[name] = raw
        rows.append(
            dict(
                file=name,
                pts=frame.pts,
                source_frame_idx=idx,
                timestamp_ms=round(frame.pts * tb * 1000),
                sha256=hashlib.sha256(raw).hexdigest(),
                strategies=[
                    key for key, ids in (("scene", scene), ("uniform", uniform)) if idx in ids
                ],
            )
        )
    manifest.update(anchor_manifest_sha256=parent, adapted_cells=adapted, frames=rows)
    return manifest, images


@contextmanager
def verified_source(video: Path, scratch: Path | None = None) -> Iterator[tuple[BinaryIO, str]]:
    """Verify a local MP4 before use. Optionally spool it once on faster storage."""
    expected = _expected(video)
    before = video.stat()
    with ExitStack() as stack:
        original = stack.enter_context(video.open("rb"))
        if scratch is None:
            source = original
            digest = hashlib.file_digest(source, "sha256")
        else:
            if not _direct(scratch).is_dir() or scratch.absolute().is_relative_to(
                video.parent.absolute()
            ):
                raise ValueError("Use a separate existing scratch directory")
            source = stack.enter_context(tempfile.TemporaryFile(dir=scratch))
            digest = hashlib.sha256()
            while chunk := original.read(4 * 1024 * 1024):
                if source.tell() + len(chunk) > before.st_size:
                    raise ValueError("Video grew during verification")
                digest.update(chunk)
                source.write(chunk)
        if digest.hexdigest() != expected:
            raise ValueError("LHE small SHA-256 mismatch")
        source.seek(0)
        yield source, expected
    after = video.stat()
    if (
        before.st_ino != after.st_ino
        or before.st_size != after.st_size
        or before.st_mtime_ns != after.st_mtime_ns
    ):
        raise ValueError("Source changed while sampling")


def sample(root: Path, output: Path, video: str, *, scratch: Path | None = None) -> dict:
    """Verify one local video and its anchors, then write a separate, idempotent sidecar."""
    if "/" in video or "\\" in video or ":" in video:
        raise ValueError("Expected a bare LHE video identifier")
    if _direct(output).absolute().is_relative_to(_direct(root).absolute()):
        raise ValueError("Keep the sidecar outside the input tree")
    if scratch is not None and scratch.absolute().is_relative_to(root.absolute()):
        raise ValueError("Keep scratch storage outside the input tree")
    path = root / "small" / "LHE" / f"{video}.mp4"
    folder = _direct(output / video)
    target = _direct(output / f"{video}.json")
    with verified_source(path, scratch) as (source, expected):
        try:
            import av
        except ImportError as exc:
            raise RuntimeError("Use the local competition environment with PyAV") from exc
        with av.open(source, format="mp4", options={"enable_drefs": "0"}) as media:
            manifest, images = _sample(media, root, video, expected)
    raw = (json.dumps(manifest, indent=2) + "\n").encode()
    if target.exists() and (target.stat().st_size != len(raw) or target.read_bytes() != raw):
        raise ValueError(f"Conflicting sidecar manifest for {video}")
    folder.mkdir(exist_ok=True, parents=True)
    for name, data in images.items():
        _persist(folder / name, data)
    _persist(target, raw)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="Local LHE root")
    parser.add_argument(
        "--output", type=Path, required=True, help="Separate private sidecar directory"
    )
    parser.add_argument("--videos", nargs="+", required=True)
    parser.add_argument(
        "--scratch", type=Path, help="Existing local directory to buffer one verified MP4 at a time"
    )
    args = parser.parse_args()
    for video in dict.fromkeys(args.videos):
        report = sample(args.root, args.output, video, scratch=args.scratch)
        print(
            video,
            len(report["frames"]),
            "unique new images,",
            report["adapted_cells"],
            "adapted cells",
            flush=True,
        )


if __name__ == "__main__":
    main()
