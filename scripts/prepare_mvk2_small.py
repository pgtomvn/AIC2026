"""Create missing MVK2 1 Hz manifests or a subsecond MVK1 midpoint from local small videos."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.ingest.mvk_small import catalog as _catalog
from src.ingest.mvk_small import check_short_metadata, verified_mp4
from src.ingest.mvk_small import direct as _direct
from src.ingest.mvk_small import parts as _parts


def _decode(
    media: Any, video: str, digest: str, *, midpoint: bool = False
) -> tuple[dict, dict[str, bytes]]:
    _, stem = _parts(video)
    if len(media.streams.video) != 1:
        raise ValueError("Expected one video stream")
    stream = media.streams.video[0]
    stream.thread_count = 2
    rate, tb = stream.average_rate, stream.time_base
    if (
        not rate
        or not 1 <= rate <= 60
        or not tb
        or tb <= 0
        or stream.start_time != 0
        or (1 / tb / rate).denominator != 1
        or not 1 <= stream.frames <= 36_000
        or stream.frames / rate > 600
        or not 0 < stream.width <= 480
        or not 0 < stream.height <= 480
    ):
        raise ValueError(f"Unsupported MVK small clock, size or duration: {video}")
    if midpoint and stream.frames / rate >= 1:
        raise ValueError("MVK1 midpoint requires less than one second")
    step = int(1 / tb / rate)
    if stream.duration != stream.frames * step:
        raise ValueError("Duration and presentation clock disagree")
    images = {}
    rows = []
    decoded = 0
    for idx, frame in enumerate(media.decode(stream)):
        if (
            frame.is_corrupt
            or frame.pts != idx * step
            or frame.time_base != tb
            or (frame.width, frame.height) != (stream.width, stream.height)
            or idx >= stream.frames
        ):
            raise ValueError(f"Bad frame or irregular presentation timestamp at {video}/{idx}")
        decoded += 1
        t = frame.pts * tb
        selected = idx == stream.frames // 2 if midpoint else t >= len(rows)
        if not selected:
            continue
        fid = f"{len(rows) + 1:05d}"
        name = f"{video}.jpg" if midpoint else f"{stem}_small_{fid}.jpg"
        with frame.to_image() as image, io.BytesIO() as out:
            image.save(out, format="JPEG", quality=90)
            raw = out.getvalue()
        images[name] = raw
        rows.append(
            dict(
                id=fid,
                file=name,
                time_ms=round(t * 1000),
                frame_idx=idx,
                pts=frame.pts,
                sha256=hashlib.sha256(raw).hexdigest(),
            )
        )
    if decoded != stream.frames:
        raise ValueError(f"Incomplete decode: {video}")
    manifest = dict(
        video_id=video,
        source_variant="small",
        source_file=f"{video}.mp4",
        source_sha256=digest,
        time_base=str(tb),
        source_frames=decoded,
        duration_s=float(stream.duration * tb),
        fps=float(rate),
        fps_num=rate.numerator,
        fps_den=rate.denominator,
        width=stream.width,
        height=stream.height,
    )
    if not midpoint:
        manifest["sample_fps"] = 1.0
    manifest["frames"] = rows
    if midpoint:
        manifest["sampling"] = "midpoint"
    return manifest, images


def _publish_new(source: Path, target: Path) -> None:
    """Atomically create a new name, including when another writer races us."""
    if os.name == "nt":
        # Windows rename rejects existing destinations, POSIX rename replaces them.
        source.rename(target)
    else:
        os.link(source, target)


def _publish(folder: Path, stem: str, manifest: dict, images: dict[str, bytes]) -> None:
    """Publish without replacing files. Expose JSON only after all images exist."""
    folder.mkdir(parents=True, exist_ok=True)
    _direct(folder)
    name = f"{stem}.json"
    with tempfile.TemporaryDirectory(dir=folder) as scratch:
        tmp = Path(scratch)
        pending = []
        for file, raw in images.items():
            target = _direct(folder / file)
            if target.exists():
                if (
                    not target.is_file()
                    or target.stat().st_size != len(raw)
                    or target.read_bytes() != raw
                ):
                    raise ValueError(f"Conflicting image: {target.name}")
                continue
            (tmp / file).write_bytes(raw)
            pending.append(file)
        (tmp / name).write_bytes((json.dumps(manifest, indent=1) + "\n").encode())
        for file in (*pending, name):
            _publish_new(tmp / file, folder / file)


def prepare(root: Path, video: str, *, write: bool = False) -> dict:
    """Check one missing MVK2 source and optionally add its frames to the MVK tree."""
    return _prepare(root, video, _catalog(root, "MVK2"), write)


def _prepare(root: Path, video: str, catalog: dict[str, str], write: bool) -> dict:
    location, stem = _parts(video)
    if video not in catalog:
        raise ValueError(f"Not in MVK2 small checksum catalog: {video}")
    folder = _direct(root / "mvk2" / location)
    target = _direct(folder / f"{stem}.json")
    if target.exists():
        if not target.is_file():
            raise ValueError("Invalid manifest path")
        return dict(video=video, status="skipped")
    digest = catalog[video]
    payload = verified_mp4(root, "MVK2", video, digest)
    manifest, images = _extract(payload, video, digest)
    if write:
        _publish(folder, stem, manifest, images)
    return dict(
        video=video,
        status="written" if write else "dry-run",
        images=len(images),
        image_bytes=sum(map(len, images.values())),
        source_sha256=digest,
    )


def _extract(
    payload: bytes, video: str, digest: str, *, midpoint: bool = False
) -> tuple[dict, dict[str, bytes]]:
    try:
        import av
    except ImportError as exc:
        raise RuntimeError("Use the local competition runtime with PyAV") from exc
    with av.open(io.BytesIO(payload), format="mp4", options={"enable_drefs": "0"}) as media:
        return _decode(media, video, digest, midpoint=midpoint)


def prepare_mvk1_short(root: Path, video: str, *, write: bool = False) -> dict:
    """Add an isolated midpoint for a short clip with no official frame selection."""
    location, stem = _parts(video)
    original = _direct(root / "information" / "metadata" / location / f"{stem}.json")
    if not original.is_file() or original.stat().st_size > 1 << 20:
        raise ValueError("Missing or oversized MVK1 metadata")
    raw = original.read_bytes()
    meta = json.loads(raw)
    if not isinstance(meta, dict):
        raise ValueError("Invalid MVK1 metadata")
    duration, fps = check_short_metadata(video, meta)
    folder = _direct(root / "small-keyframes" / "MVK1")
    target = _direct(folder / f"{video}.json")
    if target.exists():
        if not target.is_file():
            raise ValueError("Invalid manifest path")
        return dict(video=video, status="skipped")
    digest = _catalog(root, "MVK1").get(video)
    if not digest:
        raise ValueError("Not in MVK1 small checksum catalog")
    payload = verified_mp4(root, "MVK1", video, digest)
    manifest, images = _extract(payload, video, digest, midpoint=True)
    if abs(duration - manifest["duration_s"]) > 0.005 or abs(fps - manifest["fps"]) > 0.01:
        raise ValueError("MVK1 metadata and small video disagree")
    manifest["metadata_sha256"] = hashlib.sha256(raw).hexdigest()
    if write:
        _publish(folder, video, manifest, images)
    return dict(
        video=video,
        status="written" if write else "dry-run",
        images=len(images),
        image_bytes=sum(map(len, images.values())),
        **manifest,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path, help="Local MVK root containing small/")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--videos", nargs="+")
    group.add_argument("--all-missing", action="store_true", help="All missing MVK2 manifests")
    group.add_argument("--mvk1-short", metavar="VIDEO", help="One subsecond MVK1 video ID")
    parser.add_argument("--write", action="store_true", help="Publish after verifying each video")
    args = parser.parse_args()
    if args.mvk1_short is not None:
        print(json.dumps(prepare_mvk1_short(args.root, args.mvk1_short, write=args.write)))
        return
    catalog = _catalog(args.root, "MVK2")
    ids = sorted(catalog) if args.all_missing else list(dict.fromkeys(args.videos))
    if set(ids) - catalog.keys():
        parser.error("Unknown MVK2 video ID")
    for video in ids:
        row = _prepare(args.root, video, catalog, args.write)
        if row["status"] != "skipped" or args.videos:
            print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
