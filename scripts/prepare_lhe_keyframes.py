"""Build a small, deterministic search sample from explicit LHE small MP4s."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
from pathlib import Path


def sample_indices(total: int, count: int) -> list[int]:
    """Use the center of each equal-size interval on the validated CFR grid."""
    if not 1 <= count <= 128 or not count <= total <= 2_000_000:
        raise ValueError("invalid LHE frame count or sample budget")
    return [(2 * i + 1) * total // (2 * count) for i in range(count)]


def _persist(path: Path, content: bytes) -> None:
    if path.exists():
        if path.is_symlink() or not path.is_file() or path.read_bytes() != content:
            raise ValueError(f"conflicting output: {path.name}")
        return
    with path.open("xb") as stream:
        stream.write(content)


def prepare(root: Path, video: str, count: int) -> dict:
    """Verify the local receipt and presentation order before saving any image."""
    if not re.fullmatch(r"LHE(?:0[1-9]|[1-6][0-9]|7[0-5])", video):
        raise ValueError("expected LHE01 to LHE75")
    source = root / "small" / "LHE"
    path = source / f"{video}.mp4"
    rows = (source / "vbslhe-SHA256.txt").read_text(encoding="utf-8-sig").splitlines()
    hashes = [r.split()[1] for r in rows if len(r.split()) == 2 and r.split()[0] == path.name]
    if len(hashes) != 1 or path.is_symlink() or not path.is_file():
        raise ValueError(f"missing or ambiguous source: {video}")
    target = root / "keyframes"
    folder = target / video
    if folder.resolve() != root.resolve() / "keyframes" / video:
        raise ValueError("expected a direct output directory")
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if hashes != [digest]:
        raise ValueError(f"source hash mismatch: {video}")

    import av

    items = []
    images = []
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.thread_count = 2
        fps = stream.average_rate
        tb = stream.time_base
        indices = sample_indices(stream.frames, count)
        if not fps or not tb or stream.start_time != 0 or (1 / tb / fps).denominator != 1:
            raise ValueError("expected a constant frame rate starting at zero")
        step = int(1 / tb / fps)
        # Packets may be reordered due to B-frames. Validate every PTS, not DTS.
        seen = bytearray(stream.frames)
        for packet in container.demux(stream):
            if packet.size == 0:
                continue
            pts = packet.pts
            if pts is None or pts % step or not 0 <= pts // step < len(seen) or seen[pts // step]:
                raise ValueError(f"unexpected packet timestamp: {video}")
            seen[pts // step] = 1
        if not all(seen):
            raise ValueError(f"incomplete presentation clock: {video}")
        for i in indices:
            target_pts = i * step
            container.seek(target_pts, stream=stream, backward=True, any_frame=False)
            frame = next((f for f in container.decode(stream) if f.pts >= target_pts), None)
            if frame is None or frame.pts != target_pts or frame.time_base != tb:
                raise ValueError(f"unreachable source frame: {video}/{i}")
            buf = io.BytesIO()
            frame.to_image().save(buf, format="WEBP", quality=85, method=4)
            raw = buf.getvalue()
            items.append(
                dict(
                    file=f"{len(items) + 1:05d}.webp",
                    pts=target_pts,
                    source_frame_idx=i,
                    sha256=hashlib.sha256(raw).hexdigest(),
                )
            )
            images.append(raw)
    manifest = dict(
        video_id=video,
        source_sha256=digest,
        time_base=str(tb),
        fps_num=fps.numerator,
        fps_den=fps.denominator,
        frames=items,
    )
    encoded = (json.dumps(manifest, indent=2) + "\n").encode()
    file = target / f"{video}.json"
    if file.exists() and file.read_bytes() != encoded:
        raise ValueError(f"manifest differs: {video}")
    folder.mkdir(exist_ok=True, parents=True)
    for item, raw in zip(items, images, strict=True):
        _persist(folder / item["file"], raw)
    _persist(file, encoded)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path, help="Local LHE data directory")
    parser.add_argument("--videos", required=True, nargs="+")
    parser.add_argument("--count", default=24, type=int)
    args = parser.parse_args()
    for video in dict.fromkeys(args.videos):
        rows = prepare(args.root, video, args.count)["frames"]
        print(video, len(rows), rows[0]["pts"], rows[-1]["pts"], flush=True)


if __name__ == "__main__":
    main()
