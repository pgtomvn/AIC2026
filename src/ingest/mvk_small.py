"""Receipts for MVK small media and supplemental subsecond MVK1 frames."""

from __future__ import annotations

import hashlib
import io
import json
import re
from fractions import Fraction
from pathlib import Path
from typing import Any, Literal

from PIL import Image

from src.contracts import FrameRecord

_ID = re.compile(r"([A-Za-z0-9][A-Za-z0-9_]{0,90})_([0-9]{4})")


def direct(path: Path) -> Path:
    if path.as_posix().startswith("//") or path.resolve() != path.absolute():
        raise ValueError("Use a direct local path")
    return path


def parts(video: str) -> tuple[str, str]:
    match = _ID.fullmatch(video)
    if not match or Path(match[1]).is_reserved():
        raise ValueError("Expected an MVK location and four-digit stem")
    return match[1], match[2]


def catalog(root: Path, dataset: Literal["MVK1", "MVK2"]) -> dict[str, str]:
    if dataset not in {"MVK1", "MVK2"}:
        raise ValueError("Unknown MVK dataset")
    receipt = direct(root / "small" / dataset / f"{dataset.lower()}-SHA256.txt")
    if not receipt.is_file() or receipt.stat().st_size > 2 << 20:
        raise ValueError("Missing or oversized MVK checksum catalog")
    catalog = {}
    seen = set()
    for line in receipt.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        fields = line.split()
        if (
            len(fields) != 2
            or not fields[0].endswith(".mp4")
            or not re.fullmatch("[0-9a-fA-F]{64}", fields[1])
        ):
            raise ValueError("Invalid checksum entry")
        video = fields[0][:-4]
        parts(video)
        if video.casefold() in seen:
            raise ValueError(f"Duplicate video in checksum catalog: {video}")
        seen.add(video.casefold())
        catalog[video] = fields[1].lower()
    if not catalog:
        raise ValueError("Empty checksum catalog")
    return catalog


def verified_mp4(root: Path, dataset: Literal["MVK1", "MVK2"], video: str, expected: str) -> bytes:
    """Check the exact bytes passed to the decoder against the small-media receipt."""
    parts(video)
    path = direct(root / "small" / dataset / f"{video}.mp4")
    limit = 64 << 20
    if not path.is_file() or not 0 < path.stat().st_size <= limit:
        raise ValueError(f"Missing or oversized source: {video}")
    with path.open("rb") as handle:
        payload = handle.read(limit + 1)
    if len(payload) > limit or hashlib.sha256(payload).hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch: {video}")
    return payload


def check_short_metadata(video: str, metadata: dict[str, Any]) -> tuple[float, float]:
    """Only accept the official, explicitly empty selection on a subsecond video."""
    _, stem = parts(video)
    duration = float(str(metadata.get("duration")).removesuffix("s").strip())
    fps = float(str(metadata.get("fps")))
    if (
        not 0 < duration < 1
        or not 1 <= fps <= 60
        or metadata.get("filename") != stem + ".mp4"
        or metadata.get("selected_frames") != [{"id": [], "path": []}]
    ):
        raise ValueError("Expected empty MVK1 selection for a subsecond clip")
    return duration, fps


def short_frame(
    root: Path, batch_id: str, video: str, metadata: dict[str, Any], metadata_sha256: str
) -> FrameRecord | None:
    """Read an opt-in midpoint sidecar while keeping the original metadata as source."""
    parts(video)
    folder = root / "small-keyframes" / "MVK1"
    sidecar = direct(folder / f"{video}.json")
    if not sidecar.exists():
        return None
    duration, metadata_fps = check_short_metadata(video, metadata)
    if not sidecar.is_file() or sidecar.stat().st_size > 16384:
        raise ValueError("Invalid MVK1 midpoint sidecar")
    raw = sidecar.read_bytes()
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError("Expected MVK1 midpoint object")
    digest = catalog(root, "MVK1").get(video)
    rows = data.get("frames")
    if (
        not digest
        or data.get("video_id") != video
        or data.get("source_file") != f"{video}.mp4"
        or data.get("source_variant") != "small"
        or data.get("source_sha256") != digest
        or data.get("metadata_sha256") != metadata_sha256
        or data.get("sampling") != "midpoint"
        or not isinstance(rows, list)
        or len(rows) != 1
        or not isinstance(rows[0], dict)
    ):
        raise ValueError("MVK1 midpoint provenance mismatch")
    verified_mp4(root, "MVK1", video, digest)
    row = rows[0]
    values = [data.get(key) for key in ("fps_num", "fps_den", "source_frames", "width", "height")]
    if any(type(value) is not int or value <= 0 for value in values):
        raise ValueError("Invalid MVK1 stream fields")
    num, den, count, width, height = values
    fps = Fraction(num, den)
    try:
        base = Fraction(str(data.get("time_base")))
    except ZeroDivisionError as exc:
        raise ValueError("Invalid MVK1 time base") from exc
    idx = count // 2
    if (
        not 1 <= fps <= 60
        or not 0 < count / fps < 1
        or abs(float(fps) - metadata_fps) > 0.01
        or data.get("fps") != float(fps)
        or data.get("duration_s") != float(count / fps)
        or abs(float(count / fps) - duration) > 0.005
        or base <= 0
        or (1 / base / fps).denominator != 1
        or max(width, height) > 480
        or row.get("id") != "00001"
        or row.get("file") != f"{video}.jpg"
        or any(type(row.get(key)) is not int for key in ("frame_idx", "pts", "time_ms"))
        or row["frame_idx"] != idx
        or row["pts"] * base * fps != idx
        or row["time_ms"] != round(1000 * idx / fps)
    ):
        raise ValueError("MVK1 midpoint coordinates disagree")
    image = direct(folder / f"{video}.jpg")
    if not image.is_file() or image.stat().st_size > 1 << 20:
        raise ValueError("Invalid MVK1 midpoint image")
    content = image.read_bytes()
    if hashlib.sha256(content).hexdigest() != row.get("sha256"):
        raise ValueError("MVK1 midpoint JPEG SHA-256 mismatch")
    try:
        with Image.open(io.BytesIO(content), formats=["JPEG"]) as decoded:
            if decoded.size != (width, height):
                raise ValueError("MVK1 midpoint JPEG size mismatch")
            decoded.load()
    except (SyntaxError, Image.DecompressionBombError) as exc:
        raise ValueError("Invalid MVK1 midpoint JPEG") from exc
    return FrameRecord(
        batch_id=batch_id,
        video_id=video,
        keyframe_ordinal=1,
        source_frame_idx=idx,
        pts=row["pts"],
        time_base=str(base),
        timestamp_ms=row["time_ms"],
        fps_num=num,
        fps_den=den,
        shot_id="mvk1:00001",
        sampling_reasons=("mvk1_small_midpoint",),
        image_uri=str(image),
        video_uri=f"reference://{batch_id}/{video}",
        source_sha256=metadata_sha256,
        extractor_version=f"vbs-mvk1-small-midpoint-v1-{hashlib.sha256(raw).hexdigest()[:16]}",
    )
