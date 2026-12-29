"""Optional offline V3C originals, bound to the exact T‑11 canonical transform."""

from __future__ import annotations

import hashlib
import io
import os
import re
from dataclasses import replace
from pathlib import Path

from PIL import Image

from src.contracts import FrameRecord, RefinedFrameRecord
from src.retrieval.qa_media import CanonicalImageResolver, ResolvedCanonicalImage

MAX_BYTES = 32 * 1024 * 1024
MAX_PIXELS = 3840 * 2160


def local(path: Path) -> Path:
    """Reject UNC input, links, junctions and aliases outside the requested tree."""
    if path.as_posix().startswith("//") or "://" in str(path):
        raise ValueError("Expected a local path")
    absolute = path.absolute()
    if absolute.resolve() != absolute:
        raise ValueError("Expected a direct local path")
    return absolute


def filename(file: str, ms: int, ordinal: int, manifest: str, canonical: str) -> str:
    """Bind raw PTS in the basename to the imported shot and its content."""
    key = hashlib.sha256(f"{file}|{ms}|{ordinal}|{manifest}|{canonical}".encode()).hexdigest()
    return f"{file[:-5]}_{key}.png"


def replay(image: Image.Image, limit: int = MAX_PIXELS) -> str:
    """Recreate the exact T‑11 preview from the higher resolution RGB frame."""
    w, h = image.size
    if not (
        image.mode == "RGB" and 384 < w <= 3840 and h <= 3840 and w * h <= min(limit, MAX_PIXELS)
    ):
        raise ValueError("Invalid source pixels")
    preview = image.resize((384, round(h * 384 / w)))
    buf = io.BytesIO()
    preview.save(buf, format="WEBP", quality=80, method=4)
    return hashlib.sha256(buf.getvalue()).hexdigest()


def upgrade(
    frame: FrameRecord | RefinedFrameRecord,
    base: ResolvedCanonicalImage,
    source: CanonicalImageResolver,
) -> ResolvedCanonicalImage:
    """Only a trusted local sidecar that reproduces the approved canonical can replace it."""
    root = Path(os.environ.get("AIC_V3C_DETAIL_ROOT", ""))
    if not (
        root.is_absolute()
        and type(frame) is FrameRecord
        and frame.batch_id == "vbs-v3c"
        and frame.extractor_version == "vbs-v3c-keyframes-v1"
        and frame.time_base == "1/1000"
        and frame.pts == frame.timestamp_ms
        and re.fullmatch("[0-9]{5}", frame.video_id)
        and base.width == 384
    ):
        return base
    file = Path(frame.image_uri).name
    if not re.fullmatch(rf"{frame.video_id}_[0-9]{{1,19}}\.webp", file):
        return base
    name = filename(
        file, frame.timestamp_ms, frame.keyframe_ordinal, frame.source_sha256, base.raw_sha256
    )
    try:
        path = local(root / name)
        limit = min(source.max_input_bytes, MAX_BYTES)
        if not path.is_file() or not 0 < path.stat().st_size <= limit:
            return base
        with path.open("rb") as f:
            data = f.read(limit + 1)
        if len(data) > limit:
            return base
        with Image.open(io.BytesIO(data), formats=["PNG"]) as probe:
            probe.verify()
        with Image.open(io.BytesIO(data), formats=["PNG"]) as image:
            if (
                getattr(image, "is_animated", False)
                or replay(image, source.max_pixels) != base.raw_sha256
            ):
                return base
            buf = io.BytesIO()
            image.save(buf, format="JPEG", quality=95)
            encoded = buf.getvalue()
            return replace(
                base,
                data=encoded,
                content_sha256=hashlib.sha256(encoded).hexdigest(),
                width=image.width,
                height=image.height,
            )
    except (ValueError, OSError, RuntimeError, SyntaxError, Image.DecompressionBombError):
        return base
