"""Search one LHE small video with English text on CPU and optionally save a JPEG contact sheet."""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections.abc import Iterator
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from scripts.rank_vbs_moments import _text, _unit
from scripts.review_lhe_window import _direct
from scripts.sample_lhe_scenes import _decode, verified_source
from scripts.search_lhe_scenes import _hit, _window
from src.embedding.siglip_encoder import SigLIP2Encoder
from src.retrieval.lhe_dense import MAX_REGIONS, SAMPLE_COUNTS, DenseOptions, scan


def _clock(track: Any) -> tuple[Fraction, Fraction, int]:
    rate, tb = track.average_rate, track.time_base
    if (
        track.start_time != 0
        or not isinstance(rate, Fraction)
        or not 1 <= rate <= 60
        or not isinstance(tb, Fraction)
        or tb <= 0
        or (1 / rate / tb).denominator != 1
    ):
        raise ValueError("Expected a zero-based LHE CFR clock")
    return rate, tb, int(1 / rate / tb)


def _frames(media: Any, track: Any, step: int, indices: list[int]) -> Iterator[tuple[int, Any]]:
    """Seek across large gaps, stream adjacent frames, and require the exact requested PTS."""
    remaining = set(indices)
    ids = sorted(remaining)
    start = 0
    for end, index in enumerate(ids):
        if end + 1 < len(ids) and ids[end + 1] - index <= 2 * track.average_rate:
            continue
        for i, frame in _decode(media, track, step, ids[start], index):
            if i in remaining:
                remaining.remove(i)
                yield i, frame
        start = end + 1
    if remaining:
        raise ValueError("Missing requested LHE frames")


def _scores(
    media: Any, track: Any, step: int, encoder: SigLIP2Encoder, vectors: np.ndarray, ids: list[int]
) -> dict[int, float]:
    images: dict[int, Image.Image] = {}
    scores: dict[int, float] = {}
    try:
        for i, frame in _frames(media, track, step, ids):
            images[i] = frame.to_image()
            if len(images) == 2 or len(images) + len(scores) == len(ids):
                features = _unit(encoder.encode_images(list(images.values())))
                values = (features @ vectors.T).max(axis=1)
                scores.update(zip(images, map(float, values), strict=True))
                for image in images.values():
                    image.close()
                images.clear()
    finally:
        for image in images.values():
            image.close()
    return scores


def _sheet(media: Any, track: Any, step: int, video: str, hits: list[dict]) -> bytes:
    """Decode only the ten review choices again, without re-encoding embeddings."""
    from io import BytesIO

    order = {hit["source_frame_idx"]: rank for rank, hit in enumerate(hits)}
    with Image.new("RGB", (800, 5 * 272), "#101916") as canvas, BytesIO() as output:
        draw = ImageDraw.Draw(canvas)
        for i, frame in _frames(media, track, step, list(order)):
            rank = order[i]
            x, y = 400 * (rank % 2), 272 * (rank // 2)
            with frame.to_image() as image:
                image.thumbnail((392, 238))
                canvas.paste(image, (x + (400 - image.width) // 2, y + (238 - image.height) // 2))
            label = f"#{rank + 1}  {video}  {hits[rank]['timestamp_ms'] / 1000:.3f}s  PTS {frame.pts}  frame {i}"
            draw.text((x + 8, y + 245), label, fill="white")
        canvas.save(output, format="JPEG", quality=90)
        return output.getvalue()


def search(
    root: Path,
    video: str,
    query: str,
    encoder: SigLIP2Encoder,
    *,
    options: DenseOptions = DenseOptions(),
    sheet: Path | None = None,
) -> dict:
    """Return local PTS hits for one verified video. Keep generated sheets outside its tree."""
    if not re.fullmatch(r"LHE(0[1-9]|[1-6][0-9]|7[0-5])", video):
        raise ValueError("Expected a bare video ID from LHE01 to LHE75")
    if not encoder.local_files_only or not query.strip() or len(query) > 4096:
        raise ValueError("Expected a local encoder and a short English query")
    if sheet is not None:
        sheet = _direct(sheet)
        if (
            sheet.absolute().is_relative_to(root.resolve())
            or ":" in sheet.name
            or sheet.suffix.lower() not in (".jpg", ".jpeg")
            or sheet.exists()
            or not sheet.parent.is_dir()
        ):
            raise ValueError("Use a new JPEG path outside the LHE tree in an existing directory")
    try:
        import av
    except ImportError as exc:
        raise RuntimeError("Use the local competition environment with PyAV") from exc

    path = root / "small" / "LHE" / f"{video}.mp4"
    with verified_source(path) as (handle, digest):
        with av.open(handle, format="mp4", options={"enable_drefs": "0"}) as media:
            if len(media.streams.video) != 1:
                raise ValueError("Expected one video stream")
            track = media.streams.video[0]
            track.thread_count = 1
            rate, tb, step = _clock(track)
            vectors, chunks = _text(encoder, query.strip(), False)

            def score(indices: list[int]) -> dict[int, float]:
                return _scores(media, track, step, encoder, vectors, indices)

            result = scan(track.frames, rate, score, options)
            windows = [
                _window(i, ids, result.scores, step, tb) for i, ids in result.windows.items()
            ]
            hits = [_hit(i, result.scores, step, tb) for i in result.hits]
            if sheet is not None:
                jpeg = _sheet(media, track, step, video, hits)

    if sheet is not None:
        with sheet.open("xb") as stream:
            stream.write(jpeg)

    return dict(
        video_id=video,
        source_sha256=digest,
        time_base=str(tb),
        fps=str(rate),
        model_fingerprint=encoder.fingerprint,
        query_chunks=chunks,
        sample_count=options.samples,
        image_limit=options.image_limit,
        count=len(result.scores),
        requested_regions=options.regions,
        actual_regions=len(windows),
        insufficient_regions=len(windows) < options.regions,
        windows=windows,
        hits=hits,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--video", required=True)
    parser.add_argument("--query", required=True, help="Short English description")
    parser.add_argument("--samples", type=int, default=360, choices=SAMPLE_COUNTS)
    parser.add_argument(
        "--regions",
        type=int,
        default=3,
        choices=range(1, MAX_REGIONS + 1),
        help="Each region adds at most 50 scored frames",
    )
    parser.add_argument("--sheet", type=Path, help="Save the ten review hits to a new JPEG")
    args = parser.parse_args()
    cfg = yaml.safe_load((ROOT / "config/settings.yaml").read_text(encoding="utf-8"))["models"][
        "visual"
    ]
    encoder = SigLIP2Encoder(
        cfg["model_name"],
        revision=cfg["revision"],
        device="cpu",
        cache_dir=ROOT / cfg["cache_dir"],
        local_files_only=True,
        batch_size=2,
        max_batch_size=2,
    )
    try:
        result = search(
            args.root,
            args.video,
            args.query,
            encoder,
            options=DenseOptions(args.samples, args.regions),
            sheet=args.sheet,
        )
    except (KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        parser.error(str(exc))
    finally:
        encoder.unload()
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
