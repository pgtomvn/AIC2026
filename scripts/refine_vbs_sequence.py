"""Locate short steps in one local V3C video. Output timestamps for review only."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import tempfile
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from src.contracts import TRAKEQueryRequest, TRAKEStage
from src.embedding.siglip_encoder import SigLIP2Encoder
from src.evaluation.vbs_search import _matrix
from src.ingest.vbs_importer import resolve_vbs_data_root
from src.query.translator import QueryTextAdapter
from src.retrieval.trake_alignment import encode_trake_prompts
from src.retrieval.vbs_refinement import (
    distinct_sequences,
    gap_fill_samples,
    local_motion_scores,
    local_windows,
    repeat_sequences,
    residual_motion,
    review_options,
    spaced_sequence,
    state_scores,
    temporal_scores,
)
from src.utils.io_helpers import load_config


def _sample_frames(path: Path, *, interval_ms: int = 1000) -> Iterator[tuple[int, Any]]:
    """Yield decoded frames on the original video clock, without RGB conversion."""
    try:
        import av
    except ImportError as exc:
        raise RuntimeError("PyAV is required. Use the local competition runtime.") from exc
    with av.open(str(path), metadata_errors="ignore") as media:
        if not media.streams.video:
            raise ValueError("MP4 has no video track")
        stream = media.streams.video[0]
        stream.thread_count = 1
        boundary = min(500, interval_ms)
        for frame in media.decode(stream):
            if frame.pts is None:
                continue
            ms = frame.pts * frame.time_base * 1000
            if ms < boundary:
                continue
            if ms - boundary >= interval_ms:
                raise ValueError("Video has missing timestamps or a shifted start")
            yield round(ms), frame
            boundary += interval_ms


def _samples(path: Path) -> Iterator[tuple[int, Image.Image]]:
    """Yield the first frame at or after each half-second offset on the video clock."""
    for ms, frame in _sample_frames(path):
        yield ms, frame.to_image()


def _check_coverage(samples: Sequence[int], indexed: Sequence[int]) -> None:
    if not samples or indexed[-1] > samples[-1] + 1500:
        raise ValueError("Insufficient video coverage. Check the MP4 against the indexed timeline")


def _local(
    path: Path,
    indexed: Sequence[int],
    windows: Sequence[tuple[int, int]],
    interval: int,
    sample_budget: int | None = None,
) -> Iterator[tuple[int, Image.Image]]:
    def inside(t: int) -> bool:
        return any(lo <= t <= hi for lo, hi in windows)

    # Count actual non-indexed PTS first. Keep only times across passes so a
    # high-resolution movie never buffers three windows of decoded frames.
    chosen = None
    if sample_budget is not None:
        occupied = set(indexed)
        available = [
            t
            for t, _ in _sample_frames(path, interval_ms=interval)
            if inside(t) and t not in occupied
        ]
        n = min(sample_budget, len(available))
        chosen = {available[i] for i in np.linspace(0, len(available) - 1, n, dtype=int)}
    last = None
    for tick, frame in _sample_frames(path, interval_ms=interval):
        if inside(tick) and (chosen is None or tick in chosen):
            if chosen is not None:
                chosen.remove(tick)
            yield tick, frame.to_image()
        last = tick
    if chosen:
        raise ValueError("Video clock changed between passes")
    _check_coverage([] if last is None else [last], indexed)


def _fill(path: Path, indexed: Sequence[int]) -> Iterator[tuple[int, Image.Image]]:
    # Actual PTS, even on variable-rate sources. Do not hold a movie's worth
    # of frames in RAM or send skipped samples through the vision encoder.
    clock = [t for t, _ in _sample_frames(path)]
    _check_coverage(clock, indexed)
    chosen = set(gap_fill_samples(indexed, clock))
    if not chosen:
        return
    count = 0
    for t, frame in _sample_frames(path):
        if count >= len(clock) or clock[count] != t:
            raise ValueError("Video clock changed between passes")
        count += 1
        if t in chosen:
            yield t, frame.to_image()
    if count != len(clock):
        raise ValueError("Video clock changed between passes")


def _unit(matrix: np.ndarray, n: int, dim: int) -> np.ndarray:
    if matrix.shape != (n, dim):
        raise ValueError("Incompatible embedding dimensions")
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or (norms <= 0).any():
        raise ValueError("Invalid embedding")
    return matrix / norms


def _encode_samples(
    video: Path,
    encoder: SigLIP2Encoder,
    times: list[int],
    sampling: str,
    use_motion: bool,
    windows: Sequence[tuple[int, int]] = (),
    sample_budget: int | None = None,
    seek: bool = False,
) -> tuple[list[int], np.ndarray, list[float]]:
    images: list[Image.Image] = []
    sampled: list[int] = []
    vectors: list[np.ndarray] = []
    previous = None
    motion: list[float] = []

    def flush() -> None:
        try:
            vectors.append(_unit(encoder.encode_images(images), len(images), 768))
        finally:
            for image in images:
                image.close()
            images.clear()

    try:
        if windows:
            interval = 250 if sampling == "local-4hz" else 1000
            if seek:
                from scripts.vbs_sequence_decode import seek_local

                stream = seek_local(video, times, windows, interval, sample_budget, fallback=_local)
            else:
                stream = _local(video, times, windows, interval, sample_budget)
        else:
            stream = _samples(video) if sampling == "uniform" else _fill(video, times)
        for timestamp, image in stream:
            images.append(image)
            if sampled and timestamp <= sampled[-1]:
                raise ValueError("Sample timestamps must increase strictly")
            sampled.append(timestamp)
            if use_motion:
                current = np.asarray(image.convert("L").resize((160, 90)))
                if (
                    windows
                    and previous is not None
                    and not any(lo <= sampled[-2] < timestamp <= hi for lo, hi in windows)
                ):
                    previous = None
                motion.append(0.0 if previous is None else residual_motion(previous, current))
                previous = current
            if len(images) == 4:
                flush()
        if images:
            flush()
    finally:
        for image in images:
            image.close()
    if sampling == "uniform":
        _check_coverage(sampled, times)
    matrix = np.concatenate(vectors) if vectors else np.empty((0, 768), dtype=np.float32)
    return sampled, matrix, motion


def _features(
    video: Path,
    encoder: SigLIP2Encoder,
    times: list[int],
    sampling: str,
    motion: bool,
    cache_dir: Path | None,
    windows: Sequence[tuple[int, int]] = (),
    sample_budget: int | None = None,
    seek: bool = False,
) -> tuple[list[int], np.ndarray, list[float]]:
    """Cache only video features. Queries and ranked results are never cached."""
    if sampling == "indexed":
        return [], np.empty((0, 768), dtype=np.float32), []
    if cache_dir is None:
        return _encode_samples(
            video, encoder, times, sampling, motion, windows, sample_budget, seek
        )
    with video.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    identity = ["vbs-pts-v1", digest, encoder.fingerprint, sampling, times, motion]
    if seek:
        identity.append("seek-v1")
    if windows:
        identity.append(windows)
    if sample_budget is not None:
        identity.append(["non-indexed-even-v1", sample_budget])
    key = hashlib.sha256(json.dumps(identity).encode()).hexdigest()
    path = cache_dir / f"{key}.npz"
    if path.is_file():
        with np.load(path, allow_pickle=False) as data:
            ticks = data["ticks"]
            vectors = data["vectors"]
            values = data["motion"]
            if (
                str(data["key"]) != key
                or ticks.ndim != 1
                or ticks.dtype != np.int64
                or (ticks < 0).any()
                or (ticks[1:] <= ticks[:-1]).any()
                or vectors.shape != (len(ticks), 768)
                or not np.isfinite(vectors).all()
                or not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-5)
                or values.shape != ((len(ticks) if motion else 0),)
            ):
                raise ValueError("Invalid cached video features")
            sampled = ticks.tolist()
            if sampling == "uniform":
                _check_coverage(sampled, times)
            elif windows:
                if any(not any(a <= t <= b for a, b in windows) for t in sampled):
                    raise ValueError("Cached samples outside local windows")
                if sample_budget is not None and (
                    len(sampled) > sample_budget or set(sampled).intersection(times)
                ):
                    raise ValueError("Cached samples violate the local frame budget")
            elif set(sampled).intersection(times):
                raise ValueError("Cached gap samples overlap indexed frames")
            return sampled, vectors, values.tolist()
    sampled, vectors, values = _encode_samples(
        video, encoder, times, sampling, motion, windows, sample_budget, seek
    )
    cache_dir.mkdir(parents=True, exist_ok=True)
    # A partially written archive must never be mistaken for a cache hit.
    with tempfile.TemporaryDirectory(dir=cache_dir) as tmp:
        staging = Path(tmp) / path.name
        np.savez(
            staging,
            key=key,
            ticks=np.array(sampled, dtype=np.int64),
            vectors=vectors,
            motion=values,
        )
        staging.replace(path)
    return sampled, vectors, values


def refine(
    video: Path,
    stages: Sequence[str],
    *,
    encoder: SigLIP2Encoder,
    matrices: Path,
    max_span_ms: int = 12_000,
    candidates: int = 1,
    scoring: str = "visual",
    trake_english: bool = False,
    sampling: str = "uniform",
    spread: bool = False,
    compact: bool = False,
    repeat_ms: tuple[int, int] | None = None,
    seek: bool = False,
    sample_budget: int | None = None,
    cache_dir: Path | None = None,
) -> dict:
    """Score an indexed timeline with optional additional samples for review only."""
    if not re.fullmatch(r"[0-9]{5}\.mp4", video.name, re.IGNORECASE) or not video.is_file():
        raise ValueError("Expected a local five-digit V3C MP4 filename")
    if type(candidates) is not int or not 1 <= candidates <= 3:
        raise ValueError("candidates must be an integer from 1 to 3")
    if scoring not in ("visual", "context", "motion", "state"):
        raise ValueError("scoring must be visual, context, motion or state")
    if spread and (sampling != "local-compare" or candidates != 3):
        raise ValueError("--spread requires --sampling local-compare --candidates 3")
    if compact and (sampling != "local-compare" or candidates != 3):
        raise ValueError("--compact requires --sampling local-compare --candidates 3")
    local = sampling in ("local", "local-4hz", "local-compare")
    if repeat_ms is not None and (
        sampling != "local"
        or candidates != 3
        or scoring != "visual"
        or len(repeat_ms) != 2
        or any(type(t) is not int for t in repeat_ms)
        or not 0 <= repeat_ms[0] < repeat_ms[1]
    ):
        raise ValueError(
            "--repeat-ms requires increasing nonnegative times, --sampling local, "
            "--candidates 3 and default scoring"
        )
    if seek and not local:
        raise ValueError("--seek requires local sampling")
    if sample_budget is not None and (
        not local or type(sample_budget) is not int or sample_budget < 1
    ):
        raise ValueError("--sample-budget requires a positive integer and local sampling")
    if not local and sampling not in ("uniform", "gap-fill", "indexed", "compare"):
        raise ValueError("Unknown sampling mode")
    if sampling != "uniform" and (scoring == "context" or scoring == "motion" and not local):
        raise ValueError("context requires uniform sampling, motion requires uniform or local")
    if isinstance(stages, str):
        raise ValueError("supply a separate description for each stage")
    request = TRAKEQueryRequest(
        query_id="local-review",
        query_language="en" if trake_english else "auto",
        global_description=", ".join(stages),
        stages=tuple(TRAKEStage(stage_index=k, description=s) for k, s in enumerate(stages, 1)),
        max_span_ms=max_span_ms,
    )
    if request.max_span_ms is None:
        raise ValueError("A time limit is required")
    sparse, times = _matrix(matrices / (video.stem + ".json"), encoder.fingerprint, 768)
    prompts = [s.description for s in request.stages]
    if trake_english:
        query_sets, _ = encode_trake_prompts(
            encoder, request, channel_name="visual", adapter=QueryTextAdapter()
        )
    else:
        texts = _unit(encoder.encode_text(prompts), len(prompts), sparse.shape[1])

    def visual_scores(matrix: np.ndarray) -> np.ndarray:
        if trake_english:
            return np.stack([np.max(q @ matrix.T, axis=0) for q in query_sets[1:]])
        return texts @ matrix.T

    windows = []
    if repeat_ms is not None:
        windows = [repeat_ms]
    elif local:
        windows = local_windows(visual_scores(sparse), times, max_span_ms=request.max_span_ms)
    grid = {"compare": "gap-fill", "local-compare": "local"}.get(sampling, sampling)
    sampled, vectors, motion = _features(
        video, encoder, times, grid, scoring == "motion", cache_dir, windows, sample_budget, seek
    )
    timeline = dict(zip(sampled, vectors, strict=True))
    timeline.update(zip(times, sparse, strict=True))
    ticks = sorted(timeline)
    if repeat_ms is not None:
        ticks = [t for t in ticks if repeat_ms[0] <= t <= repeat_ms[1]]
        if len(ticks) < len(prompts):
            raise ValueError("Too few frames in the repeat interval")
    frames = np.stack([timeline[t] for t in ticks])

    def similarities(matrix: np.ndarray) -> np.ndarray:
        visual = visual_scores(matrix)
        return state_scores(visual) if scoring == "state" else visual

    scores = similarities(frames)
    if local and scoring == "motion":
        scores = local_motion_scores(scores, ticks, sampled, motion)
    elif scoring in ("context", "motion"):
        scores = temporal_scores(
            scores, ticks, sampled, max_span_ms=request.max_span_ms, motion=motion or None
        )
    if repeat_ms is not None:
        alignments = repeat_sequences(scores, ticks, max_span_ms=request.max_span_ms)
        scoring = "transition"
    else:
        alignments = distinct_sequences(
            scores, ticks, max_span_ms=request.max_span_ms, limit=candidates
        )
    if not alignments:
        raise ValueError("No ordered chain fits the requested duration")
    indexed = set(times)

    def steps(path: tuple[int, ...]) -> list[dict]:
        return [
            {
                "stage_index": k,
                "timestamp_ms": ticks[pos],
                "source": "indexed" if ticks[pos] in indexed else "sample",
            }
            for k, pos in enumerate(path, 1)
        ]

    result = {
        "video_id": video.stem,
        "review_only": True,
        "max_span_ms": request.max_span_ms,
        "sample_count": len(sampled),
        "indexed_count": len(times),
        "steps": steps(alignments[0][0]),
    }
    if repeat_ms is not None:
        result["repeat_ms"] = list(repeat_ms)
    if sampling != "uniform":
        result["sampling"] = sampling
    if local:
        result["windows_ms"] = [list(w) for w in windows]
    if sample_budget is not None:
        result["sample_budget"] = sample_budget
    if trake_english:
        result["trake_english"] = True
    if sampling in ("compare", "local-compare"):
        baseline = distinct_sequences(
            similarities(sparse), times, max_span_ms=request.max_span_ms, limit=candidates
        )
        positions = {t: i for i, t in enumerate(ticks)}
        spaced = None
        if spread:
            spaced = spaced_sequence(scores, ticks, max_span_ms=request.max_span_ms)
            result["spread_min_gap_ms"] = (request.max_span_ms + len(prompts) - 1) // len(prompts)
        short_path = None
        if compact:
            half = request.max_span_ms // 2
            result["compact_max_span_ms"] = half
            if half >= len(prompts) - 1:
                short = distinct_sequences(scores, ticks, max_span_ms=half, limit=1)
                if short:
                    short_path = short[0][0]
        options = review_options(
            [tuple(positions[times[i]] for i in path) for path, _ in baseline],
            [path for path, _ in alignments],
            limit=candidates,
            source_name="local" if local else "gap-fill",
            spaced=spaced,
            compact=short_path,
        )
        result["scoring"] = scoring
        result["review_options"] = [
            {"sampling": source, "steps": steps(path)} for source, path in options
        ]
        result["steps"] = result["review_options"][0]["steps"]
    elif candidates > 1 or scoring != "visual":
        result["scoring"] = scoring
        result["candidates"] = [
            {"rank": rank, "score": score, "steps": steps(path)}
            for rank, (path, score) in enumerate(alignments, 1)
        ]
    return result


def main() -> int:
    """Run one offline review with a previously cached SigLIP2 model."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--video", required=True, type=Path, help="Full MP4 with original V3C clock"
    )
    parser.add_argument(
        "--stage",
        action="append",
        required=True,
        help="Repeat for 2–20 short descriptions in order",
    )
    parser.add_argument("--max-span-ms", type=int, default=12_000)
    parser.add_argument(
        "--candidates",
        type=int,
        choices=(1, 2, 3),
        default=1,
        help="Maximum occurrences, or timing options in compare mode",
    )
    parser.add_argument(
        "--sampling",
        choices=(
            "uniform",
            "gap-fill",
            "indexed",
            "compare",
            "local",
            "local-4hz",
            "local-compare",
        ),
        default="uniform",
        help="Local modes sample up to three windows near the strongest shared frame cues",
    )
    parser.add_argument(
        "--spread",
        action="store_true",
        help="Try one more widely spaced timing in local-compare with three candidates",
    )
    parser.add_argument(
        "--seek",
        action="store_true",
        help="Scan packet timestamps and decode selected regions for local sampling and previews",
    )
    parser.add_argument("--cache-dir", type=Path, help="Optional local video feature cache")
    parser.add_argument(
        "--review-html",
        type=Path,
        help="Save a new offline page with the suggested frames and their neighbors",
    )
    parser.add_argument(
        "--compact",
        action="store_true",
        help="Try a half-span alternative first in local-compare with three candidates",
    )
    parser.add_argument(
        "--sample-budget",
        type=int,
        help="Limit extra local frames to this many non-indexed times (two decode passes)",
    )
    parser.add_argument(
        "--scoring",
        choices=("visual", "context", "motion", "state"),
        default="visual",
        help="Visual, uniform context, motion (uniform or local), or adjacent state contrast",
    )
    parser.add_argument(
        "--trake-english",
        action="store_true",
        help="Use the TRAKE visual query variants for English stages",
    )
    parser.add_argument(
        "--repeat-ms",
        nargs=2,
        type=int,
        metavar=("START", "END"),
        help="Review distinct cycles in an inclusive interval with --sampling local --candidates 3",
    )
    parser.add_argument(
        "--fine-review-sha256",
        help="With --review-html, verify this MP4 digest and inspect steps independently at 4 Hz",
    )
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    config = load_config()
    visual = config["models"]["visual"]
    encoder = SigLIP2Encoder(
        visual["model_name"],
        revision=visual["revision"],
        device=args.device,
        cache_dir=ROOT / visual["cache_dir"],
        local_files_only=True,
        batch_size=4,
        max_batch_size=4,
    )
    matrices = resolve_vbs_data_root(config) / "embeddings" / "vbs-v3c" / encoder.fingerprint
    try:
        if args.fine_review_sha256 is not None:
            from scripts.vbs_fine_review import verify_video, write_fine_review

            if args.review_html is None:
                parser.error("--fine-review-sha256 requires --review-html")
            verify_video(args.video, args.fine_review_sha256)
        result = refine(
            args.video,
            args.stage,
            encoder=encoder,
            matrices=matrices,
            max_span_ms=args.max_span_ms,
            candidates=args.candidates,
            scoring=args.scoring,
            sampling=args.sampling,
            spread=args.spread,
            compact=args.compact,
            seek=args.seek,
            repeat_ms=tuple(args.repeat_ms) if args.repeat_ms is not None else None,
            sample_budget=args.sample_budget,
            cache_dir=args.cache_dir,
            trake_english=args.trake_english,
        )
        if args.fine_review_sha256 is not None:
            write_fine_review(
                args.video,
                args.stage,
                result,
                args.review_html,
                expected_sha256=args.fine_review_sha256,
                seek=args.seek,
            )
        elif args.review_html is not None:
            from scripts.vbs_sequence_review import write_review

            write_review(args.video, args.stage, result, args.review_html, seek=args.seek)
    except (OSError, RuntimeError, ValueError, KeyError) as error:
        parser.error(str(error))
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
