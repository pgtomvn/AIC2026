"""Search one LHE small video offline, optionally checking several distinct time windows."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from scripts.prepare_lhe_keyframes import sample_indices
from scripts.rank_vbs_moments import _read, _text, _unit
from scripts.review_lhe_window import _direct
from scripts.sample_lhe_scenes import _decode, verified_source
from src.embedding.siglip_encoder import SigLIP2Encoder
from src.retrieval.lhe_dense import local_grid as _grid
from src.retrieval.lhe_dense import select_centers as _centers


def _candidates(root: Path, samples: Path, video: str, track: Any, digest: str) -> tuple[dict, int]:
    fps, tb = track.average_rate, track.time_base
    if (
        not fps
        or not 1 <= fps <= 60
        or not tb
        or tb <= 0
        or track.start_time != 0
        or (1 / fps / tb).denominator != 1
    ):
        raise ValueError("Expected a zero-based LHE CFR clock")
    step = int(1 / fps / tb)
    anchors = sample_indices(track.frames, 24)
    raw = _read(root / "keyframes" / f"{video}.json", 1 << 20)
    base = json.loads(raw)
    extra = json.loads(_read(samples / f"{video}.json", 1 << 20))
    if extra["anchor_manifest_sha256"] != hashlib.sha256(raw).hexdigest():
        raise ValueError("Anchor manifest changed")
    common = dict(
        video_id=video,
        source_sha256=digest,
        fps_num=fps.numerator,
        fps_den=fps.denominator,
        time_base=str(tb),
    )
    pool = {}
    for original, manifest in ((True, base), (False, extra)):
        rows = manifest["frames"]
        if (
            any(manifest.get(k) != val for k, val in common.items())
            or not isinstance(rows, list)
            or not (len(rows) == 24 if original else 96 <= len(rows) <= 144)
        ):
            raise ValueError("Inconsistent manifest or frame budget")
        for j, item in enumerate(rows):
            idx = item["source_frame_idx"]
            if (
                type(idx) is not int
                or not 0 <= idx < track.frames
                or idx in pool
                or type(item["pts"]) is not int
                or item["pts"] != idx * step
            ):
                raise ValueError("Duplicate or invalid frame identity")
            if original:
                if anchors[j] != idx:
                    raise ValueError("Misaligned anchor")
                name = f"{j + 1:05d}.webp"
                folder = root / "keyframes"
                modes = ("base", "scene", "uniform")
            else:
                name = f"pts-{idx * step}.webp"
                folder = samples
                modes = item["strategies"]
                if modes not in (["scene"], ["uniform"], ["scene", "uniform"]) or item[
                    "timestamp_ms"
                ] != round(idx * step * tb * 1000):
                    raise ValueError("Invalid sampling strategy or time")
            if item["file"] != name:
                raise ValueError("Unexpected image name")
            payload = _read(folder / video / name, 2 << 20)
            if hashlib.sha256(payload).hexdigest() != item["sha256"]:
                raise ValueError("Image hash mismatch")
            pool[idx] = (modes, payload)
    grid = sample_indices(track.frames, 120)
    if any("scene" not in pool.get(i, ((),))[0] for i in grid[::5] + grid[4::5]):
        raise ValueError("Scene selection dropped a fixed time anchor")
    for mode in ("uniform", "scene"):
        ids = sorted(i for i, (m, _) in pool.items() if mode in m)
        if len(ids) != 120 or (mode == "uniform" and ids != grid):
            raise ValueError("Incorrect sampling grid")
    return pool, step


def _hit(i: int, scores: dict[int, float], step: int, tb: Fraction) -> dict:
    return dict(
        source_frame_idx=i,
        pts=i * step,
        timestamp_ms=round(i * step * tb * 1000),
        cosine=scores[i],
    )


def _rank(scores: dict[int, float], step: int, tb: Fraction) -> dict:
    ids = sorted(scores, key=lambda i: (-scores[i], i))
    return dict(count=len(ids), hits=[_hit(i, scores, step, tb) for i in ids[:10]])


def _review_indices(indices: set[int], scores: dict[int, float]) -> list[int]:
    """Keep the peak, then maximize distance to the nearest selected frame on the CFR grid."""
    remaining = indices.copy()
    selected: list[int] = []
    while remaining and len(selected) < 3:
        pick = max(
            remaining,
            key=lambda i: (
                min((abs(i - j) for j in selected), default=0),
                scores[i],
                -i,
            ),
        )
        selected.append(pick)
        remaining.remove(pick)
    return selected


def _window(
    center: int, indices: set[int], scores: dict[int, float], step: int, tb: Fraction
) -> dict:
    """Expose each time range, its starting hypothesis and its strongest matches."""
    best = sorted(indices, key=lambda i: (-scores[i], i))[:3]
    return dict(
        center=_hit(center, scores, step, tb),
        first_pts=min(indices) * step,
        last_pts=max(indices) * step,
        count=len(indices),
        hits=[_hit(i, scores, step, tb) for i in best],
        review_hits=[_hit(i, scores, step, tb) for i in _review_indices(indices, scores)],
    )


def split_windows(
    peaks: list[int], grid: list[int], primary: set[int], fps: Fraction
) -> list[tuple[set[int], set[int]]] | None:
    """Propose two 10-image scans per auxiliary peak within adjacent coarse samples.

    Return None if any boundary or duplicate would change the fixed image budget.
    Keep the central frame from the coarse grid when reviewing the two scans.
    """
    if len(peaks) != 3 or len(set(peaks)) != 3 or fps <= 0:
        raise ValueError("Expected three different peaks and positive fps")
    if grid != sorted(set(grid)) or not set(peaks).issubset(grid):
        raise ValueError("Peaks must come from an ordered coarse grid")
    occupied = primary.union(grid)
    result = []
    for peak in peaks[1:]:
        pos = grid.index(peak)
        if pos == 0 or pos == len(grid) - 1:
            return None
        blocks = []
        for neighbor in (grid[pos - 1], grid[pos + 1]):
            midpoint = Fraction(peak + neighbor, 2)
            block = {round(midpoint + j * fps / 2) for j in range(-9, 10, 2)}
            if (
                len(block) != 10
                or occupied.intersection(block)
                or min(block) <= min(peak, neighbor)
                or max(block) >= max(peak, neighbor)
            ):
                return None
            blocks.append(block)
            occupied.update(block)
        result.append((blocks[0], blocks[1]))
    return result


def _suggestions(
    primary: list[int],
    alternatives: list[int],
    anchors: list[int],
    sample: list[int],
    rate: Fraction,
) -> list[int]:
    """Protect rank one, then offer other regions and distinct coarse time anchors."""
    selected = [primary[0], *alternatives]
    # Alternate the two existing coarse views. Limit to their displayed top ten
    # so low-confidence anchors cannot replace every strong primary match.
    for j in range(10):
        for order in (anchors, sample):
            if j < len(order) and all(abs(order[j] - i) > 10 * rate for i in selected):
                selected.append(order[j])
                if len(selected) == 10:
                    return selected
    for i in primary:
        if i not in selected:
            selected.append(i)
            if len(selected) == 10:
                break
    return selected


def _search(
    media: Any,
    encoder: SigLIP2Encoder,
    vectors: np.ndarray,
    pool: dict,
    step: int,
    modes: tuple[str, ...],
    refine: bool,
    regions: int = 1,
    expand_regions: int | None = None,
    offset_windows: bool = False,
) -> dict:
    track = media.streams.video[0]

    def score(images: dict) -> dict:
        if not images:
            return {}
        x = _unit(encoder.encode_images(list(images.values())))
        values = (x @ vectors.T).max(axis=1)
        return dict(zip(images, map(float, values), strict=True))

    def refine_block(scores: dict[int, float], grid: set[int]) -> None:
        want = grid - scores.keys()
        if want:
            images = {}
            try:
                for i, frame in _decode(media, track, step, min(want), max(want)):
                    if i in want:
                        images[i] = frame.to_image()
                if images.keys() != want:
                    raise ValueError("Incomplete refinement")
                scores.update(score(images))
            finally:
                for image in images.values():
                    image.close()

    def refine_window(scores: dict[int, float], peak: int, radius: int, hz: int) -> set[int]:
        grid = _grid(peak, track.average_rate, track.frames, radius, hz)
        refine_block(scores, grid)
        return grid

    initial = score(
        {i: data for i, (flags, data) in pool.items() if any(m in flags for m in modes)}
    )
    results = {}
    for mode in modes:
        scores = {i: s for i, s in initial.items() if mode in pool[i][0]}
        stages = {"sample": _rank(scores, step, track.time_base)}
        if refine:
            # Freeze all optional extra centers so dense local scores cannot select them.
            centers = _centers(scores, track.average_rate, expand_regions) if expand_regions else []
            coarse = sorted(scores) if offset_windows else []
            if mode != "base":
                # A false local peak can crowd the original matches out of the top ten.
                anchors = {i: score for i, score in scores.items() if "base" in pool[i][0]}
                stages["anchors"] = _rank(anchors, step, track.time_base)
            primary: set[int] = set()
            for label, radius, hz in (("second", 20, 1), ("tenth", 5, 10)):
                peaks = _centers(scores, track.average_rate, regions if hz == 1 else 1)
                if len(peaks) == 2:
                    radius = 10
                # Freeze centers before decoding. Never scan the gap between disjoint windows.
                for peak in peaks:
                    primary.update(refine_window(scores, peak, radius, hz))
                stages[label] = _rank(scores, step, track.time_base)
                if regions == 2:
                    stages[label]["centers"] = peaks
            if expand_regions is not None:
                previous = len(scores)
                windows = [_window(centers[0], primary, scores, step, track.time_base)]
                blocks = None
                if offset_windows and len(centers) == 3:
                    standard = set().union(
                        *(_grid(i, track.average_rate, track.frames, 10, 1) for i in centers[1:])
                    )
                    if len(standard - scores.keys()) == 40:
                        blocks = split_windows(centers, coarse, primary, track.average_rate)
                for pos, peak in enumerate(centers[1:]):
                    if blocks is None:
                        grid = refine_window(scores, peak, 10, 1)
                    else:
                        grid = {peak}
                        for block in blocks[pos]:
                            refine_block(scores, block)
                            grid.update(block)
                    windows.append(_window(peak, grid, scores, step, track.time_base))

                def order(name: str) -> list[int]:
                    return [h["source_frame_idx"] for h in stages[name]["hits"]]

                choices = _suggestions(
                    order("tenth"),
                    [w["hits"][0]["source_frame_idx"] for w in windows[1:]],
                    order("anchors" if mode != "base" else "sample"),
                    order("sample"),
                    track.average_rate,
                )
                # This list is ordered for review. Cosines are preserved but are not sorted.
                stages["expanded"] = dict(
                    count=len(scores),
                    added=len(scores) - previous,
                    requested_regions=expand_regions,
                    actual_regions=len(centers),
                    centers=centers,
                    insufficient_regions=len(centers) < expand_regions,
                    windows=windows,
                    hits=[_hit(i, scores, step, track.time_base) for i in choices],
                )
                if offset_windows:
                    stages["expanded"]["offset_windows"] = dict(
                        applied=blocks is not None,
                        blocks=[[sorted(b) for b in pair] for pair in blocks or ()],
                    )
        results[mode] = stages
    return results


def search(
    root: Path,
    samples: Path,
    video: str,
    encoder: SigLIP2Encoder,
    *,
    query: str | None = None,
    reference: bytes | None = None,
    strategy: str = "uniform",
    refine: bool = False,
    regions: int = 1,
    expand_regions: int | None = None,
    offset_windows: bool = False,
    scratch: Path | None = None,
) -> dict:
    """Return local PTS matches only. Never create canonical ordinals or submit results."""
    if (
        not encoder.local_files_only
        or ":" in video
        or "/" in video
        or "\\" in video
        or strategy not in ("base", "uniform", "scene", "compare")
    ):
        raise ValueError("Expected a local encoder, bare LHE ID and known strategy")
    if (
        (query is None) == (reference is None)
        or (query is not None and (not query.strip() or len(query) > 4096))
        or (reference is not None and not 0 < len(reference) <= 8 << 20)
    ):
        raise ValueError("Provide one short query or one local image")
    if type(regions) is not int or regions not in (1, 2) or (regions == 2 and not refine):
        raise ValueError("Two-region search requires refinement")
    if expand_regions is not None and (
        type(expand_regions) is not int
        or not 1 <= expand_regions <= 5
        or not refine
        or regions != 1
    ):
        raise ValueError("Expansion needs --refine and 1 to 5 regions without split search")
    if offset_windows and (strategy != "uniform" or expand_regions != 3):
        raise ValueError("Offset windows require uniform refinement with three expanded regions")
    path = _direct(root / "small" / "LHE" / f"{video}.mp4")
    if scratch is not None and scratch.absolute().is_relative_to(root.absolute()):
        raise ValueError("Keep scratch storage outside the input tree")
    modes = ("base", "uniform", "scene") if strategy == "compare" else (strategy,)
    with verified_source(path, scratch) as (handle, digest):
        try:
            import av
        except ImportError as exc:
            raise RuntimeError("Use the local competition environment with PyAV") from exc
        with av.open(handle, format="mp4", options={"enable_drefs": "0"}) as media:
            if len(media.streams.video) != 1:
                raise ValueError("Expected one video stream")
            track = media.streams.video[0]
            track.thread_count = 2
            pool, step = _candidates(root, samples, video, track, digest)
            tb = str(track.time_base)
            if query is not None:
                vectors = _text(encoder, query.strip(), False)[0]
            else:
                vectors = _unit(encoder.encode_images([reference]))
            result = _search(
                media,
                encoder,
                vectors,
                pool,
                step,
                modes,
                refine,
                regions,
                expand_regions,
                offset_windows,
            )
    return dict(video_id=video, time_base=tb, model_fingerprint=encoder.fingerprint, results=result)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--samples", required=True, type=Path)
    parser.add_argument("--video", required=True)
    parser.add_argument("--scratch", type=Path, help="Spool one verified source on local storage")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--query")
    group.add_argument("--reference", type=Path)
    parser.add_argument(
        "--strategy", choices=("base", "uniform", "scene", "compare"), default="uniform"
    )
    parser.add_argument("--refine", action="store_true")
    windows = parser.add_mutually_exclusive_group()
    windows.add_argument(
        "--regions", type=int, choices=(1, 2), default=1, help="Split --refine across coarse peaks"
    )
    windows.add_argument(
        "--expand-regions",
        type=int,
        choices=range(1, 6),
        metavar="N",
        help="With --refine, keep the original top ten and add a separate review list "
        "for up to N distinct regions. Use 1 to diversify existing hits, or 2–5 to "
        "add up to 20 images per extra region per strategy. The first match stays fixed.",
    )
    parser.add_argument(
        "--offset-windows",
        action="store_true",
        help="Experimental: split each additional region into two 10-image scans halfway "
        "to neighboring coarse samples. Requires --strategy uniform --refine "
        "--expand-regions 3. Falls back to centered scans at boundaries or overlaps.",
    )
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    cfg = yaml.safe_load((ROOT / "config/settings.yaml").read_text(encoding="utf-8"))["models"][
        "visual"
    ]
    encoder = SigLIP2Encoder(
        cfg["model_name"],
        revision=cfg["revision"],
        device=args.device,
        cache_dir=ROOT / cfg["cache_dir"],
        local_files_only=True,
        batch_size=2,
        max_batch_size=2,
    )
    try:
        result = search(
            args.root,
            args.samples,
            args.video,
            encoder,
            query=args.query,
            reference=_read(args.reference, 8 << 20) if args.reference else None,
            strategy=args.strategy,
            refine=args.refine,
            regions=args.regions,
            expand_regions=args.expand_regions,
            offset_windows=args.offset_windows,
            scratch=args.scratch,
        )
    except (KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        parser.error(str(exc))
    finally:
        encoder.unload()
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
