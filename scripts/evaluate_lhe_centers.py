"""Offline comparison of LHE centers using held-out image embeddings.

The proxy target is an adjacent sampled frame, not a short annotated action.
Queries never compete against their own fold. No model or service is opened.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.search_lhe_scenes import _centers

POLICIES = ("baseline", "anchor_2", "anchor_3", "spread_3")


def center_choices(
    scores: dict[int, float], anchors: dict[int, float], fps: Fraction
) -> dict[str, list[int]]:
    """Preserve the strongest peak and change at most one of three regions."""
    if fps <= 0 or not all(np.isfinite(s) for s in (*scores.values(), *anchors.values())):
        raise ValueError("Expected finite scores and a positive frame rate")
    coarse = sorted(scores, key=lambda i: (-scores[i], i))[:10]
    base = sorted(anchors, key=lambda i: (-anchors[i], i))[:10]
    peaks = _centers({i: scores[i] for i in coarse}, fps, 3)
    if len(peaks) != 3:
        raise ValueError("Three distinct centers require three separated coarse peaks")
    choices = {name: peaks.copy() for name in POLICIES}
    for name, pos in (("anchor_2", 1), ("anchor_3", 2)):
        keep = peaks[:pos] + peaks[pos + 1 :]
        choices[name][pos] = next(
            (i for i in base if all(abs(i - k) > 40 * fps for k in keep)), peaks[pos]
        )
    # max breaks a tie by original coarse rank. At least peaks[2] is admissible.
    choices["spread_3"][2] = max(coarse, key=lambda i: min(abs(i - k) for k in peaks[:2]))
    return choices


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _inputs(root: Path, keyframes: Path, video: str) -> tuple:
    """Check row order, image bytes and integer clocks before any retrieval."""
    matrix = root / f"{video}.npy"
    info = root / f"{video}.json"
    source = keyframes / f"{video}.json"
    mapping = json.loads(info.read_bytes())
    manifest = json.loads(source.read_bytes())
    vectors = np.load(matrix, allow_pickle=False, mmap_mode="r")
    if (
        mapping["batch_id"] != "vbs-lhe"
        or mapping["video_id"] != video
        or manifest["video_id"] != video
        or mapping["model_fingerprint"] != root.name
        or len(mapping["frames"]) != 24
        or len(manifest["frames"]) != 24
        or vectors.shape != (24, mapping["vector_dimension"])
        or vectors.dtype != np.float16
        or not np.isfinite(vectors).all()
    ):
        raise ValueError(f"Incompatible LHE index: {video}")
    fps = Fraction(manifest["fps_num"], manifest["fps_den"])
    clock = Fraction(manifest["time_base"])
    indices, hashes = [], []
    rows = zip(mapping["frames"], manifest["frames"], strict=True)
    for ordinal, (frame, ref) in enumerate(rows, 1):
        idx = ref["source_frame_idx"]
        image = keyframes / video / f"{ordinal:05d}.webp"
        if (
            frame["video_id"] != video
            or frame["batch_id"] != "vbs-lhe"
            or frame["source_sha256"] != manifest["source_sha256"]
            or frame["keyframe_ordinal"] != ordinal
            or frame["source_frame_idx"] != idx
            or (indices and idx <= indices[-1])
            or ref["pts"] * clock * fps != idx
            or frame["pts"] != ref["pts"]
            or frame["time_base"] != manifest["time_base"]
            or (frame["fps_num"], frame["fps_den"]) != (fps.numerator, fps.denominator)
            or frame["timestamp_ms"] != round(1000 * idx / fps)
            or ref["file"] != image.name
            or Path(frame["image_uri"]) != image
            or _sha(image) != ref["sha256"]
        ):
            raise ValueError(f"Unverified row {video} #{ordinal}")
        indices.append(idx)
        hashes.append(ref["sha256"])
    receipts = dict(matrix=_sha(matrix), mapping=_sha(info), manifest=_sha(source))
    return indices, hashes, fps, vectors, receipts


def _folds(indices: list[int], hashes: list[str], fps: Fraction, vectors: np.ndarray) -> list[dict]:
    x = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    if not (np.isfinite(norms) & (norms > 0)).all():
        raise ValueError("Degenerate visual features")
    x = x / norms
    positions = {value: k for k, value in enumerate(indices)}
    rows = []
    for parity in (0, 1):
        pool = list(range(parity, 24, 2))
        queries = [i for i in range(1, 23) if i % 2 != parity]
        block = x[pool] @ x[queries].T
        for col, query in enumerate(queries):
            scores = {indices[k]: float(block[j, col]) for j, k in enumerate(pool)}
            anchors = {indices[k]: scores[indices[k]] for k in (pool[2], pool[7])}
            picks = center_choices(scores, anchors, fps)
            chosen = {name: [positions[i] for i in hits] for name, hits in picks.items()}
            repeated = any(
                hashes[query] == hashes[k] or np.array_equal(vectors[query], vectors[k])
                for k in pool
            )
            rows.append(dict(query=query, parity=parity, repeated=repeated, choices=chosen))
    return rows


def _metrics(rows: list[dict], *, unique: bool) -> dict:
    """Average over every cyclic assignment of labels in the same video and fold."""
    result = {name: {"hits": 0, "null": 0.0, "gained": 0, "lost": 0} for name in POLICIES}
    count = 0
    for parity in (0, 1):
        fold = [r for r in rows if r["parity"] == parity and not (unique and r["repeated"])]
        labels = [r["query"] for r in fold]
        count += len(fold)
        for row in fold:
            base = any(abs(i - row["query"]) == 1 for i in row["choices"]["baseline"])
            for name, centers in row["choices"].items():
                # Each prediction faces every label exactly once in the full rotation set.
                adjacent = {i + step for i in centers for step in (-1, 1)}
                hit = row["query"] in adjacent
                result[name]["hits"] += int(hit)
                result[name]["gained"] += int(hit and not base)
                result[name]["lost"] += int(base and not hit)
                result[name]["null"] += len(adjacent.intersection(labels)) / len(labels)
    return dict(queries=count, policies=result)


def _summary(videos: list[dict]) -> dict:
    """Paired cluster bootstrap: draw whole videos, never individual queries."""
    counts = np.array([v["queries"] for v in videos])
    if not counts.sum():
        return {"queries": 0}
    rng = np.random.default_rng(35)
    draws = rng.integers(0, len(videos), size=(2000, len(videos)))
    denominator = counts[draws].sum(axis=1)
    baseline = np.array([v["policies"]["baseline"]["hits"] for v in videos])
    summary = {}
    for name in POLICIES:
        values = [v["policies"][name] for v in videos]
        hits = np.array([r["hits"] for r in values])
        delta = (hits - baseline)[draws].sum(axis=1)
        ci = np.quantile(delta[denominator > 0] / denominator[denominator > 0], [0.025, 0.975])
        summary[name] = dict(
            hits=int(hits.sum()),
            rate=float(hits.sum() / counts.sum()),
            null_rate=float(sum(r["null"] for r in values) / counts.sum()),
            gains=sum(r["gained"] for r in values),
            losses=sum(r["lost"] for r in values),
            delta_ci95=ci.tolist(),
        )
    return dict(queries=int(counts.sum()), policies=summary)


def evaluate(root: Path, keyframes: Path, exclude: set[str]) -> dict:
    """Test all remaining LHE IDs, rejecting missing files instead of dropping videos."""
    all_ids = {f"LHE{k:02d}" for k in range(1, 76)}
    if not exclude < all_ids or not re.fullmatch("[0-9a-f]{16}", root.name):
        raise ValueError("Expected LHE exclusions and a model fingerprint directory")
    results = {}
    for video in sorted(all_ids - exclude):
        indices, hashes, fps, matrix, receipts = _inputs(root, keyframes, video)
        rows = _folds(indices, hashes, fps, matrix)
        results[video] = dict(
            fps=str(fps),
            min_gap_seconds=float(min(np.diff(indices)) / fps),
            receipts=receipts,
            rows=rows,
            all=_metrics(rows, unique=False),
            unique=_metrics(rows, unique=True),
        )
    return dict(
        model=root.name,
        excluded=sorted(exclude),
        videos=results,
        all=_summary([r["all"] for r in results.values()]),
        unique=_summary([r["unique"] for r in results.values()]),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrices", type=Path, required=True)
    parser.add_argument("--keyframes", type=Path, required=True)
    parser.add_argument("--exclude", nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = evaluate(args.matrices, args.keyframes, set(args.exclude))
    data = (json.dumps(result, indent=1, allow_nan=False) + "\n").encode()
    if args.out.exists():
        if args.out.read_bytes() != data:
            parser.error("Results changed, supply a new output path")
    else:
        with args.out.open("xb") as out:
            out.write(data)
    print(
        json.dumps(dict(videos=len(result["videos"]), all=result["all"], unique=result["unique"]))
    )


if __name__ == "__main__":
    main()
