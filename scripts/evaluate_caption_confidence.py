"""Evaluate abstention on reviewed V3C templates using saved SigLIP2 vectors only.

Pass a JSON array of calibration and test reviews, the local V3C embedding
directory, and a .npy matrix of text embeddings in the current template order.
Each review records split, video, one-based ordinal, source frame index (source),
caption and label (supported, partial or wrong). An optional sha256 binds a
review to the image file. The margin is the best minus second-best cosine.
Output goes to stdout. The retained fraction on test videos may differ.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.embedding import domain_captions as dc

_LABELS = ("supported", "partial", "wrong")


def _frame(root: Path, video: str, ordinal: int, source: int, digest: str | None) -> np.ndarray:
    metadata = json.loads((root / f"{video}.json").read_bytes())
    frames = metadata["frames"]
    if (
        metadata["model_fingerprint"] != dc.MODEL_ID
        or metadata["batch_id"] != "vbs-v3c"
        or metadata["video_id"] != video
        or not 1 <= ordinal <= len(frames)
    ):
        raise ValueError("Unexpected V3C embedding metadata")
    frame = frames[ordinal - 1]
    if (
        frame["batch_id"] != "vbs-v3c"
        or frame["video_id"] != video
        or frame["keyframe_ordinal"] != ordinal
        or frame["source_frame_idx"] != source
    ):
        raise ValueError("Frame mismatch")
    if digest is not None:
        with Path(frame["image_uri"]).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError("Reviewed image changed")
    matrix = np.load(root / f"{video}.npy", mmap_mode="r", allow_pickle=False)
    if matrix.shape != (len(frames), 768) or matrix.dtype != np.float16:
        raise ValueError("Unexpected V3C frame matrix")
    return matrix[ordinal - 1].copy()


def _counts(rows: list[dict]) -> dict:
    counts = Counter(row["label"] for row in rows)
    return {"frames": len(rows), **{label: counts[label] for label in _LABELS}}


def evaluate(
    reviews: list[dict],
    root: Path,
    bank: np.ndarray,
    *,
    retain: float = 2 / 3,
    metric: str = "cosine",
) -> dict:
    """Freeze a minimum calibration coverage, then audit both video-disjoint sets."""
    if (
        metric not in {"cosine", "margin"}
        or not 0 < retain <= 1
        or bank.shape != (len(dc._V3C), 768)
    ):
        raise ValueError("Invalid target coverage or text bank")
    vectors = dc._unit(bank)
    splits: dict[str, list[dict]] = {"calibration": [], "test": []}
    videos = {}
    seen = set()
    for row in reviews:
        split, video, ordinal = row["split"], row["video"], row["ordinal"]
        if (
            split not in splits
            or row["label"] not in _LABELS
            or not isinstance(video, str)
            or not re.fullmatch(r"[0-9]{5}", video)
            or type(ordinal) is not int
            or type(row["source"]) is not int
        ):
            raise ValueError("Invalid caption review")
        if videos.setdefault(video, split) != split or (video, ordinal) in seen:
            raise ValueError("Duplicate frame or video shared between splits")
        seen.add((video, ordinal))
        values = _frame(root, video, ordinal, row["source"], row.get("sha256"))
        scores = (dc._unit(values[None, :]) @ vectors.T)[0]
        winner = int(scores.argmax())
        if dc._V3C[winner] != row["caption"]:
            raise ValueError(f"Reviewed caption has changed for {video}/{ordinal}")
        margin = float(scores[winner] - np.partition(scores, -2)[-2])
        splits[split].append(
            dict(
                video=video,
                ordinal=ordinal,
                label=row["label"],
                cosine=float(scores[winner]),
                margin=margin,
            )
        )
    if not all(splits.values()):
        raise ValueError("Require both calibration and test videos")
    scores = sorted((row[metric] for row in splits["calibration"]), reverse=True)
    cutoff = scores[math.ceil(retain * len(scores)) - 1]
    report = {
        "templates": dc.V3C_FINGERPRINT,
        "text_matrix_sha256": hashlib.sha256(bank.tobytes()).hexdigest(),
        "metric": metric,
        "target_coverage": retain,
        "cutoff": cutoff,
    }
    for split, rows in splits.items():
        for row in rows:
            row["keep"] = row[metric] >= cutoff
        keep = [row for row in rows if row["keep"]]
        report[split] = {
            "videos": len({row["video"] for row in rows}),
            "baseline": _counts(rows),
            "retained": _counts(keep),
            "abstained": _counts([row for row in rows if not row["keep"]]),
            "coverage": len(keep) / len(rows),
            "rows": rows,
        }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reviews", type=Path)
    parser.add_argument("embedding_root", type=Path)
    parser.add_argument("text_bank", type=Path)
    parser.add_argument("--retain", type=float, default=2 / 3)
    parser.add_argument("--metric", choices=["cosine", "margin"], default="cosine")
    args = parser.parse_args()
    result = evaluate(
        json.loads(args.reviews.read_bytes()),
        args.embedding_root,
        np.load(args.text_bank, allow_pickle=False),
        retain=args.retain,
        metric=args.metric,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
