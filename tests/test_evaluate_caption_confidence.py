"""Regression tests for CPU-only, video-disjoint caption screening."""

import json
from pathlib import Path

import numpy as np
import pytest

from scripts import evaluate_caption_confidence as audit
from src.embedding import domain_captions as dc


@pytest.fixture
def reviews(tmp_path: Path):
    bank = np.eye(len(dc._V3C), 768, dtype=np.float32)
    rows = []
    for number, (values, label) in enumerate(
        [((1, 0), "supported"), ((1, 1), "partial"), ((2, 1), "wrong"), ((1, 0), "supported")]
    ):
        video = f"{number + 1:05d}"
        image = tmp_path / f"{video}.webp"
        image.write_bytes(b"new content")
        frame = dict(
            video_id=video,
            batch_id="vbs-v3c",
            keyframe_ordinal=1,
            source_frame_idx=3,
            image_uri=str(image),
        )
        meta = dict(**frame, frames=[frame], model_fingerprint=dc.MODEL_ID)
        (tmp_path / f"{video}.json").write_text(json.dumps(meta))
        matrix = np.zeros((1, 768), dtype=np.float16)
        matrix[0, :2] = values
        np.save(tmp_path / f"{video}.npy", matrix)
        rows.append(
            dict(
                video=video,
                ordinal=1,
                source=3,
                split="calibration" if number < 2 else "test",
                label=label,
                caption=dc._V3C[0],
            )
        )
    return rows, tmp_path, bank


@pytest.mark.parametrize("metric", ["cosine", "margin"])
def test_threshold_uses_only_calibration_and_keeps_ties(reviews, metric: str) -> None:
    report = audit.evaluate(*reviews, metric=metric, retain=0.5)
    assert report["cutoff"] == 1
    assert report["calibration"]["coverage"] == 0.5
    test = report["test"]
    assert test["retained"] == {"frames": 1, "supported": 1, "partial": 0, "wrong": 0}
    assert test["abstained"]["wrong"] == 1
    assert test["baseline"]["frames"] == 2
    assert audit.evaluate(*reviews, metric=metric, retain=0.51)["test"]["coverage"] == 1


@pytest.mark.parametrize(
    ("changes", "reason"),
    [
        (dict(video="00001", ordinal=2), "shared"),
        (dict(video="00003"), "Duplicate"),
        (dict(ordinal=0), "metadata"),
        (dict(source=0), "mismatch"),
        (dict(caption="Different text"), "changed"),
        (dict(sha256="0" * 64), "image changed"),
        (dict(label="unknown"), "Invalid"),
    ],
)
def test_rejects_leakage_or_stale_review(reviews, changes: dict, reason: str) -> None:
    reviews[0][-1].update(changes)
    with pytest.raises(ValueError, match=reason):
        audit.evaluate(*reviews)


def test_no_frames_above_threshold_is_valid(reviews) -> None:
    rows, root, bank = reviews
    report = audit.evaluate(rows[:-1], root, bank, retain=0.5)
    assert report["test"]["coverage"] == 0
    assert report["test"]["retained"]["frames"] == 0
    with pytest.raises(ValueError, match="both"):
        audit.evaluate(rows[:2], root, bank)
    with pytest.raises(ValueError, match="coverage"):
        audit.evaluate(rows, root, bank, retain=0)
