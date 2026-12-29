"""Small, synthetic offline checks for the paired spatial experiment."""

from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path

import pytest

from scripts.evaluate_object_relations import _labels, evaluate, metrics


def _sha(file: Path) -> str:
    return hashlib.sha256(file.read_bytes()).hexdigest()


@pytest.fixture
def trial(tmp_path):
    panel = tmp_path / "panel.json"
    judgments = tmp_path / "labels.json"
    archive = tmp_path / "detections.zip"
    images = tmp_path / "images"
    (images / "Sample").mkdir(parents=True)
    rows = []
    labels = []
    left = [0.0, 0.0, 0.3, 0.3]
    right = [0.7, 0.7, 1.0, 1.0]
    with zipfile.ZipFile(archive, "w") as z:
        for i in range(6):
            code = f"r{i}"
            video = f"Sample_{i:04d}"
            file = images / "Sample" / f"{i:04d}_00001.jpg"
            file.write_bytes(f"synthetic fixture {i}".encode())
            rows.append(
                dict(
                    video_id=video,
                    keyframe_ordinal=1,
                    source_frame_idx=20,
                    timestamp_ms=980,
                    id=code,
                    object="Person",
                    image_sha256=_sha(file),
                )
            )
            score = 0.92 - i * 0.04
            boxes = [left, right] if i == 5 else [right, left]
            z.writestr(
                f"objects/{video}/001.json",
                json.dumps(
                    dict(
                        detection_scores=[score, score],
                        detection_class_entities=["Fish", "Person"],
                        detection_boxes=boxes,
                        source_frame_idx=20,
                        timestamp_ms=980,
                    )
                ),
            )
            # r0 is a false positive, r1 is unjudgeable, r2 has a reversed label.
            x, y = [("X", "X"), ("?", "?"), ("L", "A"), ("R", "B"), ("R", "B"), ("L", "A")][i]
            labels.append(dict(id=code, x=x, y=y))
    panel.write_text(json.dumps(dict(candidates=rows, source_sha256=_sha(archive))))
    judgments.write_text(json.dumps(dict(panel_sha256=_sha(panel), labels=labels)))
    return panel, judgments, archive, images


def test_match_changes_order_and_supports_audit_of_wrong_votes(trial):
    report = evaluate(*trial)
    ranks = report["ranks"]["Person"]
    assert ranks["L"]["baseline"] == ranks["R"]["baseline"] == [f"r{i}" for i in range(6)]
    assert ranks["L"]["votes"] == ["r5"]
    assert ranks["L"]["graph"] == ["r5", "r0", "r1", "r2", "r3", "r4"]
    assert ranks["R"]["graph"] == ranks["R"]["baseline"]
    assert report["metrics"]["primary"]["overall"]["improved"] == 2
    assert report["vote_checks"]["Person"] == dict(
        correct=6, opposite=2, missing=2, uncertain=2, aligned=0
    )
    assert report["metrics"]["exclude_uncertain"]["queries"][0]["baseline"]["n"] == 5


def test_held_labels_cannot_drive_reranking(trial):
    before = evaluate(*trial)
    labels = trial[1]
    payload = json.loads(labels.read_bytes())
    for row in payload["labels"]:
        row.update(x="X", y="X")
    labels.write_text(json.dumps(payload))
    after = evaluate(*trial)
    assert before["ranks"] == after["ranks"]
    assert after["metrics"]["primary"]["overall"]["baseline"]["mean_ap"] is None


@pytest.mark.parametrize(
    "target,reason", [(0, "another panel"), (2, "release changed"), (3, "Stale source")]
)
def test_stale_inputs_rejected(trial, target, reason):
    file = trial[target]
    if target == 3:
        file = file / "Sample/0000_00001.jpg"
    file.write_bytes(file.read_bytes() + b" ")
    with pytest.raises(ValueError, match=reason):
        evaluate(*trial)


def test_unique_valid_and_complete_labels():
    label = dict(id="A", x="L", y="A")
    for items in ([], [label, label], [dict(label, y="L")], [dict(label, x="?")]):
        with pytest.raises(ValueError):
            _labels(items, {"A"})


def test_opposite_is_distinct_from_missing_and_ambiguous():
    labels = dict(a=("?", "?"), b=("L", "A"), c=("X", "X"), d=("R", "N"))
    result = metrics(list(labels), labels, "L")
    assert result["opposite5"] == 1 and result["correct5"] == 1
    assert result["ap"] == 0.5
    assert metrics(list(labels), labels, "L", omit_uncertain=True)["ap"] == 1.0
