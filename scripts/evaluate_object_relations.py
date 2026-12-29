"""Measure directional graph reranking on fixed, independently labelled MVK1 frames.

Each pool contains one candidate per video and a single confident detection of
each requested class. The baseline sees class scores only. Ranking is completed
before the visual judgements are loaded. No model or service is needed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import zipfile
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from statistics import mean

import numpy as np
import yaml

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import PROJECT_ROOT
from src.graph.fusion import FusionWeights, fuse
from src.graph.object_graph import FrameRef, ObjectGraphIndex

_BATCH = "vbs-mvk1"
_WORDS = {"L": "left of", "R": "right of", "A": "above", "B": "below"}
_FLIP = {"L": "R", "R": "L", "A": "B", "B": "A"}
_CLASSES = ("Person", "Sea turtle", "Plant", "Jellyfish")


def _sha(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _verify(rows: list[dict], images: Path) -> None:
    if not 1 <= len(rows) <= 1000:
        raise ValueError("Expected 1 to 1000 frozen candidates")
    videos, ids, pixels = set(), set(), set()
    for row in rows:
        video, ordinal, code = row["video_id"], row["keyframe_ordinal"], row["id"]
        if (
            not re.fullmatch(r"[A-Za-z0-9_]{1,110}_[0-9]{4,6}", video)
            or not re.fullmatch(r"[A-Za-z0-9_-]{1,32}", code)
            or type(ordinal) is not int
            or not 1 <= ordinal < 100000
            or row["object"] not in _CLASSES
        ):
            raise ValueError("Invalid MVK1 candidate")
        if code in ids or video in videos or row["image_sha256"] in pixels:
            raise ValueError("Duplicate code, video or image")
        ids.add(code)
        videos.add(video)
        pixels.add(row["image_sha256"])
        folder, stem = video.rsplit("_", 1)
        file = images / folder / f"{stem}_{ordinal:05d}.jpg"
        if _sha(file) != row["image_sha256"]:
            raise ValueError(f"Stale source image {code}")


def _index(rows: list[dict], archive: zipfile.ZipFile) -> ObjectGraphIndex:
    classes, frames, values = {}, [], []
    for i, row in enumerate(rows):
        v, k, idx = row["video_id"], row["keyframe_ordinal"], row["source_frame_idx"]
        member = archive.getinfo(f"objects/{v}/{k:03d}.json")
        if member.file_size > 1 << 20:
            raise ValueError("Oversized detector member")
        doc = json.loads(archive.read(member))
        if idx != doc["source_frame_idx"] or row["timestamp_ms"] != doc["timestamp_ms"]:
            raise ValueError("Detector identity mismatch")
        frames.append(FrameRef(v, k, idx))
        for name, score, box in zip(
            doc["detection_class_entities"],
            doc["detection_scores"],
            doc["detection_boxes"],
            strict=True,
        ):
            values.append((i, classes.setdefault(name, len(classes)), score, *box))
    matrix = np.asarray(values, dtype=float).reshape(-1, 7)
    return ObjectGraphIndex(
        _BATCH, list(classes), frames, matrix[:, 0], matrix[:, 1], matrix[:, 2], matrix[:, 3:]
    )


def _confidence(graph: ObjectGraphIndex, name: str) -> list[float]:
    """Determine a fixed order without consulting any coordinates."""
    values = np.zeros(len(graph.frames))
    for term in ("Fish", name):
        relevant = np.isin(graph.det_class, list(graph.vocabulary.lookup(term))) & (
            graph.det_score >= graph.match_confidence
        )
        hits = graph.det_frame[relevant]
        if len(hits) != len(values) or len(np.unique(hits)) != len(values):
            raise ValueError(f"Need exactly one detection per frame for {term}")
        values[hits] += graph.det_score[relevant] / 2
    return values.tolist()


def rank_pool(rows: list[dict], graph: ObjectGraphIndex, weights: FusionWeights) -> dict:
    """Run the object channel and RRF with a locked prior and no extra candidates."""
    if not rows:
        raise ValueError("Empty pool")
    name = rows[0]["object"]
    if len(rows) != len(graph.frames) or any(r["object"] != name for r in rows):
        raise ValueError("Pool mismatch")
    codes = {row["video_id"]: row["id"] for row in rows}
    conf = _confidence(graph, name)
    order = sorted(range(len(rows)), key=lambda i: (-conf[i], rows[i]["id"]))
    prior_rows = []
    for rank, i in enumerate(order, 1):
        r, f = rows[i], graph.frames[i]
        if (r["video_id"], r["keyframe_ordinal"], r["source_frame_idx"]) != (
            f.video_id,
            f.keyframe_ordinal,
            f.source_frame_idx,
        ):
            raise ValueError("Frame mismatch")
        prior_rows.append(
            dict(
                batch_id=_BATCH,
                video_id=f.video_id,
                keyframe_ordinal=f.keyframe_ordinal,
                source_frame_idx=f.source_frame_idx,
                rank=rank,
            )
        )
    n = len(rows)
    prior = {(f["video_id"], f["source_frame_idx"]): 1 - i / n for i, f in enumerate(prior_rows)}

    def ranking(text: str) -> tuple[list[str], list[str]]:
        query = graph.parse(text)
        if len(query.nodes) != 2 or len(query.edges) != 1:
            raise ValueError(f"Failed to parse {text}")
        matches = (
            [] if query.unverified else graph.search(query, limit=n, max_candidates=n, prior=prior)
        )
        votes = [
            dict(**m, batch_id=_BATCH, fraction=m["score"]) for m in matches if m["score"] == 1
        ]
        output = fuse(prior_rows, [], votes, weights=weights, limit=n)
        ids = [codes[h["video_id"]] for h in output]
        if len(set(ids)) != n:
            raise ValueError("Reranking changed candidate membership")
        return ids, [codes[v["video_id"]] for v in votes]

    old = [codes[h["video_id"]] for h in prior_rows]
    if ranking(f"fish behind {name.lower()}") != (old, []):
        raise ValueError("Unverified depth received credit")
    probes = {}
    for direction, phrase in _WORDS.items():
        text = f"fish {phrase} {name.lower()}"
        new, votes = ranking(text)
        if ranking(f"{name.lower()} {_WORDS[_FLIP[direction]]} fish") != (new, votes):
            raise ValueError("Swapping subject and inverse did not preserve ranks")
        probes[direction] = dict(query=text, baseline=old, graph=new, votes=votes)
    for d in ("L", "A"):
        if set(probes[d]["votes"]).intersection(probes[_FLIP[d]]["votes"]):
            raise ValueError("Both directions received credit for the same unique pair")
    return probes


def _labels(items: list[dict], ids: set[str]) -> dict:
    result = {}
    for item in items:
        x, y, code = item["x"], item["y"], item["id"]
        if code in result or not (
            (x in ("L", "N", "R") and y in ("A", "N", "B")) or (x == y and x in ("X", "?"))
        ):
            raise ValueError("Duplicate ID or invalid judgement")
        result[code] = (x, y)
    if result.keys() != ids:
        raise ValueError("Every candidate needs exactly one judgement")
    return result


def metrics(
    order: list[str], labels: dict, direction: str, *, omit_uncertain: bool = False
) -> dict:
    """Measure slots and AP. Unknowns receive no credit unless omitted from both orders."""
    axis = 0 if direction in ("L", "R") else 1
    values = [
        labels[code][axis] for code in order if not omit_uncertain or labels[code][axis] != "?"
    ]
    pos = [i for i, value in enumerate(values, 1) if value == direction]
    return dict(
        n=len(values),
        positives=len(pos),
        slots=min(5, len(values)),
        hit1=int(values[:1] == [direction]),
        correct5=values[:5].count(direction),
        opposite5=values[:5].count(_FLIP[direction]),
        ap=mean(j / i for j, i in enumerate(pos, 1)) if pos else None,
    )


def _summary(results: list[dict]) -> dict:
    total = {}
    for branch in ("baseline", "graph"):
        rows = [r[branch] for r in results]
        ap = [r["ap"] for r in rows if r["ap"] is not None]
        total[branch] = {
            k: sum(r[k] for r in rows) for k in ("slots", "hit1", "correct5", "opposite5")
        }
        total[branch].update(mean_ap=mean(ap) if ap else None, with_positives=len(ap))
    delta = [r["graph"]["correct5"] - r["baseline"]["correct5"] for r in results]
    total.update(
        queries=len(results),
        improved=sum(d > 0 for d in delta),
        worse=sum(d < 0 for d in delta),
        same=delta.count(0),
    )
    return total


def evaluate(panel: Path, judgments: Path, objects: Path, images: Path) -> dict:
    """Validate release and image digests, then grade the frozen paired rankings."""
    payload = panel.read_bytes()
    spec = json.loads(payload)
    if spec["source_sha256"] != _sha(objects):
        raise ValueError("Detector release changed")
    _verify(spec["candidates"], images)
    pools = defaultdict(list)
    for row in spec["candidates"]:
        pools[row["object"]].append(row)
    cfg = yaml.safe_load((PROJECT_ROOT / "config/settings.yaml").read_text(encoding="utf8"))
    weights = FusionWeights.from_mapping(cfg["graph"]["fusion"])
    with zipfile.ZipFile(objects) as archive:
        ranks = {
            name: rank_pool(rows, _index(rows, archive), weights) for name, rows in pools.items()
        }

    raw = judgments.read_bytes()
    annotations = json.loads(raw)
    if annotations["panel_sha256"] != hashlib.sha256(payload).hexdigest():
        raise ValueError("Judgements reference another panel")
    labels = _labels(annotations["labels"], {r["id"] for r in spec["candidates"]})
    report = dict(
        panel_sha256=annotations["panel_sha256"],
        judgments_sha256=hashlib.sha256(raw).hexdigest(),
        weights=asdict(weights),
        candidates=len(labels),
        ranks=ranks,
        labels={},
        metrics={},
        vote_checks={},
    )
    for name, rows in pools.items():
        xs = [labels[r["id"]][0] for r in rows]
        report["labels"][name] = dict(
            paired=len(xs) - xs.count("X") - xs.count("?"),
            missing=xs.count("X"),
            uncertain=xs.count("?"),
        )
        # A geometric match can still involve a misclassified object. Count
        # directional claims independently of how far up the frame moved.
        votes = dict(correct=0, opposite=0, aligned=0, missing=0, uncertain=0)
        for direction, result in ranks[name].items():
            axis = 0 if direction in ("L", "R") else 1
            codes = {
                direction: "correct",
                _FLIP[direction]: "opposite",
                "N": "aligned",
                "X": "missing",
                "?": "uncertain",
            }
            for code in result["votes"]:
                votes[codes[labels[code][axis]]] += 1
        report["vote_checks"][name] = votes
    for omit, key in [(False, "primary"), (True, "exclude_uncertain")]:
        records = []
        for name, directions in ranks.items():
            for direction, result in directions.items():
                data = {
                    branch: metrics(result[branch], labels, direction, omit_uncertain=omit)
                    for branch in ("baseline", "graph")
                }
                records.append(dict(group=name, query=result["query"], **data))
        report["metrics"][key] = dict(
            overall=_summary(records),
            by_group={name: _summary([r for r in records if r["group"] == name]) for name in pools},
            queries=records,
        )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", type=Path, required=True)
    parser.add_argument("--judgments", type=Path, required=True)
    parser.add_argument(
        "--objects", type=Path, default=PROJECT_ROOT / "data/graphs/vbs-mvk1/visione/objects.zip"
    )
    parser.add_argument(
        "--images", type=Path, required=True, help="Local MVK1 information/selected_frames"
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = evaluate(args.panel, args.judgments, args.objects, args.images)
    with args.output.open("x", encoding="utf8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    print(json.dumps(report["metrics"]["primary"]["overall"]))


if __name__ == "__main__":
    main()
