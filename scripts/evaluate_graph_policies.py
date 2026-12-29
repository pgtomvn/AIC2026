"""Evaluate two object-vote filters on the frozen evaluate_siglip_relations inputs.

Optionally include the actual SigLIP2 prompts as queries.json's "phrases", aligned
with "text" (canonical relation names). First write the blind union of four top
fives. Grade it in a second invocation with --judgments, using the T-34 schema.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import yaml

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.evaluate_object_relations import _BATCH, _FLIP, _labels, _sha
from scripts.evaluate_siglip_relations import _index, blind_cards, frozen, grade
from src import PROJECT_ROOT
from src.graph.fusion import FusionWeights, fuse
from src.graph.object_graph import ObjectGraphIndex, predicate_holds

FILTERS = ("suppress", "prominent")
ARMS = ("baseline", "graph", *FILTERS)
PRED = {"L": "left_of", "R": "right_of", "A": "above", "B": "below"}


def prominent_vote(graph: ObjectGraphIndex, i: int, group: str, direction: str) -> bool:
    """Fix the instance pair before considering the requested direction."""
    classes, scores, boxes = graph._frame_detections(i)

    def pick(label: str) -> int | None:
        indices = graph.vocabulary.lookup(label)
        valid = [
            k for k, c in enumerate(classes) if c in indices and scores[k] >= graph.match_confidence
        ]

        def key(k: int) -> tuple[float, float]:
            y, x, b, r = boxes[k]
            return float((b - y) * (r - x)), float(scores[k])

        return max(valid, key=key, default=None)

    s, o = pick("Fish"), pick(group)
    return (
        s is not None
        and o is not None
        and s != o
        and predicate_holds(PRED[direction], boxes[s], boxes[o], margin=0.05)
    )


def rerank(
    graph: ObjectGraphIndex, prior: list[int], votes: list[int], weights: FusionWeights
) -> list[int]:
    """Fuse an ordered subset of the current Graph votes, never retrieving additional frames."""
    allowed = set(votes)
    if len(allowed) != len(votes) or not allowed.issubset(prior):
        raise ValueError("Invalid vote membership")
    if not votes:
        return prior.copy()
    rows = []
    for i in prior:
        ref = graph.frames[i]
        rows.append(
            dict(
                batch_id=_BATCH,
                video_id=ref.video_id,
                keyframe_ordinal=ref.keyframe_ordinal,
                source_frame_idx=ref.source_frame_idx,
            )
        )
    hits = [dict(**row, fraction=1.0) for row, i in zip(rows, prior, strict=True) if i in allowed]
    lookup = {
        (ref["video_id"], ref["source_frame_idx"]): i for ref, i in zip(rows, prior, strict=True)
    }
    ranked = fuse(rows, [], hits, weights=weights, limit=len(prior))
    result = [lookup[r["video_id"], r["source_frame_idx"]] for r in ranked]
    if sorted(result) != sorted(prior):
        raise ValueError("Changed candidate set")
    return result


def experiment(
    graph: ObjectGraphIndex, runs: list[dict], phrases: list[str], weights: FusionWeights
) -> list[dict]:
    """Check prompt equivalence and reproduce the current Graph order before filtering."""
    result = []
    for run, phrase in zip(runs, phrases, strict=True):
        if graph.parse(run["query"]) != graph.parse(phrase):
            raise ValueError("Prompt relation mismatch")
        votes = run["votes"]
        prior = run["baseline"]
        if rerank(graph, prior, votes, weights) != run["graph"]:
            raise ValueError("Graph reference rank mismatch")
        conflicts = set(run["conflicting"])
        selections = {
            "suppress": [i for i in votes if i not in conflicts],
            "prominent": [
                i for i in votes if prominent_vote(graph, i, run["group"], run["direction"])
            ],
        }
        row = dict(run, prompt=phrase)
        for policy, subset in selections.items():
            row[policy + "_votes"] = subset
            row[policy] = rerank(graph, prior, subset, weights)
        result.append(row)
    return result


def union(rows: list[dict], runs: list[dict]) -> list[dict]:
    """Hide order, branch, scores, directions and bounding boxes on the inspection sheets."""
    replicas = [dict(r, graph=r[arm]) for r in runs for arm in ARMS[1:]]
    return blind_cards(rows, replicas)


def sensitivity(
    runs: list[dict], cards: list[dict], labels: list[dict], arm: str, reference: str
) -> dict:
    """Bound paired changes, using one possible answer per unknown card across all queries."""
    lookup = {(c["object"], c["frame"]): c["id"] for c in cards}
    truth = _labels(labels, {c["id"] for c in cards})
    observed = 0
    unknown = defaultdict(Counter)
    for run in runs:
        d = run["direction"]
        for branch, sign in ((arm, 1), (reference, -1)):
            for i in run[branch][:5]:
                code = lookup[run["group"], i]
                x, y = truth[code]
                if x == "?":
                    unknown[code][d] += sign
                elif d in (x, y):
                    observed += sign
    # A neutral or absent pair contributes zero on each axis.
    terms = [[0, c[d], c[_FLIP[d]]] for c in unknown.values() for d in ("L", "A")]
    return dict(
        delta=observed, lower=observed + sum(map(min, terms)), upper=observed + sum(map(max, terms))
    )


def evaluate(runs: list[dict], cards: list[dict], labels: list[dict]) -> dict:
    """Summarize all methods with the same frozen labels and denominators."""
    result = {}
    video = {(c["object"], c["frame"]): c["video_id"] for c in cards}
    for arm in ARMS:
        paired = []
        for r in runs:
            votes = r["votes"] if arm == "graph" else r.get(arm + "_votes", [])
            conflicts = sorted(set(r["conflicting"]) & set(votes))
            paired.append(dict(r, graph=r[arm], votes=votes, conflicting=conflicts))
        score = grade(paired, cards, labels)
        totals = score["totals"]
        result[arm] = dict(
            **totals["graph"],
            videos=len({video[r["group"], i] for r in runs for i in r[arm][:5]}),
            improved=totals["improved"],
            worse=totals["worse"],
            same=totals["same"],
            votes=sum(len(r["votes"]) for r in paired),
            bidirectional=sum(len(r["conflicting"]) for r in paired),
            queries_with_votes=totals["queries_with_votes"],
            changed_top5=totals["changed_top5"],
            versus={
                ref: sensitivity(runs, cards, labels, arm, ref) for ref in ("baseline", "graph")
            },
            queries=[
                dict(prompt=r["prompt"], **entry["graph"])
                for r, entry in zip(runs, score["queries"], strict=True)
            ],
        )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--judgments", type=Path)
    args = parser.parse_args()
    data = args.directory
    lock = json.loads((data / "lock.json").read_bytes())
    for name in ("plan.md", "excluded.json"):
        if name in lock and _sha(data / name) != lock[name]:
            raise ValueError("Changed evaluation split or plan")
    runs, _ = frozen(data)
    rows = json.loads((data / "frames.json").read_bytes())
    if "excluded.json" in lock:
        excluded = set(json.loads((data / "excluded.json").read_bytes()))
        if excluded.intersection(r["video_id"] for r in rows):
            raise ValueError("Excluded video in holdout")
    graph = _index(rows, json.loads((data / "boxes.json").read_bytes()))
    q = json.loads((data / "queries.json").read_bytes())
    cfg = yaml.safe_load((PROJECT_ROOT / "config/settings.yaml").read_text(encoding="utf8"))
    weights = FusionWeights.from_mapping(cfg["graph"]["fusion"])
    runs = experiment(graph, runs, q.get("phrases", q["text"]), weights)
    cards = union(rows, runs)
    blob = json.dumps(cards, sort_keys=True, indent=2).encode()
    if args.judgments:
        judgments = json.loads(args.judgments.read_bytes())
        if hashlib.sha256(blob).hexdigest() != judgments["cards_sha256"]:
            raise ValueError("Judgments for another panel")
        metrics = evaluate(runs, cards, judgments["labels"])
        report = dict(
            metrics=metrics,
            runs=runs,
            lock_sha256=_sha(data / "lock.json"),
            judgments_sha256=_sha(args.judgments),
        )
        blob = json.dumps(report, indent=2).encode()
        for name, row in metrics.items():
            print(name, {k: v for k, v in row.items() if k != "queries"})
    else:
        print("Blind cards", len(cards))
    with args.output.open("xb") as f:
        f.write(blob)


if __name__ == "__main__":
    main()
