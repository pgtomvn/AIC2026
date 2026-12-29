"""Paired reranking of an offline SigLIP2 score matrix. Read only frozen local inputs.

Prepare blind cards before collecting judgments. All membership comes from
cosine ranks. The object matcher cannot add a new candidate to either arm.

The local directory holds frames.json (ordered MVK1 identities), matrices.json
(image matrix digests), slice.json (per-video manifests), boxes.json (detection
rows, video/ordinal/source/class/confidence/ymin/xmin/ymax/xmax), queries.json
(text + SHA-256 of queries.npy), queries.npy, scores.npy (frame × text cosine)
and lock.json (SHA-256 of each input). Write a card file first, then pass a
judgment file containing its cards_sha256 and the T-33 labels array.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import yaml

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.evaluate_object_relations import _BATCH, _CLASSES, _FLIP, _WORDS, _labels, _sha
from src import PROJECT_ROOT
from src.graph.fusion import FusionWeights, fuse
from src.graph.object_graph import FrameRef, ObjectGraphIndex

QUERIES = {f"fish {word} {obj.lower()}": (obj, d) for obj in _CLASSES for d, word in _WORDS.items()}


def _index(rows: list[dict], boxes: list[list]) -> ObjectGraphIndex:
    refs = [
        FrameRef(row["video_id"], row["keyframe_ordinal"], row["source_frame_idx"]) for row in rows
    ]
    lookup = {f: i for i, f in enumerate(refs)}
    if any(
        len({(f.video_id, getattr(f, field)) for f in refs}) != len(refs)
        for field in ("source_frame_idx", "keyframe_ordinal")
    ):
        raise ValueError("Duplicate image identity")
    labels, values = {}, []
    for video, k, idx, label, score, y, x, b, r in boxes:
        f = FrameRef(video, k, idx)
        if f not in lookup:
            raise ValueError("Unknown detection frame")
        values.append((lookup[f], labels.setdefault(label, len(labels)), score, y, x, b, r))
    m = np.array(values, dtype=float).reshape(-1, 7)
    return ObjectGraphIndex(_BATCH, list(labels), refs, m[:, 0], m[:, 1], m[:, 2], m[:, 3:])


def paired(
    rows: list[dict],
    boxes: list[list],
    scores: np.ndarray,
    texts: list[str],
    weights: FusionWeights,
    *,
    limit: int = 50,
) -> list[dict]:
    """Run the object scorer with precisely the same prior as the cosine baseline."""
    if not 5 <= limit <= min(100, len(rows)) or not texts or len(set(texts)) != len(texts):
        raise ValueError("Invalid candidate limit or queries")
    if (
        scores.shape != (len(rows), len(texts))
        or not np.isfinite(scores).all()
        or np.max(np.abs(scores)) > 1.00001
        or not set(texts) <= QUERIES.keys()
    ):
        raise ValueError("Invalid SigLIP2 matrix or queries")
    graph = _index(rows, boxes)
    results = []
    for j, text in enumerate(texts):
        obj, d = QUERIES[text]
        old = np.argsort(-scores[:, j], kind="stable")[:limit].tolist()
        refs = [graph.frames[i] for i in old]
        prior_rows = [
            dict(
                batch_id=_BATCH,
                video_id=f.video_id,
                keyframe_ordinal=f.keyframe_ordinal,
                source_frame_idx=f.source_frame_idx,
            )
            for f in refs
        ]
        order = {(f.video_id, f.source_frame_idx): k for k, f in enumerate(refs)}
        prior = {key: 1 - k / limit for key, k in order.items()}

        def full_matches(phrase: str) -> list[dict]:
            query = graph.parse(phrase)
            if len(query.nodes) != 2 or len(query.edges) != 1 or query.unverified:
                return []
            hits = graph.search(query, limit=limit, prior=prior, max_candidates=limit)
            return [dict(**h, batch_id=_BATCH, fraction=1.0) for h in hits if h["score"] == 1]

        def indices(items: list[dict]) -> list[int]:
            return [old[order[f["video_id"], f["source_frame_idx"]]] for f in items]

        matches = full_matches(text)
        votes = indices(matches)
        swapped = indices(full_matches(f"{obj.lower()} {_WORDS[_FLIP[d]]} fish"))
        if votes != swapped or full_matches(f"fish behind {obj.lower()}"):
            raise ValueError("Invalid inverse or depth evidence")
        opposite = indices(full_matches(f"fish {_WORDS[_FLIP[d]]} {obj.lower()}"))
        new = indices(fuse(prior_rows, [], matches, weights=weights, limit=limit))
        if sorted(old) != sorted(new) or (not votes and old != new):
            raise ValueError("Rank or membership drift")
        results.append(
            dict(
                query=text,
                group=obj,
                direction=d,
                baseline=old,
                graph=new,
                votes=votes,
                conflicting=sorted(set(votes) & set(opposite)),
            )
        )
    return results


def blind_cards(rows: list[dict], runs: list[dict]) -> list[dict]:
    """Shuffle the union of top-five results, hiding the source channel and rank."""
    union = {(r["group"], i) for r in runs for arm in ("baseline", "graph") for i in r[arm][:5]}

    def key(pair: tuple[str, int]) -> str:
        group, i = pair
        row = rows[i]
        identity = f"T34/{group}/{row['video_id']}/{row['keyframe_ordinal']}"
        return hashlib.sha256(identity.encode()).hexdigest()

    return [
        dict(id=f"C{j:03d}", object=g, frame=i, **rows[i])
        for j, (g, i) in enumerate(sorted(union, key=key), 1)
    ]


def grade(runs: list[dict], cards: list[dict], labels: list[dict]) -> dict:
    """Grade only judged slots. Never infer a label for an unseen result."""
    by_id = _labels(labels, {row["id"] for row in cards})
    if len(by_id) != len(cards):
        raise ValueError("Duplicate card")
    lookup = {(c["object"], c["frame"]): c for c in cards}
    if len(lookup) != len(cards):
        raise ValueError("Duplicate frame and object pair")
    results = []
    for r in runs:
        obj, d = r["group"], r["direction"]
        entry = dict(query=r["query"], votes=len(r["votes"]), conflicting=len(r["conflicting"]))
        for arm in ("baseline", "graph"):
            top = r[arm][:5]
            if len(set(top)) != 5 or any((obj, i) not in lookup for i in top):
                raise ValueError("Incomplete or duplicated top five")
            selected = [lookup[obj, i] for i in top]
            codes = [c["id"] for c in selected]
            axis = 0 if d in ("L", "R") else 1
            verdicts = [by_id[code][axis] for code in codes]
            entry[arm] = dict(
                ids=codes,
                hit1=int(verdicts[0] == d),
                correct5=verdicts.count(d),
                opposite5=verdicts.count(_FLIP[d]),
                uncertain5=verdicts.count("?"),
                videos5=len({c["video_id"] for c in selected}),
            )
        results.append(entry)
    totals = {}
    for arm in ("baseline", "graph"):
        totals[arm] = {
            key: sum(r[arm][key] for r in results)
            for key in ("hit1", "correct5", "opposite5", "uncertain5", "videos5")
        }
    changes = [r["graph"]["correct5"] - r["baseline"]["correct5"] for r in results]
    xs = [t[0] for t in by_id.values()]
    totals.update(
        queries=len(results),
        cards=len(cards),
        videos=len({c["video_id"] for c in cards}),
        frames=len({c["frame"] for c in cards}),
        missing=xs.count("X"),
        uncertain=xs.count("?"),
        improved=sum(n > 0 for n in changes),
        worse=sum(n < 0 for n in changes),
        same=changes.count(0),
        queries_with_votes=sum(r["votes"] > 0 for r in results),
        changed_top5=sum(r["baseline"]["ids"] != r["graph"]["ids"] for r in results),
    )
    return dict(totals=totals, queries=results)


def frozen(directory: Path) -> tuple[list[dict], list[dict]]:
    """Check the committed digests of all score inputs and rerun the offline ranking."""
    lock = json.loads((directory / "lock.json").read_bytes())
    for name in (
        "frames.json",
        "queries.json",
        "scores.npy",
        "boxes.json",
        "slice.json",
        "queries.npy",
        "matrices.json",
    ):
        if _sha(directory / name) != lock[name]:
            raise ValueError(f"Frozen input changed: {name}")
    q = json.loads((directory / "queries.json").read_bytes())
    if q["sha256"] != lock["queries.npy"] or set(q["text"]) != QUERIES.keys():
        raise ValueError("Mismatched text embeddings")
    embeddings = np.load(directory / "queries.npy", allow_pickle=False)
    if embeddings.shape != (len(q["text"]), 768) or not np.isfinite(embeddings).all():
        raise ValueError("Invalid SigLIP2 text vectors")
    rows = json.loads((directory / "frames.json").read_bytes())
    boxes = json.loads((directory / "boxes.json").read_bytes())
    scores = np.load(directory / "scores.npy", allow_pickle=False)
    cfg = yaml.safe_load((PROJECT_ROOT / "config/settings.yaml").read_text(encoding="utf8"))
    runs = paired(
        rows, boxes, scores, q["text"], FusionWeights.from_mapping(cfg["graph"]["fusion"])
    )
    return runs, blind_cards(rows, runs)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--judgments", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    runs, cards = frozen(args.directory)
    serialized = json.dumps(cards, indent=2, sort_keys=True).encode()
    if args.judgments:
        labels = json.loads(args.judgments.read_bytes())
        if labels["cards_sha256"] != hashlib.sha256(serialized).hexdigest():
            raise ValueError("Judgments for another panel")
        result = grade(runs, cards, labels["labels"])
        result.update(
            runs=runs,
            judgments_sha256=_sha(args.judgments),
            lock_sha256=_sha(args.directory / "lock.json"),
            settings_sha256=_sha(PROJECT_ROOT / "config/settings.yaml"),
        )
        serialized = json.dumps(result, indent=2).encode()
        print(json.dumps(result["totals"]))
    else:
        print("Blind cards:", len(cards))
    with args.output.open("xb") as f:
        f.write(serialized)


if __name__ == "__main__":
    main()
