"""Compare paired VBS KIS traces offline. No queries, vectors or services are needed."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean

Frame = tuple[str, str, int]


def _keys(rows: list) -> list[Frame]:
    frames = []
    for row in rows:
        if not isinstance(row, (list, tuple)) or len(row) != 3:
            raise ValueError("Expected a batch, video and source frame")
        batch, video, frame = row
        if not (
            isinstance(batch, str)
            and batch
            and isinstance(video, str)
            and video
            and type(frame) is int
            and frame >= 0
        ):
            raise ValueError("Invalid frame identity")
        frames.append((batch, video, frame))
    if not frames or len(set(frames)) != len(frames):
        raise ValueError("Empty or duplicate frame identities")
    return frames


def _index(rows: list[dict]) -> dict[str, dict]:
    result = {}
    for row in rows:
        qid = row["query_id"]
        if not qid or qid in result:
            raise ValueError("Missing or duplicate query ID")
        if not row["searches"] or not row["snapshot"] or not row["request_hash"]:
            raise ValueError(f"Missing visual calls or provenance for {qid}")
        targets = set(_keys(row["targets"]))
        hits = _keys(row["hits"])
        calls = []
        for call in row["searches"]:
            ids = set(_keys(call["frames"]))
            if type(call["limit"]) is not int or call["limit"] != len(ids):
                raise ValueError(f"Incomplete top-k for {qid}")
            if not call["vector_hash"] or not call["filter_hash"]:
                raise ValueError(f"Missing vector or filter hash for {qid}")
            calls.append((call["vector_hash"], call["filter_hash"], call["limit"], ids))
        result[qid] = {
            "signature": (
                row["snapshot"],
                row["request_hash"],
                row.get("lexical_digest"),
                targets,
                len(hits),
                [c[:3] for c in calls],
            ),
            "calls": [c[3] for c in calls],
            "hits": set(hits),
            "rank": next((i for i, key in enumerate(hits, 1) if key in targets), None),
            "video": bool({k[:2] for k in hits} & {k[:2] for k in targets}),
        }
    if not result or len({r["snapshot"] for r in rows}) != 1:
        raise ValueError("Expected one non-empty snapshot")
    return result


def compare(exact: list[dict], baseline: list[dict], candidate: list[dict]) -> dict:
    """Macro-average over queries, averaging multiple visual calls within each query."""
    reference, control, trial = map(_index, (exact, baseline, candidate))
    if reference.keys() != control.keys() or control.keys() != trial.keys():
        raise ValueError("Unpaired queries")
    for qid, row in reference.items():
        if not row["signature"] == control[qid]["signature"] == trial[qid]["signature"]:
            raise ValueError(f"Unpaired input for {qid}")

    def metrics(data: dict) -> dict:
        recall = {}
        for qid, row in data.items():
            recall[qid] = mean(
                len(a & b) / len(a)
                for a, b in zip(reference[qid]["calls"], row["calls"], strict=True)
            )
        return {
            "recall": mean(recall.values()),
            "video_hits": sum(row["video"] for row in data.values()),
            "target_hits": sum(row["rank"] is not None for row in data.values()),
            "mrr": mean(1 / r["rank"] if r["rank"] else 0.0 for r in data.values()),
            "per_query": {k: {"recall": recall[k], "rank": r["rank"]} for k, r in data.items()},
        }

    a = {k for k, v in control.items() if v["rank"]}
    b = {k for k, v in trial.items() if v["rank"]}
    return {
        "queries": len(reference),
        "exact": metrics(reference),
        "baseline": metrics(control),
        "candidate": metrics(trial),
        "gained": sorted(b - a),
        "lost": sorted(a - b),
        "overlap": mean(
            len(v["hits"] & trial[k]["hits"]) / len(v["hits"]) for k, v in control.items()
        ),
    }


def main(argv: list[str] | None = None) -> int:
    """Read a JSONL file per search configuration, with one record per query."""
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("exact", "baseline", "candidate"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args(argv)

    def read(path: Path) -> list[dict]:
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]

    print(
        json.dumps(compare(read(args.exact), read(args.baseline), read(args.candidate)), indent=2)
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
