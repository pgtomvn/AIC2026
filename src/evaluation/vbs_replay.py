"""Replay visible VBS clues, with coverage and rank reported separately."""

from __future__ import annotations

import hashlib
from collections import Counter, defaultdict
from collections.abc import Iterator, Sequence
from itertools import groupby
from typing import Any

import numpy as np

from src.evaluation.vbs_archive import ReplayTask
from src.evaluation.vbs_search import Rankings
from src.retrieval.vbs_hints import HintPlan, VideoMatch, fuse_videos, plan_hints


def reveals(task: ReplayTask) -> Iterator[tuple[int, HintPlan]]:
    """Evaluate each release, sampling chat at its first message and last message per minute."""
    visible = []
    previous = None
    pending = None
    for ms, entries in groupby(task.hints, key=lambda h: h[0]):
        visible.extend(text for _, text in entries)
        plan = plan_hints(visible)
        if plan == previous:
            continue
        if task.kind != "KISC" or previous is None:
            yield ms, plan
        else:
            if pending is not None and pending[0] // 60_000 != ms // 60_000:
                yield pending
            pending = (ms, plan)
        previous = plan
    if pending is not None:
        yield pending


def query_texts(tasks: Sequence[ReplayTask]) -> list[str]:
    """Isolate retrieval inputs from target IDs, ranges, submissions and future clues."""
    return list(
        dict.fromkeys(
            query
            for task in tasks
            for _, plan in reveals(task)
            for query in (plan.latest, *plan.queries)
        )
    )


def compare(plan: HintPlan, rankings: Rankings, limit: int) -> dict[str, list[VideoMatch]]:
    """Keep the latest clue and the cumulative-only baselines for attribution."""
    branches = [rankings.by_text[q] for q in plan.queries]
    ordered = rankings.ordered.get(plan.context)
    combined = fuse_videos(branches, limit)
    results = {
        "latest": rankings.by_text[plan.latest],
        "cumulative": branches[0],
        "clue_rrf": combined,
        "temporal_rrf": fuse_videos([*branches, ordered], limit) if ordered else combined,
    }
    decomposition = rankings.decompositions.get(plan.context)
    if decomposition is not None:
        parts = decomposition.parts if decomposition.mode != "single" else ()
        views = [rankings.by_text[q] for q in dict.fromkeys((plan.context, *parts))]
        results["llm_parts_rrf"] = fuse_videos(views, limit)
        results["llm_temporal_rrf"] = results["llm_parts_rrf"]
        if decomposition.mode == "ordered":
            forward = rankings.pair_rankings[parts]
            reverse = rankings.pair_rankings[parts[::-1]]
            results["ordered_only"] = forward
            results["reversed_only"] = reverse
            results["llm_temporal_rrf"] = fuse_videos([*views, forward], limit)
    return results


def _nearby(
    timeline: np.ndarray | None, match: VideoMatch, start: int, end: int
) -> dict[str, int] | None:
    """Inspect the same four neighbors on each side as the browser, after ranking."""
    if timeline is None:
        return None
    for position, anchor in enumerate((*match.times_ms, *match.alternatives_ms), 1):
        index = int(timeline.searchsorted(anchor))
        for offset in (-1, 1, -2, 2, -3, 3, -4, 4):
            if 0 <= index + offset < len(timeline):
                timestamp = int(timeline[index + offset])
                if start <= timestamp <= end:
                    return {"match": position, "offset": offset, "timestamp_ms": timestamp}
    return None


def _rank(task: ReplayTask, matches: list[VideoMatch], rankings: Rankings) -> dict[str, Any]:
    for rank, match in enumerate(matches, start=1):
        if match.video_id in task.targets:
            within = None
            both = None
            alternative = None
            nearby = None
            if task.interval_ms and match.times_ms:
                start, end = task.interval_ms
                within = any(start <= time <= end for time in match.times_ms)
                if len(match.times_ms) == 2:
                    both = all(start <= time <= end for time in match.times_ms)
                if not within:
                    alternative = next(
                        (
                            pos
                            for pos, time in enumerate(match.alternatives_ms, 2)
                            if start <= time <= end
                        ),
                        None,
                    )
                    if alternative is None:
                        nearby = _nearby(rankings.timelines.get(match.video_id), match, start, end)
            return {
                "rank": rank,
                "video": match.video_id,
                "times_ms": match.times_ms,
                "anchor_in_interval": within,
                "both_anchors_in_interval": both,
                "alternatives_ms": match.alternatives_ms,
                "first_alternative_in_interval": alternative,
                "neighbor_in_interval": nearby,
            }
    return {"rank": None}


def _summary(rows: list[dict], limit: int) -> dict:
    final = [r["stages"][-1]["results"] for r in rows if r["status"] == "scored"]
    metrics = {}
    for method in dict.fromkeys(key for result in final for key in result):
        ranks = [result[method]["rank"] for result in final if method in result]
        metrics[method] = {
            "top1": ranks.count(1),
            "top10": sum(rank is not None and rank <= 10 for rank in ranks),
            f"mrr@{limit}": round(sum(1 / rank for rank in ranks if rank) / len(ranks), 6),
        }
        if method in {"llm_parts_rrf", "llm_temporal_rrf", "ordered_only", "reversed_only"}:
            metrics[method]["eligible"] = len(ranks)
        if method in {"ordered_only", "reversed_only"}:
            timed = [
                row["stages"][-1]["results"][method]
                for row in rows
                if row["status"] == "scored"
                and row["target_interval_ms"] is not None
                and method in row["stages"][-1]["results"]
            ]
            metrics[method]["timed_eligible"] = len(timed)
            metrics[method]["both_anchors_in_interval"] = sum(
                hit.get("both_anchors_in_interval") is True for hit in timed
            )
    return {
        "tasks": len(rows),
        "status": dict(Counter(r["status"] for r in rows)),
        "final_reveal": metrics,
    }


def evaluate(tasks: Sequence[ReplayTask], rankings: Rankings, limit: int) -> dict[str, Any]:
    """Score once per template at the final reveal, preserving all earlier ranks."""
    groups: dict[str, list[dict]] = defaultdict(list)
    rows = []
    for task in tasks:
        covered = task.targets & rankings.available
        if not task.hints:
            status = "no_hints"
        elif not task.targets:
            status = "unjudged"
        elif not covered:
            status = "outside_index"
        else:
            status = "scored"
        stages = []
        for ms, plan in reveals(task):
            results = compare(plan, rankings, limit)
            decomposition = rankings.decompositions.get(plan.context)
            stages.append(
                {
                    "elapsed_ms": ms,
                    "distinct_clues": len(plan.clauses),
                    "ordered_evidence": bool(rankings.ordered.get(plan.context)),
                    "llm_mode": decomposition.mode if decomposition else None,
                    "results": {k: _rank(task, v, rankings) for k, v in results.items()}
                    if status == "scored"
                    else {},
                }
            )
        row = {
            "year": task.year,
            "name": task.name,
            "kind": task.kind,
            "played": task.played,
            "targets": sorted(task.targets),
            "target_interval_ms": task.interval_ms,
            "covered_targets": len(covered),
            "frames_in_interval": (
                sum(
                    int(
                        np.count_nonzero(
                            (timeline >= task.interval_ms[0]) & (timeline <= task.interval_ms[1])
                        )
                    )
                    for v in covered
                    if (timeline := rankings.timelines.get(v)) is not None
                )
                if task.interval_ms and covered and rankings.timelines
                else None
            ),
            "status": status,
            "stages": stages,
        }
        groups[f"{'played' if task.played else 'unused'}_{task.kind}"].append(row)
        rows.append(row)
    return {
        "limit": limit,
        "videos": len(rankings.available),
        "empty_documents": rankings.empty_documents,
        "video_ids_sha256": hashlib.sha256(
            "\n".join(sorted(rankings.available)).encode()
        ).hexdigest(),
        "summary": {k: _summary(v, limit) for k, v in sorted(groups.items())},
        "tasks": rows,
    }
