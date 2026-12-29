"""Score visible KIST actions against discrete, locally reviewed timestamps."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from statistics import mean, median
from typing import Any

from src.evaluation.vbs_archive import ReplayTask
from src.evaluation.vbs_replay import reveals
from src.evaluation.vbs_search import Rankings
from src.retrieval.vbs_hints import VideoMatch


@dataclass(frozen=True)
class ActionCase:
    name: str
    video: str
    context: str
    phrases: tuple[str, ...]
    times: tuple[tuple[int, ...], ...]


def read_actions(raw: dict, tasks: Sequence[ReplayTask]) -> list[ActionCase]:
    """Validate labels against the final reveal and the official KIST interval."""
    eligible = {t.name: t for t in tasks if t.kind == "KIST" and t.hints and t.interval_ms}
    cases = []
    seen = set()
    if not isinstance(raw, dict) or not isinstance(raw.get("cases"), list) or not raw["cases"]:
        raise ValueError("expected a nonempty list of KIST cases")
    for item in raw["cases"]:
        if not isinstance(item, dict) or not isinstance(item.get("task"), str):
            raise ValueError("missing task name")
        task = eligible.get(item["task"])
        video = item.get("video_id")
        if (
            task is None
            or task.name in seen
            or not isinstance(video, str)
            or task.targets != {video}
        ):
            raise ValueError("duplicate or mismatched KIST task")
        seen.add(task.name)
        context = list(reveals(task))[-1][1].context
        start, end = task.interval_ms
        actions = item.get("actions")
        if not isinstance(actions, list) or not 2 <= len(actions) <= 20:
            raise ValueError("expected 2 to 20 action descriptions")
        phrases = []
        times = []
        previous = -1
        for action in actions:
            if not isinstance(action, dict):
                raise ValueError("expected an action record")
            text = action.get("phrase")
            labels = action.get("times_ms")
            if (
                not isinstance(text, str)
                or not text.strip()
                or text not in context
                or text in phrases
            ):
                raise ValueError("expected distinct phrases from the final reveal")
            if (
                not isinstance(labels, list)
                or any(type(n) is not int or not start <= n <= end for n in labels)
                or sorted(set(labels)) != labels
            ):
                raise ValueError("invalid action timestamps")
            if labels:
                # Overlap is fine if at least one strictly ordered path is possible.
                next_time = next((t for t in labels if t > previous), None)
                if next_time is None:
                    raise ValueError("no chronological path through the visible actions")
                previous = next_time
            phrases.append(text)
            times.append(tuple(labels))
        if not any(times):
            raise ValueError("no visible actions to score")
        cases.append(ActionCase(task.name, video, context, tuple(phrases), tuple(times)))
    return cases


def _find(video: str, matches: Sequence[VideoMatch]) -> tuple[int | None, tuple[int, ...]]:
    for rank, match in enumerate(matches, 1):
        if match.video_id == video:
            return rank, match.times_ms
    return None, ()


def _metrics(rows: list[dict]) -> dict:
    errors = [r["error_ms"] for r in rows if r["error_ms"] is not None]
    return {
        "scorable": len(rows),
        "returned": len(errors),
        "exact": errors.count(0),
        "within_1000ms": sum(e <= 1000 for e in errors),
        "top1_within_1000ms": sum(r["rank"] == 1 and r["error_ms"] <= 1000 for r in rows),
        "mean_error_ms_on_returned": round(mean(errors), 2) if errors else None,
        "median_error_ms_on_returned": median(errors) if errors else None,
    }


def _sequence_metrics(groups: list[list[dict]]) -> dict[str, int]:
    """Require all visible steps, including misses, and track fully labelled sequences."""
    visible_hits = complete = complete_hits = 0
    for group in groups:
        visible = [r for r in group if r["labelled"]]
        success = all(r["error_ms"] is not None and r["error_ms"] <= 1000 for r in visible)
        visible_hits += int(success)
        if len(visible) == len(group):
            complete += 1
            complete_hits += int(success)
    return {
        "with_visible_steps": len(groups),
        "all_visible_within_1000ms": visible_hits,
        "fully_labelled": complete,
        "all_steps_within_1000ms": complete_hits,
    }


def score_actions(cases: Sequence[ActionCase], rankings: Rankings) -> dict[str, Any]:
    """Join predictions to labels after retrieval. Reverse controls retain action identity."""
    rows = []
    methods = defaultdict(list)
    sequences_by_method = defaultdict(list)
    for case in cases:
        if case.video not in rankings.timelines:
            raise ValueError(f"missing labelled video: {case.video}")
        timeline = set(rankings.timelines[case.video])
        if any(t not in timeline for times in case.times for t in times):
            raise ValueError(f"labels do not match the index timeline: {case.name}")
        predictions = defaultdict(dict)
        for text in case.phrases:
            rank, times = _find(case.video, rankings.by_text[text])
            predictions["independent"][text] = (rank, times[0] if times else None)
        sequences = {"full": case.phrases}
        decision = rankings.decompositions.get(case.context)
        if (
            decision is not None
            and decision.mode == "ordered"
            and set(decision.parts) <= set(case.phrases)
        ):
            sequences["llm_pair"] = decision.parts
        for name, steps in sequences.items():
            for method, order in ((name, steps), (name + "_reversed", steps[::-1])):
                rank, times = _find(case.video, rankings.pair_rankings[order])
                if rank is not None and len(times) != len(order):
                    raise ValueError("incomplete alignment")
                for i, text in enumerate(order):
                    predictions[method][text] = (rank, times[i] if times else None)
        case_results = defaultdict(list)
        for i, (text, labels) in enumerate(zip(case.phrases, case.times, strict=True), 1):
            results = {}
            for method, estimates in predictions.items():
                if text not in estimates:
                    continue
                rank, point = estimates[text]
                error = (
                    min(abs(point - t) for t in labels) if labels and point is not None else None
                )
                hit = {"rank": rank, "time_ms": point, "error_ms": error}
                results[method] = hit
                case_results[method].append({**hit, "labelled": bool(labels)})
                if labels:
                    methods[method].append(hit)
            rows.append(
                {
                    "task": case.name,
                    "video": case.video,
                    "step": i,
                    "reference_ms": labels,
                    "results": results,
                }
            )
        for method, group in case_results.items():
            if any(r["labelled"] for r in group):
                sequences_by_method[method].append(group)
    return {
        "steps": len(rows),
        "unobservable": sum(not r["reference_ms"] for r in rows),
        "metrics": {k: _metrics(v) for k, v in methods.items()},
        "sequences": {k: _sequence_metrics(v) for k, v in sequences_by_method.items()},
        "rows": rows,
    }
