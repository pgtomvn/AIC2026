"""Incremental text clues and video-level fusion for local V3C search."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class VideoMatch:
    video_id: str
    # Empty for whole-video text search. Ordered searches return both anchors.
    times_ms: tuple[int, ...] = ()
    alternatives_ms: tuple[int, ...] = ()


@dataclass(frozen=True)
class HintPlan:
    latest: str
    context: str
    clauses: tuple[str, ...]

    @property
    def queries(self) -> tuple[str, ...]:
        """Search each distinct view once, with the combined description first."""
        return tuple(dict.fromkeys((self.context, *self.clauses)))


def plan_hints(hints: Sequence[str]) -> HintPlan:
    """Accept expanding descriptions (KIST) and independent additions (KISC).

    Consume only text already revealed. A new hint can repeat the entire prefix,
    e.g. when the operator pastes a longer description at the next reveal.
    """
    clauses: list[str] = []
    seen: set[str] = set()
    context = latest = ""
    for raw in hints:
        text = " ".join(raw.split())
        if not text or text.casefold() in seen or text.casefold() == context.casefold():
            continue
        expanded = bool(context) and text[: len(context) + 1].casefold() == context.casefold() + " "
        delta = text[len(context) :].strip() if expanded else text
        if delta.casefold() in seen:
            continue
        latest = text
        context = text if expanded else f"{context} {text}".strip()
        clauses.append(delta)
        seen.add(text.casefold())
        seen.add(delta.casefold())
    if not clauses:
        raise ValueError("at least one non-empty hint is required")
    return HintPlan(latest, context, tuple(clauses))


def fuse_videos(rankings: Iterable[Sequence[VideoMatch]], limit: int) -> list[VideoMatch]:
    """RRF across clues, counting a video only once per ranking.

    Prefer an ordered pair as evidence when available, otherwise the combined
    description's best frame. All rankings must refer to the same V3C corpus.
    """
    scores: dict[str, float] = defaultdict(float)
    matches: dict[str, VideoMatch] = {}
    for ranking in rankings:
        seen: set[str] = set()
        for match in ranking:
            video = match.video_id
            if video in seen:
                continue
            seen.add(video)
            scores[video] += 1.0 / (60 + len(seen))
            if video not in matches or len(match.times_ms) > len(matches[video].times_ms):
                matches[video] = match
            if len(seen) >= limit:
                break
    # Stable ties follow the first available ranking.
    return [matches[v] for v in sorted(scores, key=scores.get, reverse=True)[:limit]]
