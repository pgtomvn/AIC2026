"""Measure a ranked list of short action sequences against complete occurrences."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from numbers import Integral


@dataclass(frozen=True)
class OccurrenceReport:
    """Counts at a fixed tolerance. Duplicate hits cannot increase recall."""

    total: int
    matched: int
    first_correct_rank: int | None
    duplicates: int
    mixed: int
    outside: int
    boundary_misses: int


def evaluate_occurrences(
    paths: Sequence[Sequence[int]],
    occurrences: Sequence[Sequence[tuple[int, int]]],
    *,
    tolerance_ms: int = 1000,
) -> OccurrenceReport:
    """Match whole ordered paths to distinct annotations, never mixing repeated steps.

    A mixed path hits every step at the requested tolerance, but in different
    occurrences. Boundary misses are otherwise valid paths that need tolerance.
    Caller supplies exhaustive labels for the evaluated time window.
    """
    if type(tolerance_ms) is not int or tolerance_ms < 0 or not occurrences:
        raise ValueError("Expected labeled occurrences and a nonnegative tolerance")
    steps = len(occurrences[0])
    if steps < 2:
        raise ValueError("Expected two or more steps")

    def valid(t: int) -> bool:
        return isinstance(t, Integral) and not isinstance(t, bool) and t >= 0

    for event in occurrences:
        if len(event) != steps or any(not valid(a) or not valid(b) or a > b for a, b in event):
            raise ValueError("Invalid labeled steps")
    matches: dict[int, int] = {}
    edges: list[list[int]] = []

    def assign(i: int, seen: set[int]) -> bool:
        for j in edges[i]:
            if j in seen:
                continue
            seen.add(j)
            if j not in matches or assign(matches[j], seen):
                matches[j] = i
                return True
        return False

    first = None
    mixed = outside = boundary = duplicates = 0
    for i, path in enumerate(paths):
        if (
            len(path) != steps
            or not all(map(valid, path))
            or any(x >= y for x, y in zip(path, path[1:]))
        ):
            raise ValueError("Expected a complete strictly increasing path")
        errors = [
            [
                max(int(a) - int(t), int(t) - int(b), 0)
                for t, (a, b) in zip(path, event, strict=True)
            ]
            for event in occurrences
        ]
        edges.append([j for j, row in enumerate(errors) if max(row) <= tolerance_ms])
        if edges[i]:
            if first is None:
                first = i + 1
            if not any(max(row) == 0 for row in errors):
                boundary += 1
            if not assign(i, set()):
                duplicates += 1
        elif all(min(column) <= tolerance_ms for column in zip(*errors, strict=True)):
            mixed += 1
        else:
            outside += 1
    return OccurrenceReport(
        len(occurrences), len(matches), first, duplicates, mixed, outside, boundary
    )
