"""Optional evidence and separated candidate sequences for reviewing a single V3C video."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections.abc import Sequence
from numbers import Integral
from typing import Literal

import numpy as np

from src.retrieval.trake_alignment import distinct_sequences

__all__ = [
    "distinct_sequences",
    "gap_fill_samples",
    "local_windows",
    "local_motion_scores",
    "review_options",
    "repeat_sequences",
    "residual_motion",
    "spaced_sequence",
    "state_scores",
    "transition_scores",
    "temporal_scores",
]


def review_options(
    indexed: Sequence[tuple[int, ...]],
    filled: Sequence[tuple[int, ...]],
    *,
    limit: int,
    source_name: Literal["gap-fill", "local"] = "gap-fill",
    spaced: tuple[int, ...] | None = None,
    compact: tuple[int, ...] | None = None,
) -> list[tuple[str, tuple[int, ...]]]:
    """Alternate whole paths on a shared clock. Two timings may cover the same event."""
    if type(limit) is not int or not 1 <= limit <= 3:
        raise ValueError("limit must be an integer from 1 to 3")
    seen: set[tuple[int, ...]] = set()
    result = []
    sources = [("indexed", indexed), (source_name, filled)]
    if compact:
        sources.append(("local-compact", [compact]))
    if spaced:
        sources.append(("local-spaced", [spaced]))
    for rank in range(max(len(paths) for _, paths in sources)):
        for source, paths in sources:
            if rank < len(paths) and paths[rank] not in seen:
                seen.add(paths[rank])
                result.append((source, paths[rank]))
                if len(result) == limit:
                    return result
    return result


def gap_fill_samples(indexed_ms: Sequence[int], samples_ms: Sequence[int]) -> list[int]:
    """Return only extra PTS to encode, preserving all indexed frames.

    Anchor the edges if uncovered by more than one second. Bisect gaps over
    two seconds at the nearest available sample, preferring earlier ties.
    """

    def clock(values: Sequence[int]) -> list[int]:
        if not len(values) or any(
            not isinstance(t, Integral) or isinstance(t, (bool, np.bool_)) or t < 0 for t in values
        ):
            raise ValueError("Expected a nonempty timeline of nonnegative integer milliseconds")
        ticks = list(map(int, values))
        if any(a >= b for a, b in zip(ticks, ticks[1:])):
            raise ValueError("Timestamps must increase strictly")
        return ticks

    indexed = clock(indexed_ms)
    samples = clock(samples_ms)
    extra: list[int] = []
    if indexed[0] - samples[0] > 1000:
        extra.append(samples[0])
    if samples[-1] - indexed[-1] > 1000:
        extra.append(samples[-1])
    anchors = sorted(indexed + extra)
    pending = list(zip(anchors, anchors[1:]))
    while pending:
        a, b = pending.pop()
        if b - a <= 2000:
            continue
        lo, hi = bisect_right(samples, a), bisect_left(samples, b)
        if lo >= hi:
            continue
        center = bisect_left(samples, (a + b + 1) // 2, lo, hi)
        nearby = samples[max(lo, center - 1) : min(hi, center + 1)]
        t = min(nearby, key=lambda x: (abs(2 * x - a - b), x))
        extra.append(t)
        pending.extend(((a, t), (t, b)))
    return sorted(extra)


def local_windows(
    visual: np.ndarray, indexed_ms: Sequence[int], *, max_span_ms: int
) -> list[tuple[int, int]]:
    """Pick up to three non-overlapping neighborhoods with support across all stages.

    Use the weakest stage at each indexed frame to avoid centering every
    window on a single easy noun. The solver still sees all indexed frames.
    """
    scores = np.asarray(visual)
    if (
        type(max_span_ms) is not int
        or max_span_ms <= 0
        or scores.ndim != 2
        or scores.shape[0] < 2
        or scores.shape[1] != len(indexed_ms)
        or not len(indexed_ms)
        or not np.isfinite(scores).all()
        or any(
            not isinstance(t, Integral) or isinstance(t, (bool, np.bool_)) or t < 0
            for t in indexed_ms
        )
        or any(a >= b for a, b in zip(indexed_ms, indexed_ms[1:]))
    ):
        raise ValueError("Invalid indexed timeline, scores or span")
    radius = min(max_span_ms, 12_000)
    windows = []
    for i in np.argsort(-scores.astype(np.float64).min(axis=0), kind="stable"):
        t = int(indexed_ms[i])
        start, end = max(0, t - radius), t + radius
        if all(end < lo or start > hi for lo, hi in windows):
            windows.append((start, end))
            if len(windows) == 3:
                break
    return sorted(windows)


def local_motion_scores(
    visual: np.ndarray,
    timestamps_ms: Sequence[int],
    samples_ms: Sequence[int],
    motion: Sequence[float],
) -> np.ndarray:
    """Apply a bounded motion cue only to observed samples. Never bridge gaps."""
    scores = np.asarray(visual, dtype=np.float64)
    times = np.asarray(timestamps_ms)
    samples = np.asarray(samples_ms)
    values = np.asarray(motion, dtype=np.float64)
    if (
        scores.ndim != 2
        or scores.shape[0] < 2
        or times.shape != (scores.shape[1],)
        or not len(times)
        or times.dtype.kind not in "iu"
        or (times < 0).any()
        or (times[1:] <= times[:-1]).any()
        or samples.ndim != 1
        or values.shape != samples.shape
        or not np.isfinite(scores).all()
        or not np.isfinite(values).all()
        or (values < 0).any()
        or (values > 1).any()
    ):
        raise ValueError("Invalid timeline, motion or stage scores")
    result = scores.copy()
    if not len(samples):
        return result
    idx = np.searchsorted(times, samples)
    if (
        samples.dtype.kind not in "iu"
        or (samples[1:] <= samples[:-1]).any()
        or (idx >= len(times)).any()
        or not np.array_equal(times[idx], samples)
    ):
        raise ValueError("Motion samples must be a sorted subset of timestamps")
    result[:, idx] += 0.15 * scores.std(axis=1, keepdims=True) * values
    return result


def spaced_sequence(
    visual: np.ndarray, timestamps_ms: Sequence[int], *, max_span_ms: int
) -> tuple[int, ...] | None:
    """Find a review alternative with adjacent steps at least span/stage_count apart.

    Fix the first frame, bound the window, then find the best predecessor for
    each later step with prefix maxima. Keep only one window in memory. This
    is intentionally optional: brief actions need not fill the available time.
    """
    scores = np.asarray(visual, dtype=np.float64)
    times = tuple(timestamps_ms)
    if (
        type(max_span_ms) is not int
        or max_span_ms <= 0
        or scores.ndim != 2
        or scores.shape[0] < 2
        or scores.shape[1] != len(times)
        or not np.isfinite(scores).all()
        or any(
            not isinstance(t, Integral) or isinstance(t, (bool, np.bool_)) or t < 0 for t in times
        )
        or any(a >= b for a, b in zip(times, times[1:]))
    ):
        raise ValueError("Invalid timeline, scores or span")
    times = tuple(map(int, times))
    count = len(scores)
    gap = (max_span_ms + count - 1) // count
    if len(times) < count or gap * (count - 1) > max_span_ms:
        return None
    previous = np.array([bisect_right(times, t - gap) - 1 for t in times])
    best = None
    for start in range(len(times) - count + 1):
        stop = bisect_right(times, times[start] + max_span_ms)
        if stop - start < count or times[stop - 1] - times[start] < gap * (count - 1):
            continue
        width = stop - start
        values = np.full(width, -np.inf)
        values[0] = scores[0, start]
        bounds = previous[start:stop] - start
        parents = []
        for stage in scores[1:]:
            # Prefix argmax, preferring the earliest equal score.
            prefix = np.maximum.accumulate(values)
            improvements = np.flatnonzero(values[1:] > prefix[:-1]) + 1
            winners = np.zeros(width, dtype=np.intp)
            winners[improvements] = improvements
            parent = np.maximum.accumulate(winners)[np.maximum(bounds, 0)]
            parents.append(parent)
            values = np.where(bounds >= 0, values[parent] + stage[start:stop], -np.inf)
        pos = int(values.argmax())
        if not np.isfinite(values[pos]):
            continue
        key = (-float(values[pos]), times[start + pos] - times[start], start)
        if best is None or key < best[0]:
            path = [start + pos]
            for parent in reversed(parents):
                pos = int(parent[pos])
                path.append(start + pos)
            best = (key, tuple(reversed(path)))
    return best[1] if best else None


def transition_scores(visual: np.ndarray, ticks: Sequence[int]) -> np.ndarray:
    """Reward a local shift from the preceding description to the following one.

    Use real elapsed time, ignoring near-duplicate frames and distant context.
    The cue is a change in relative text similarity, not object tracking.
    """
    scores = np.asarray(visual, dtype=np.float64)
    if (
        scores.ndim != 2
        or scores.shape[0] < 2
        or scores.shape[1] != len(ticks)
        or not len(ticks)
        or not np.isfinite(scores).all()
        or any(not isinstance(t, Integral) or isinstance(t, bool) or t < 0 for t in ticks)
        or any(x >= y for x, y in zip(ticks, ticks[1:]))
    ):
        raise ValueError("Expected finite stage scores on a strictly increasing timeline")
    result = scores.copy()
    change = scores[1:] - scores[:-1]
    for i, tick in enumerate(ticks):
        t = int(tick)
        left = change[:, bisect_left(ticks, t - 2000) : bisect_right(ticks, t - 200)]
        right = change[:, bisect_left(ticks, t + 200) : bisect_right(ticks, t + 2000)]
        if left.size:
            result[1:, i] += 0.25 * np.maximum(0, change[:, i] - left.min(axis=1))
        if right.size:
            result[:-1, i] += 0.25 * np.maximum(0, right.max(axis=1) - change[:, i])
    return result


def repeat_sequences(
    visual: np.ndarray, ticks: Sequence[int], *, max_span_ms: int
) -> list[tuple[tuple[int, ...], float]]:
    """Review up to three distinct cycles, including a short one when feasible."""
    scores = transition_scores(visual, ticks)
    paths = distinct_sequences(scores, ticks, max_span_ms=max_span_ms, limit=3)
    half = max_span_ms // 2
    if half < len(scores) - 1 or any(ticks[p[-1]] - ticks[p[0]] <= half for p, _ in paths):
        return paths
    short = distinct_sequences(scores, ticks, max_span_ms=half, limit=1)
    if not short:
        return paths
    best = short[0][0]
    # A long path may span multiple cycles. Preserve the same 1 s margin
    # used by distinct_sequences and never count both versions as hits.
    others = [
        (p, value)
        for p, value in paths
        if ticks[p[-1]] + 1000 <= ticks[best[0]] or ticks[best[-1]] + 1000 <= ticks[p[0]]
    ]
    return others[:2] + short


def state_scores(visual: np.ndarray) -> np.ndarray:
    """Reward A then B over B then A for each adjacent pair of chosen frames.

    For frames i < j the extra score is one quarter of
    (A[i] - B[i]) + (B[j] - A[j]). The separable form keeps the exact
    alignment solver and its ordering and duration constraints unchanged.
    """
    scores = np.asarray(visual, dtype=np.float64)
    if (
        scores.ndim != 2
        or scores.shape[0] < 2
        or not scores.shape[1]
        or not np.isfinite(scores).all()
    ):
        raise ValueError("Expected finite scores for at least two stages and one frame")
    delta = 0.25 * (scores[:-1] - scores[1:])
    result = scores.copy()
    result[:-1] += delta
    result[1:] -= delta
    return result


def residual_motion(previous: np.ndarray, current: np.ndarray) -> float:
    """Estimate local motion between 160x90 grayscale images after median translation.

    Reject unreliable tracks using the return trip. No reliable support gives
    zero bonus. This is a motion cue, not an action classifier.
    """
    import cv2

    if any(x.shape != (90, 160) or x.dtype != np.uint8 for x in (previous, current)):
        raise ValueError("motion expects 160x90 grayscale uint8 images")
    points = cv2.goodFeaturesToTrack(previous, maxCorners=96, qualityLevel=0.02, minDistance=5)
    if points is None or len(points) < 6:
        return 0.0
    moved, ok, err = cv2.calcOpticalFlowPyrLK(
        previous, current, points, None, winSize=(13, 13), maxLevel=2
    )
    back, returned, _ = cv2.calcOpticalFlowPyrLK(
        current, previous, moved, None, winSize=(13, 13), maxLevel=2
    )
    keep = (
        (ok & returned).ravel().astype(bool)
        & (err.ravel() < 18)
        & (np.linalg.norm((back - points)[:, 0], axis=1) <= 1)
        & ((moved[:, 0] >= 0) & (moved[:, 0] < (160, 90))).all(axis=1)
    )
    if keep.sum() < max(6, len(points) * 0.25):
        return 0.0
    shift = (moved - points)[keep, 0]
    residuals = np.linalg.norm(shift - np.median(shift, axis=0), axis=1)
    return min(1.0, float(np.percentile(residuals, 85)) / 6.0)


def temporal_scores(
    visual: np.ndarray,
    timestamps_ms: Sequence[int],
    samples_ms: Sequence[int],
    *,
    max_span_ms: int,
    motion: Sequence[float] | None = None,
) -> np.ndarray:
    """Add neighboring-step evidence at 1 Hz and optionally a bounded motion bonus.

    Uniform samples prevent shot density from changing the context weight.
    At an edge without observations use neutral evidence for that neighbor.
    Motion values refer to the interval ending at each sample.
    """
    times = np.asarray(timestamps_ms)
    samples = np.asarray(samples_ms)
    if (
        visual.ndim != 2
        or visual.shape[0] < 2
        or times.ndim != 1
        or not len(times)
        or len(times) != visual.shape[1]
        or samples.ndim != 1
        or not len(samples)
        or times.dtype.kind not in "iu"
        or samples.dtype.kind not in "iu"
        or np.any(times[1:] <= times[:-1])
        or np.any(samples[1:] <= samples[:-1])
    ):
        raise ValueError("incompatible timelines for temporal scoring")
    # Work with signed millisecond offsets even if the input clock is unsigned.
    times = times.astype(np.int64)
    samples = samples.astype(np.int64)
    if np.any(times < 0) or times[-1] > np.iinfo(np.int64).max - 4500:
        raise ValueError("timestamps outside supported range")
    idx = np.searchsorted(times, samples)
    if (idx >= len(times)).any() or not np.array_equal(times[idx], samples):
        raise ValueError("uniform samples must belong to the video timeline")
    uniform = visual[:, idx].astype(np.float64)
    centered = uniform - uniform.mean(axis=1, keepdims=True)
    prefix = np.pad(centered.cumsum(axis=1), ((0, 0), (1, 0)))
    result = visual.astype(np.float64, copy=True)
    horizon = min(4500, max_span_ms)
    if horizon >= 500:
        # With multiple neighbors, split the weight evenly between them.
        def support(a: int, b: int) -> np.ndarray:
            left = np.searchsorted(samples, times + a)
            right = np.searchsorted(samples, times + b, side="right")
            return (prefix[:, right] - prefix[:, left]) / np.maximum(1, right - left)

        context = np.zeros_like(result)
        context[1:] += support(-horizon, -500)[:-1]
        context[:-1] += support(500, horizon)[1:]
        context[1:-1] *= 0.5
        result += 0.25 * context
    if motion is not None:
        values = np.asarray(motion, dtype=np.float64)
        if (
            values.shape != samples.shape
            or not np.isfinite(values).all()
            or (values < 0).any()
            or (values > 1).any()
        ):
            raise ValueError("one motion value in [0, 1] is required per sample")
        # Align the cue with the midpoint of the pair. Do not extrapolate.
        if len(samples) > 1:
            centers = samples[:-1] + np.diff(samples) * 0.5
            movement = np.interp(times, centers, values[1:], left=0, right=0)
            result += 0.15 * uniform.std(axis=1, keepdims=True) * movement
    return result
