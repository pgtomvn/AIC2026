"""Select separate moments from a frozen set of frame-to-query cosine scores."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TypeAlias

import numpy as np

FrameKey: TypeAlias = tuple[str, str, int, int]  # batch, video, ordinal, milliseconds
VideoKey: TypeAlias = tuple[str, str]


@dataclass(frozen=True, slots=True)
class MomentRanking:
    """Indices refer to the caller's original rows, never to decoded frame numbers."""

    videos: tuple[VideoKey, ...]
    single: tuple[int, ...]
    groups: tuple[tuple[int, ...], ...]
    ranked: tuple[int, ...]


def _support(times: np.ndarray, scores: np.ndarray) -> np.ndarray:
    """Average midrank across query parts, with bounded temporal support."""
    # Keep the midrank numerators integral until the last division. Subtracting
    # floating point prefix sums can otherwise change the order of equal scores.
    ranks = np.zeros(len(times), dtype=np.int64)
    for column in scores.T:
        ordered = np.sort(column)
        left = np.searchsorted(ordered, column, side="left")
        right = np.searchsorted(ordered, column, side="right")
        ranks += left + right
    # Include both endpoints and the anchor. Never cross a video boundary.
    lo = np.searchsorted(times, times - 2500)
    hi = np.searchsorted(times, times + 2500, side="right")
    prefix = np.concatenate(([0], np.cumsum(ranks)))
    counts = hi - lo
    return (3 * ranks * counts + prefix[hi] - prefix[lo]) / (
        8 * len(times) * scores.shape[1] * counts
    )


def _boundaries(keys: Sequence[FrameKey]) -> list[int]:
    """Check the identity and clock contract of a concatenated timeline."""
    starts = []
    previous: FrameKey | None = None
    for i, (batch, video, ordinal, ms) in enumerate(keys):
        if not (
            isinstance(batch, str)
            and batch.strip()
            and isinstance(video, str)
            and video.strip()
            and type(ordinal) is int
            and ordinal >= 0
            and type(ms) is int
            and 0 <= ms <= 2**63 - 2501
        ):
            raise ValueError("invalid batch, video, ordinal or timestamp")
        if previous is None or (batch, video) != previous[:2]:
            if previous is not None and (batch, video) < previous[:2]:
                raise ValueError("sort timelines by batch and video")
            starts.append(i)
        elif ordinal <= previous[2] or ms < previous[3]:
            raise ValueError("expected increasing ordinals and nondecreasing times")
        previous = batch, video, ordinal, ms
    return starts


def rank_moments(keys: Sequence[FrameKey], scores: np.ndarray) -> MomentRanking:
    """Keep ten video peaks and up to two more moments per video, at least 5 s apart.

    Keys are sorted by batch, video and ordinal. Scores have one row per key and
    one column per text chunk. The ten-image budget is independent of the ten
    videos. Ties favor earlier input rows. A small corpus may return fewer hits.
    """
    matrix = np.asarray(scores, dtype=np.float64)
    if (
        matrix.ndim != 2
        or matrix.shape[0] != len(keys)
        or matrix.shape[1] < 1
        or not np.isfinite(matrix).all()
    ):
        raise ValueError("expected a finite frame-by-query matrix aligned with keys")
    if not len(keys):
        return MomentRanking((), (), (), ())
    starts = _boundaries(keys)
    peaks = matrix.max(axis=1)
    maxima = np.maximum.reduceat(peaks, starts)
    order = np.argsort(-maxima, kind="stable")[:10]
    starts.append(len(keys))
    groups = []
    for i in order:
        start, end = starts[i], starts[i + 1]
        local = peaks[start:end]
        times = np.array([k[3] for k in keys[start:end]], dtype=np.int64)
        first = int(np.argmax(local))
        chosen = [first]
        if times[-1] - times[0] >= 5000:
            support = _support(times, matrix[start:end])
            for row in np.lexsort((-local, -support)):
                if all(abs(int(times[row]) - int(times[j])) >= 5000 for j in chosen):
                    chosen.append(int(row))
                    if len(chosen) == 3:
                        break
        groups.append(tuple(start + j for j in chosen))
    single = tuple(g[0] for g in groups)
    candidates = (j for group in groups for j in group)
    ranked = sorted(candidates, key=lambda j: (-peaks[j], j))[:10]
    return MomentRanking(
        videos=tuple((keys[j][0], keys[j][1]) for j in single),
        single=single,
        groups=tuple(groups),
        ranked=tuple(ranked),
    )
