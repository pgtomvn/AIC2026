"""Optional sentence-based moment selection for offline VBS comparisons."""

from __future__ import annotations

import re
from collections import deque
from collections.abc import Sequence

import numpy as np

from src.retrieval.vbs_moments import FrameKey, MomentRanking, rank_moments


def split_sentences(text: str) -> list[str]:
    """Split a plain English description after sentence punctuation."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("expected a nonempty description")
    return re.split(r"(?<=[.!?])\s+", text.strip())


def _nearby_maxima(times: list[int], column: np.ndarray) -> np.ndarray:
    """Sliding maximum in a closed ±5 s window on an irregular timeline."""
    result = np.empty_like(column)
    window: deque[int] = deque()
    right = 0
    for i, timestamp in enumerate(times):
        while right < len(times) and times[right] <= timestamp + 5000:
            while window and column[window[-1]] <= column[right]:
                window.pop()
            window.append(right)
            right += 1
        while times[window[0]] < timestamp - 5000:
            window.popleft()
        result[i] = column[window[0]]
    return result


def _alternatives(
    times: list[int], phrases: np.ndarray, peaks: np.ndarray, first: int
) -> tuple[int, ...]:
    nearby = np.stack([_nearby_maxima(times, col) for col in phrases.T], axis=1)
    agreement = ((phrases + nearby) * 0.5).mean(axis=1)
    scale = np.maximum(phrases.std(axis=0), 1e-7)
    distinctive = ((phrases - phrases.mean(axis=0)) / scale).max(axis=1)
    chosen = [first]
    for weights in (agreement, distinctive):
        for candidate in np.lexsort((-peaks, -weights)):
            if all(abs(times[candidate] - times[j]) >= 5000 for j in chosen):
                chosen.append(int(candidate))
                break
    return tuple(chosen)


def adaptive_moments(
    keys: Sequence[FrameKey], scores: np.ndarray, sentence_scores: np.ndarray
) -> MomentRanking:
    """Show extra moments only for peaks above the upper Tukey fence.

    Both score matrices use the same frame rows. The first has one column
    per token chunk, the second one per sentence. The full video shortlist
    remains available even when additional frames displace a lower video
    from the first ten images.
    """
    phrases = np.asarray(sentence_scores, dtype=np.float64)
    if (
        phrases.ndim != 2
        or phrases.shape[0] != len(keys)
        or phrases.shape[1] < 1
        or not np.isfinite(phrases).all()
    ):
        raise ValueError("expected finite frame-by-sentence scores aligned with keys")
    base = rank_moments(keys, scores)
    if not base.videos:
        return base
    peaks = np.asarray(scores, dtype=np.float64).max(axis=1)
    lower, upper = np.quantile(peaks[list(base.single)], [0.25, 0.75])
    threshold = upper + 1.5 * (upper - lower)
    groups = []
    ranked = []
    for video, first in zip(base.videos, base.single, strict=True):
        left, right = first, first + 1
        while left and keys[left - 1][:2] == video:
            left -= 1
        while right < len(keys) and keys[right][:2] == video:
            right += 1
        chosen = _alternatives(
            [row[3] for row in keys[left:right]],
            phrases[left:right],
            peaks[left:right],
            first - left,
        )
        group = tuple(left + index for index in chosen)
        groups.append(group)
        ranked.extend(group if peaks[first] > threshold else group[:1])
    return MomentRanking(base.videos, base.single, tuple(groups), tuple(ranked[:10]))
