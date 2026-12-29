"""Experimental event selection on local SigLIP2 timelines."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from src.retrieval.vbs_moments import FrameKey, MomentRanking, rank_moments


def visual_changes(unit_vectors: np.ndarray) -> np.ndarray:
    """Cosine distance to the preceding image, for a single video."""
    x = np.asarray(unit_vectors, dtype=np.float64)
    if x.ndim != 2 or not len(x) or not np.allclose(np.einsum("ij,ij->i", x, x), 1.0, atol=1e-5):
        raise ValueError("expected normalized frame embeddings")
    delta = 1.0 - np.einsum("ij,ij->i", x[1:], x[:-1])
    return np.r_[0.0, np.clip(delta, 0, 2)]


def _events(times: list[int], changes: np.ndarray) -> np.ndarray:
    """Start a region on a visual cut, a gap or ten seconds of continuous activity."""
    threshold = np.median(changes[1:]) if len(changes) > 1 else 0
    groups = np.zeros(len(times), dtype=np.int64)
    start = 0
    for i in range(1, len(times)):
        if times[i] == times[i - 1]:
            continue
        if (
            changes[i] > threshold
            or times[i] - times[i - 1] > 5000
            or times[i] - times[start] >= 10_000
        ):
            start = i
        groups[i] = start
    return np.maximum.accumulate(groups)


def _select(
    times: list[int], changes: np.ndarray, sentences: np.ndarray, peaks: np.ndarray, first: int
) -> list[int]:
    labels = _events(times, changes)
    starts, inverse = np.unique(labels, return_inverse=True)
    event_max = np.maximum.reduceat(sentences, starts, axis=0)[inverse]
    agreement = ((sentences + event_max) * 0.5).mean(axis=1)
    scale = np.maximum(sentences.std(axis=0), 1e-7)
    contrast = ((sentences - sentences.mean(axis=0)) / scale).max(axis=1)
    chosen = [first]
    for signal in (agreement, contrast):
        for j in np.lexsort((-peaks, -signal)):
            if all(labels[j] != labels[k] for k in chosen):
                chosen.append(int(j))
                break
    return chosen


def event_moments(
    keys: Sequence[FrameKey],
    scores: np.ndarray,
    sentence_scores: np.ndarray,
    changes: np.ndarray,
    *,
    preserve: bool = False,
) -> MomentRanking:
    """Group by local events. Keep global cosine top ten for a single sentence.

    The ten images and the per-video groups are independent outputs. Multi-sentence
    queries allocate extra slots only to exceptionally strong video peaks.
    With preserve=True, keep the cosine order and reserve at most two slots
    for unseen alternatives from the highest-ranked video.
    """
    phrases = np.asarray(sentence_scores, dtype=np.float64)
    cuts = np.asarray(changes, dtype=np.float64)
    if (
        phrases.ndim != 2
        or phrases.shape[0] != len(keys)
        or not phrases.shape[1]
        or not np.isfinite(phrases).all()
        or cuts.shape != (len(keys),)
        or not np.isfinite(cuts).all()
        or np.any((cuts < 0) | (cuts > 2))
    ):
        raise ValueError("expected aligned sentence scores and visual distances in [0,2]")
    base = rank_moments(keys, scores)
    if not base.videos:
        return base
    peaks = np.asarray(scores, dtype=np.float64).max(axis=1)
    lower, upper = np.quantile(peaks[list(base.single)], [0.25, 0.75])
    fence = upper + 1.5 * (upper - lower)
    groups = []
    ranked = []
    for video, first in zip(base.videos, base.single, strict=True):
        left, right = first, first + 1
        while left and keys[left - 1][:2] == video:
            left -= 1
        while right < len(keys) and keys[right][:2] == video:
            right += 1
        region = slice(left, right)
        indices = _select(
            [key[3] for key in keys[region]],
            cuts[region],
            phrases[region],
            peaks[region],
            first - left,
        )
        group = tuple(left + j for j in indices)
        groups.append(group)
        ranked.extend(group if peaks[first] > fence else group[:1])
    if phrases.shape[1] == 1 or preserve:
        ranked = np.argsort(-peaks, kind="stable")[:10].tolist()
        if phrases.shape[1] > 1 and peaks[base.single[0]] > fence:
            extra = [j for j in groups[0][1:] if j not in ranked]
            ranked = ranked[: 10 - len(extra)] + extra
    return MomentRanking(base.videos, base.single, tuple(groups), tuple(ranked[:10]))
