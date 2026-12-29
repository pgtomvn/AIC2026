"""Bounded coarse-to-fine temporal search on a verified LHE CFR time axis."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction
from math import isfinite

SAMPLE_COUNTS = (120, 360, 600, 1080)
MAX_REGIONS = 5


def local_grid(center: int, rate: Fraction, total: int, radius: int, hz: int) -> set[int]:
    """Sample offsets independently to avoid accumulating error at fractional fps."""
    ids = {center + round(k * rate / hz) for k in range(-radius, radius + 1)}
    return {i for i in ids if 0 <= i < total}


def select_centers(sample: dict[int, float], rate: Fraction, requested: int) -> list[int]:
    """Choose peaks from the original scores, before any local search."""
    peaks: list[int] = []
    for i in sorted(sample, key=lambda k: (-sample[k], k)):
        if all(abs(i - p) > 40 * rate for p in peaks):
            peaks.append(i)
            if len(peaks) == requested:
                break
    return peaks


def sparse_grid(total: int, samples: int) -> list[int]:
    """Use nested odd subdivisions of the original 120 bins, including the 24 anchors."""
    if type(samples) is not int or samples not in SAMPLE_COUNTS:
        raise ValueError("Unsupported LHE sample count")
    if type(total) is not int or not samples <= total <= 2_000_000:
        raise ValueError("Invalid LHE frame count for this grid")
    return [(2 * i + 1) * total // (2 * samples) for i in range(samples)]


@dataclass(frozen=True)
class DenseOptions:
    """Each region adds at most 40 half-second and 10 tenth-second offsets."""

    samples: int = 360
    regions: int = 3

    def __post_init__(self) -> None:
        if type(self.samples) is not int or self.samples not in SAMPLE_COUNTS:
            raise ValueError("Unsupported LHE sample count")
        if type(self.regions) is not int or not 1 <= self.regions <= MAX_REGIONS:
            raise ValueError("Invalid LHE region count")

    @property
    def image_limit(self) -> int:
        return self.samples + 50 * self.regions


@dataclass
class DenseResult:
    scores: dict[int, float]
    windows: dict[int, set[int]]
    hits: list[int]


def scan(
    total: int,
    rate: Fraction,
    score: Callable[[list[int]], dict[int, float]],
    options: DenseOptions = DenseOptions(),
) -> DenseResult:
    """Score each frame once and freeze all centers before inspecting any local peaks."""
    if not isinstance(rate, Fraction) or not 1 <= rate <= 60:
        raise ValueError("Expected a rational LHE frame rate")
    scores: dict[int, float] = {}

    def fill(indices: set[int]) -> None:
        pending = sorted(indices - scores.keys())
        if not pending:
            return
        if len(pending) + len(scores) > options.image_limit:
            raise ValueError("LHE image budget exceeded")
        batch = score(pending)
        if batch.keys() != set(pending) or any(
            type(i) is not int or not isfinite(v) or abs(v) > 1.000001 for i, v in batch.items()
        ):
            raise ValueError("Invalid or incomplete cosine scores")
        scores.update(batch)

    def order(i: int) -> tuple[float, int]:
        return -scores[i], i

    coarse = sparse_grid(total, options.samples)
    fill(set(coarse))
    centers = select_centers(scores, rate, options.regions)
    windows: dict[int, set[int]] = {}
    for center in centers:
        indices = local_grid(center, rate, total, 20, 2)
        fill(indices)
        indices.update(local_grid(min(indices, key=order), rate, total, 5, 10))
        fill(indices)
        windows[center] = indices

    # Lead with one local winner per region. Then surface distant coarse matches,
    # and fill any remaining slots by cosine so nearby frames cannot crowd out regions.
    hits = sorted((min(ids, key=order) for ids in windows.values()), key=order)
    for i in sorted(coarse, key=order):
        if len(hits) >= 10:
            break
        if all(abs(i - j) > 10 * rate for j in hits):
            hits.append(i)
    for i in sorted(scores, key=order):
        if len(hits) >= 10:
            break
        if i not in hits:
            hits.append(i)
    return DenseResult(scores, windows, hits)
