"""Offline paired ablation of speech matches and directed NEXT links on fixed candidates.

The segment-level graph is local to one batch. It never changes the running search indexes.
"""

from __future__ import annotations

import math
import re
import unicodedata
from bisect import bisect_left
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

from src.graph.topic_graph import AsrSegment

Mode = Literal["nodes", "forward", "reverse", "undirected", "time"]
_STOP = frozenset(
    "a an the is are was were to from at on in of for and or by their they he her him she his "
    "this that with then be it as my i me us we you your our".split()
)
_MAX_SPAN_MS = 30_000


def _tokens(text: str) -> list[str]:
    return re.findall(r"[^\W_]+", unicodedata.normalize("NFC", text).casefold())


def _terms(text: str) -> frozenset[str]:
    return frozenset(_tokens(text)) - _STOP


def estimated_term_ms(cue: AsrSegment, phrase: str) -> int | None:
    """Estimate a playback point assuming equally spaced words, including repeats."""
    terms = _terms(phrase)
    words = _tokens(cue.text)
    centers = [i + 0.5 for i, word in enumerate(words) if word in terms]
    if not centers or not 0 <= cue.start_ms < cue.end_ms:
        return None
    fraction = sum(centers) / len(centers) / len(words)
    return round(cue.start_ms + fraction * (cue.end_ms - cue.start_ms))


@dataclass(frozen=True, slots=True)
class Candidate:
    video_id: str
    times_ms: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class SpeechMatch:
    candidate: Candidate
    support: float = 0.0
    bonus: float = 0.0
    segments: tuple[int, ...] = ()


@dataclass(frozen=True, slots=True)
class SpeechGraph:
    """Canonical timestamps, directed edges and binary term postings for a single batch."""

    vertices: tuple[AsrSegment, ...]
    frames_ms: tuple[int | None, ...]
    edges: frozenset[tuple[int, int]]
    postings: Mapping[str, tuple[int, ...]]

    def _scores(
        self,
        text: str,
        videos: set[str] | None,
        *,
        use_audio_clock: bool = False,
        conservative: bool = False,
    ) -> dict[int, float]:
        scores: dict[int, float] = defaultdict(float)
        counts: dict[int, int] = defaultdict(int)
        total = 0.0
        for term in sorted(_terms(text)):
            postings = self.postings.get(term, ())
            weight = 1 + math.log((1 + len(self.vertices)) / (1 + len(postings)))
            total += weight
            for idx in postings:
                if videos is not None and self.vertices[idx].video_id not in videos:
                    continue
                if use_audio_clock or self.frames_ms[idx] is not None:
                    scores[idx] += weight
                    counts[idx] += 1
        threshold, minimum = (0.50, 2) if conservative else (0.30, 1)
        return {
            i: s / total
            for i, s in scores.items()
            if s >= threshold * total and counts[i] >= minimum
        }

    def speech_pairs(
        self,
        first: str,
        then: str,
        *,
        videos: Iterable[str] | None = None,
        max_span_ms: int = _MAX_SPAN_MS,
        mode: Literal["independent", "ordered", "next"] = "ordered",
        conservative: bool = True,
        use_frames: bool = False,
    ) -> list[SpeechMatch]:
        """Return only supported videos, one pair each. Default times are ASR midpoints.

        Independent is a control that ignores order and span and returns the best
        distinct cues in chronological order. NEXT only rewards an ordered pair.
        Input video order breaks score ties. No missing candidate is synthesized.
        """
        if not all(isinstance(x, str) and x.strip() for x in (first, then)):
            raise ValueError("Two nonempty speech descriptions required")
        if type(max_span_ms) is not int or not 0 < max_span_ms <= _MAX_SPAN_MS:
            raise ValueError("max_span_ms must be an integer in [1, 30000]")
        if mode not in ("independent", "ordered", "next"):
            raise ValueError("Unknown speech comparison")
        if isinstance(videos, str):
            raise ValueError("Expected a collection of video identifiers")
        ranks = None if videos is None else {v: i for i, v in enumerate(dict.fromkeys(videos))}
        allowed = None if ranks is None else set(ranks)
        left, right = (
            self._scores(q, allowed, use_audio_clock=not use_frames, conservative=conservative)
            for q in (first, then)
        )
        if not left or not right:
            return []

        def tick(i: int) -> int:
            if use_frames:
                frame = self.frames_ms[i]
                assert frame is not None
                return frame
            s = self.vertices[i]
            return (s.start_ms + s.end_ms) // 2

        by_video: dict[str, list[int]] = defaultdict(list)
        for j in sorted(right):
            by_video[self.vertices[j].video_id].append(j)
        best: dict[str, SpeechMatch] = {}
        for i in sorted(left):
            v = self.vertices[i].video_id
            a = tick(i)
            for j in by_video.get(v, ()):
                b = tick(j)
                if a == b or i == j:
                    continue
                if mode != "independent" and not (i < j and 0 < b - a <= max_span_ms):
                    continue
                support = (left[i] + right[j]) / 2
                bonus = 0.25 * support if mode == "next" and j == i + 1 else 0.0
                prev = best.get(v)
                if prev is None or support + bonus > prev.support + prev.bonus:
                    times, ids = ((a, b), (i, j)) if a < b else ((b, a), (j, i))
                    best[v] = SpeechMatch(Candidate(v, times), support, bonus, ids)

        return sorted(
            best.values(),
            key=lambda m: (
                -m.support - m.bonus,
                ranks[m.candidate.video_id] if ranks is not None else 0,
                m.candidate.video_id,
            ),
        )

    def _matches(
        self,
        steps: Sequence[str],
        videos: set[str],
        mode: Mode,
    ) -> Iterable[SpeechMatch]:
        first = self._scores(steps[0], videos)
        if len(steps) == 1:
            for i in sorted(first):
                tick = self.frames_ms[i]
                if tick is not None:
                    yield SpeechMatch(
                        Candidate(self.vertices[i].video_id, (tick,)), first[i], segments=(i,)
                    )
            return

        second = self._scores(steps[1], videos)
        by_video: dict[str, list[int]] = defaultdict(list)
        for i in sorted(first.keys() | second.keys()):
            by_video[self.vertices[i].video_id].append(i)
        for video, ids in by_video.items():
            for pos, i in enumerate(ids):
                left = self.frames_ms[i]
                if left is None:
                    continue
                for j in ids[pos + 1 :]:
                    right = self.frames_ms[j]
                    if right is None or not 0 < right - left <= _MAX_SPAN_MS:
                        continue
                    direct = _pair_score(first.get(i), second.get(j))
                    reverse = _pair_score(second.get(i), first.get(j))
                    base = max(direct, reverse)
                    if not base:
                        continue
                    reward = 0.0
                    if mode == "time":
                        reward = direct
                    elif (i, j) in self.edges:
                        reward = {
                            "forward": direct,
                            "reverse": reverse,
                            "undirected": base,
                            "nodes": 0.0,
                        }[mode]
                    yield SpeechMatch(Candidate(video, (left, right)), base, 0.25 * reward, (i, j))

    def rerank(
        self,
        steps: Sequence[str],
        candidates: Sequence[Candidate],
        mode: Mode,
    ) -> list[SpeechMatch]:
        """Return one path per supplied video. With no speech support keep its original path."""
        if mode not in ("nodes", "forward", "reverse", "undirected", "time"):
            raise ValueError("unknown ablation mode")
        if isinstance(steps, str) or len(steps) not in (1, 2) or not all(s.strip() for s in steps):
            raise ValueError("expected one or two nonempty steps")
        best = {c.video_id: SpeechMatch(c) for c in candidates}
        if len(best) != len(candidates) or any(len(c.times_ms) != len(steps) for c in candidates):
            raise ValueError("one candidate with matching steps per video required")
        for match in self._matches(steps, set(best), mode):
            video = match.candidate.video_id
            prev = best[video]
            if match.support + match.bonus > prev.support + prev.bonus:
                best[video] = match
        ranks = {c.video_id: i for i, c in enumerate(candidates, 1)}

        def score(match: SpeechMatch) -> float:
            return 60 / (60 + ranks[match.candidate.video_id]) + match.support + match.bonus

        return sorted(best.values(), key=score, reverse=True)


def _pair_score(left: float | None, right: float | None) -> float:
    return (left + right) / 2 if left is not None and right is not None else 0.0


def _nearest(segment: AsrSegment, times: Sequence[int]) -> int | None:
    center = (segment.start_ms + segment.end_ms) / 2
    pos = bisect_left(times, center)
    if not len(times):
        return None
    tick = min(times[max(0, pos - 1) : pos + 1], key=lambda t: (abs(t - center), t))
    if segment.start_ms - 1000 <= tick <= segment.end_ms + 1000:
        return int(tick)
    return None


def build_speech_graph(
    segments: Iterable[AsrSegment],
    timestamps_ms: Mapping[str, Sequence[int]],
) -> SpeechGraph:
    """Connect consecutive valid utterances only. Never bridge a missing frame."""
    ticks = {v: sorted(set(times)) for v, times in timestamps_ms.items()}
    vertices = sorted(
        (s for s in segments if 0 <= s.start_ms < s.end_ms and s.text.strip()),
        key=lambda s: (s.video_id, s.start_ms, s.end_ms),
    )
    frames = tuple(_nearest(s, ticks.get(s.video_id, ())) for s in vertices)
    edges = set()
    postings: dict[str, list[int]] = defaultdict(list)
    for i, s in enumerate(vertices):
        for term in _terms(s.text):
            postings[term].append(i)
        if i and vertices[i - 1].video_id == s.video_id:
            a, b = frames[i - 1], frames[i]
            if a is not None and b is not None and 0 < b - a <= _MAX_SPAN_MS:
                edges.add((i - 1, i))
    return SpeechGraph(
        tuple(vertices), frames, frozenset(edges), {k: tuple(v) for k, v in postings.items()}
    )
