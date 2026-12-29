"""Second pass for redundant V3C results after the top-20 diversity cutoff."""

from __future__ import annotations

import re
from collections import defaultdict
from contextlib import closing
from itertools import islice
from typing import Any

from src.retrieval.batch_scope import VBS_V3C

# Restrict transcript lookup to descriptions of speech about a specific subject.
_SPEECH = re.compile(
    r"\b(?:explain(?:s|ing|ed)?|discuss(?:es|ing|ed)?|describ(?:e|es|ing|ed)|"
    r"present(?:s|ing|ed)?|talk(?:s|ing|ed)? about|speak(?:s|ing)? about)\s+([^,.!?;:]+)",
    re.I,
)
_SKIP = frozenset("about their these those with from that into this there them while some".split())
_SHOT = re.compile(r"shot:(\d+):(-?\d+)-(\d+)")
_MAX_ROWS = 512
Row = dict[str, Any]


def _speech_frame(
    repository: Any,
    video: str,
    terms: set[str],
    anchors: list[int],
    times: list[int],
    seen: set[int],
) -> Row | None:
    """Look for an unseen canonical shot overlapping the subject near a visual peak."""
    scope = dict(batch_id=VBS_V3C, video_id=video, index_ready_only=True)
    with closing(repository.iter_text_segments(**scope, kind="asr")) as segments:
        cues = [
            cue
            for cue in islice(segments, _MAX_ROWS)
            if cue.batch_id == VBS_V3C
            and cue.video_id == video
            and cue.kind == "asr"
            and terms.intersection(re.findall(r"[a-z]+", cue.text_nfc.lower()))
        ]
    if not cues:
        return None
    best = None
    result = None
    with closing(repository.iter_frames(**scope)) as frames:
        for frame in islice(frames, _MAX_ROWS):
            if (
                frame.batch_id != VBS_V3C
                or frame.video_id != video
                or frame.source_frame_idx in seen
                or any(abs(frame.timestamp_ms - ts) < 8_000 for ts in times)
            ):
                continue
            distance = min(abs(frame.timestamp_ms - ts) for ts in anchors)
            if distance > 30_000:
                continue
            shot = _SHOT.fullmatch(frame.shot_id or "")
            if not shot:
                continue
            ordinal, start, end = map(int, shot.groups())
            if ordinal != frame.keyframe_ordinal or not max(start, 0) <= frame.timestamp_ms <= end:
                continue
            for cue in cues:
                overlap = min(cue.end_ms, end) - max(cue.start_ms, start)
                if overlap < 1_000:
                    continue
                priority = (distance, -overlap, frame.keyframe_ordinal)
                if best is None or priority < best:
                    best = priority
                    result = dict(
                        batch_id=VBS_V3C,
                        video_id=video,
                        source_frame_idx=frame.source_frame_idx,
                        keyframe_ordinal=ordinal,
                        timestamp_ms=frame.timestamp_ms,
                        shot_id=frame.shot_id,
                        score=0.0,
                        channel_ranks={},
                        evidence=[
                            dict(
                                channel="asr",
                                segment_id=cue.segment_id,
                                identity_method="shot_overlap",
                            )
                        ],
                    )
    return result


def _eligible_anchor(row: Row, spatial: bool) -> bool:
    """Never promote a penalized row or skip the spatial pass for its anchor."""
    return (
        not row.get("negation_penalty_applied")
        and not row.get("color_penalty_applied")
        and (not spatial or bool(row.get("spatial_rerank_state")))
    )


def _unseen_cluster(candidates: list[Row], represented: set[str], spatial: bool) -> Row | None:
    """Require independent visual shots around a strong match in an unseen video."""
    groups: dict[str, list[tuple[int, Row]]] = defaultdict(list)
    for rank, row in enumerate(candidates[:200], 1):
        if (
            row.get("batch_id") == VBS_V3C
            and row["video_id"] not in represented
            and type(row.get("timestamp_ms")) is int
            and row.get("shot_id")
            and "visual" in row.get("channel_ranks", {})
        ):
            groups[row["video_id"]].append((rank, row))
    for group in groups.values():
        for rank, anchor in group:
            if rank > 100:
                break
            if not _eligible_anchor(anchor, spatial):
                continue
            shots: dict[str, int] = {}
            for other_rank, other in group:
                if abs(other["timestamp_ms"] - anchor["timestamp_ms"]) <= 3_000:
                    shots.setdefault(other["shot_id"], other_rank)
            if len(shots) >= 3 and sum(r <= 100 for r in shots.values()) >= 2:
                return anchor
    return None


def _recover_moments(
    candidates: list[Row],
    selected: list[Row],
    times: dict[str, list[int]],
    slots: dict[str, int],
    deferred: dict[str, Row],
    spatial: bool,
) -> None:
    """Spend remaining swaps on redundant results, preserving the first twenty."""
    close_pairs: dict[str, int] = {}
    for i, row in enumerate(selected[20:], 20):
        video = row["video_id"]
        if (
            row.get("batch_id") == VBS_V3C
            and video not in deferred
            and len(times.get(video, ())) == 5
            and type(row.get("timestamp_ms")) is int
            and any(
                prev.get("batch_id") == VBS_V3C and prev["video_id"] == video
                and type(prev.get("timestamp_ms")) is int
                and abs(prev["timestamp_ms"] - row["timestamp_ms"]) < 3_000
                for prev in selected[:i]
            )
        ):
            close_pairs[video] = i
    for row in candidates[:50]:
        video = row["video_id"]
        if (
            row.get("batch_id") == VBS_V3C and video in close_pairs
            and _eligible_anchor(row, spatial)
            and type(row.get("timestamp_ms")) is int
            and "visual" in row.get("channel_ranks", {})
            and all(abs(row["timestamp_ms"] - t) >= 8_000 for t in times[video])
        ):
            slots[video] = close_pairs.pop(video)
            deferred[video] = row
            if len(deferred) == 2:
                return
    donor = max(
        (v for v in slots if v not in deferred and len(times[v]) >= 4),
        key=slots.get, default=None,
    )
    if donor is not None:
        cluster = _unseen_cluster(
            candidates, {r["video_id"] for r in selected if r.get("batch_id") == VBS_V3C}, spatial,
        )
        if cluster is not None:
            deferred[donor] = cluster


def revisit(
    query: str,
    candidates: list[Row],
    selected: list[Row],
    repository: Any = None,
    *,
    recover: bool = False,
    spatial: bool = False,
) -> list[Row]:
    """Swap at most two late slots. Only opt-in recovery can introduce a new video."""
    if len(selected) != 50:
        return selected
    times: dict[str, list[int]] = defaultdict(list)
    slots = {}
    for i, row in enumerate(selected):
        if row.get("batch_id") == VBS_V3C and type(row.get("timestamp_ms")) is int:
            video = row["video_id"]
            times[video].append(row["timestamp_ms"])
            if i >= 20:
                slots[video] = i
    if not slots:
        return selected
    prefix = selected[:20]
    eligible = {
        video
        for video in slots
        if sum(r.get("batch_id") == VBS_V3C and r["video_id"] == video for r in prefix) == 2
    }
    if not eligible and not recover:
        return selected
    deferred = {}
    for row in candidates[:20]:
        video = row["video_id"]
        if row.get("batch_id") != VBS_V3C or video not in eligible:
            continue
        ms = row.get("timestamp_ms")
        if type(ms) is not int:
            continue
        # Among the first 20 inputs, only the early quota or temporal
        # suppression can have dropped a candidate from the output.
        if all(abs(ms - ts) >= 8_000 for ts in times[video]):
            deferred.setdefault(video, row)
    speech = _SPEECH.search(query) if repository is not None else None
    if speech:
        if recover:
            eligible.update(
                row["video_id"] for row in prefix
                if row.get("batch_id") == VBS_V3C and row["video_id"] in slots
                and len(times[row["video_id"]]) == 5
            )
        terms = set(re.findall(r"[a-z]{4,}", speech[1].lower())) - _SKIP
        if terms:
            # A heavily represented video can push the first visual hit of
            # another video below input rank 20. Use the diversified anchors.
            anchors: dict[str, list[int]] = defaultdict(list)
            for row in selected:
                if (
                    row.get("batch_id") == VBS_V3C
                    and row["video_id"] in eligible
                    and "visual" in row.get("channel_ranks", {})
                    and type(row.get("timestamp_ms")) is int
                ):
                    anchors[row["video_id"]].append(row["timestamp_ms"])
            for video in sorted(anchors, key=lambda v: -len(anchors[v]))[:4]:
                if len(anchors[video]) < 3:
                    break
                seen = {
                    r["source_frame_idx"]
                    for r in candidates
                    if r.get("batch_id") == VBS_V3C and r["video_id"] == video
                }
                extra = _speech_frame(repository, video, terms, anchors[video], times[video], seen)
                if extra is not None:
                    deferred = {video: extra, **{v: r for v, r in deferred.items() if v != video}}
                    break
    if recover and len(deferred) < 2:
        _recover_moments(candidates, selected, times, slots, deferred, spatial)
    if not deferred:
        return selected
    output = selected.copy()
    for video, item in islice(deferred.items(), 2):
        i = slots[video]
        output[i] = dict(item, rank=i + 1)
    return output
