"""Opt-in, request-local diagnostics for the complete KIS candidate pool."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from src.retrieval.fusion import ChannelRanking, FrameIdentity, canonical_key, frame_identity_key


@dataclass
class FrameTrace:
    """Pass a fresh instance to search(). No query text or media is retained."""

    frames: dict[FrameIdentity, dict[str, Any]] = field(default_factory=dict)
    policy: dict[str, int] = field(default_factory=dict)
    input_count: int = 0

    def export(self) -> dict[str, Any]:
        """Return JSON-compatible records, preserving batch and ordinal coordinates."""
        return {
            "policy": self.policy,
            "input_count": self.input_count,
            "frames": list(self.frames.values()),
        }

    def _row(self, item: Mapping[str, Any]) -> dict[str, Any]:
        key = frame_identity_key(item)
        if key not in self.frames:
            video, source = canonical_key(item)
            payload = item.get("payload")
            data = payload if isinstance(payload, Mapping) else item
            self.frames[key] = {
                "video_id": video,
                "source_frame_idx": source,
                **{
                    name: data.get(name, item.get(name))
                    for name in ("batch_id", "keyframe_ordinal", "timestamp_ms", "shot_id")
                },
                "channels": {},
                "stages": {},
            }
        return self.frames[key]

    def retrieved(self, rankings: Sequence[ChannelRanking]) -> None:
        """Record resolved channel ranks before frame-zero filtering."""
        for channel in rankings:
            for rank, item in enumerate(channel.results, 1):
                score = item.get("score", item.get("_rankingScore"))
                self._row(item)["channels"].setdefault(
                    channel.name,
                    {
                        "retrieved_rank": rank,
                        "raw_score": float(score) if score is not None else None,
                    },
                )

    def fusion(self, rankings: Sequence[ChannelRanking], k: int) -> None:
        """One contribution per identity and channel, at the actual post-filter rank."""
        for channel in rankings:
            for rank, item in enumerate(channel.results, 1):
                details = self._row(item)["channels"][channel.name]
                if "rrf_rank" not in details:
                    details.update(
                        rrf_rank=rank,
                        weight=channel.weight,
                        k=k,
                        contribution=channel.weight / (k + rank),
                    )

    def stage(self, name: str, items: Sequence[Mapping[str, Any]]) -> None:
        """Snapshot values before the next stage can mutate its inputs."""
        for rank, item in enumerate(items, 1):
            entry = {"rank": rank, "score": float(item.get("score", 0.0))}
            if name == "metadata" and "metadata_video_boost" in item:
                entry["boost"] = float(item["metadata_video_boost"])
            self._row(item)["stages"].setdefault(name, entry)

    def diversity(
        self, candidates: Sequence[Mapping[str, Any]], decisions: Sequence[dict[str, Any]]
    ) -> None:
        """Keep every attempted occurrence, including duplicates and the unvisited tail."""
        self.input_count = len(candidates)
        for rank, (item, decision) in enumerate(zip(candidates, decisions, strict=True), 1):
            row = self._row(item)
            row.setdefault("decisions", []).append(
                {
                    "input_rank": rank,
                    "timestamp_ms": item.get("timestamp_ms"),
                    "shot_id": item.get("shot_id"),
                    **decision,
                }
            )
