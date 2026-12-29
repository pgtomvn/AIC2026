"""Deterministic federation of independently ranked canonical batches."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

B01 = "aic25-b1-reference"
B02 = "aic26-b2"
BATCHES = (B01, B02)
VBS_V3C = "vbs-v3c"
VBS_MVK1 = "vbs-mvk1"
VBS_MVK2 = "vbs-mvk2"
VBS_LHE = "vbs-lhe"
VBS_DEFAULT_BATCHES = (VBS_V3C, VBS_MVK1, VBS_MVK2)
VBS_BATCHES = (*VBS_DEFAULT_BATCHES, VBS_LHE)


def search_batches(config: Mapping[str, Any], selected: str) -> tuple[str, ...]:
    """Opt-in default scope; the launch identity remains a single batch."""
    retrieval = config.get("retrieval", {}) if isinstance(config, Mapping) else {}
    if selected in BATCHES:
        enabled = retrieval.get("all_batches", {}).get("enabled", False)
        return BATCHES if enabled else (selected,)
    if selected in VBS_BATCHES:
        vbs_cfg = retrieval.get("vbs_all_batches", {})
        if isinstance(vbs_cfg, Mapping) and bool(vbs_cfg.get("enabled", False)):
            configured = tuple(dict.fromkeys(vbs_cfg.get("batches") or VBS_DEFAULT_BATCHES))
            if not set(configured).issubset(VBS_BATCHES):
                raise ValueError("vbs_all_batches must contain only VBS batch IDs")
            if vbs_cfg.get("include_lhe") and VBS_LHE not in configured:
                configured = (*configured, VBS_LHE)
            return configured if selected in configured else (selected, *configured)
    return (selected,)


def validate_scope(batches: Sequence[str]) -> tuple[str, ...]:
    """Only the two audited batches can be federated; never silently truncate."""
    if len(batches) != 2 or set(batches) != set(BATCHES):
        raise ValueError("combined search requires the audited B01 and B02 batches")
    return BATCHES


def validate_trake_scope(batches: Sequence[str]) -> tuple[str, ...]:
    """Federate distinct VBS timelines or the audited AIC pair, never a mix."""
    if len(batches) >= 2 and set(batches).issubset(VBS_BATCHES):
        if len(set(batches)) != len(batches):
            raise ValueError("duplicate VBS batch")
        return tuple(batch for batch in VBS_BATCHES if batch in batches)
    return validate_scope(batches)


def merge_rankings(rankings: Mapping[str, Sequence[Mapping[str, Any]]], *, limit: int) -> list[dict[str, Any]]:
    """Equal-weight rank fusion, not cross-model raw-score comparison.

    Batch identities are disjoint. A single RRF contribution per item is
    equivalent to stable rank interleaving; ties follow canonical batch order.
    Original branch scores remain available and coordinates are never rewritten.
    """
    if not 1 <= limit <= 100:
        raise ValueError("limit must be between 1 and 100")
    merged: list[dict[str, Any]] = []
    for batch in BATCHES:
        seen = set()
        for rank, item in enumerate(rankings.get(batch, ()), 1):
            if item.get("batch_id") != batch:
                raise ValueError("retrieval returned an out-of-scope batch identity")
            coordinate = item.get("keyframe_ordinal") if batch == B02 else item.get("source_frame_idx")
            identity = (batch, item.get("video_id"), coordinate)
            if identity in seen:
                raise ValueError("retrieval returned duplicate canonical identities")
            seen.add(identity)
            merged.append(dict(item, batch_rank=rank, batch_score=item.get("score"),
                               score=1.0 / (60 + rank), fused_score=1.0 / (60 + rank)))
    merged.sort(key=lambda item: (item["batch_rank"], BATCHES.index(item["batch_id"])))
    return [dict(item, rank=rank) for rank, item in enumerate(merged[:limit], 1)]
