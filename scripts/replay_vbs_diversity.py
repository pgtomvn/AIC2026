"""Replay VBS diversity policies from a complete frame trace or bounded KIS response."""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.retrieval.fusion import diversify, frame_identity_key

_BATCHES = ("vbs-v3c", "vbs-mvk1", "vbs-mvk2", "vbs-lhe")
_LIMIT = 16 << 20


def _direct(path: Path) -> Path:
    if path.as_posix().startswith("//") or path.absolute() != path.resolve(strict=True):
        raise ValueError("Expected a direct local path")
    if not path.is_file():
        raise ValueError("Expected a local file")
    return path


def _key(row: dict) -> tuple[str, int]:
    if not isinstance(row, dict) or "payload" in row:
        raise ValueError("Expected a flat frame record")
    video = row.get("video_id")
    frame = row.get("source_frame_idx")
    if not isinstance(video, str) or not video or type(frame) is not int or not 0 <= frame < 2**63:
        raise ValueError("Invalid video or source index")
    return video, frame


def _keys(rows: list[dict]) -> list[tuple[str, int]]:
    return [_key(r) for r in rows]


def _load_frames(db: sqlite3.Connection, rows: list[dict]) -> dict[tuple[str, int], dict]:
    # Public stage traces omit batch IDs. Reject ambiguous cross-batch keys.
    result = {}
    for row in rows:
        key = _key(row)
        if key not in result:
            matches = db.execute(
                "SELECT batch_id, keyframe_ordinal, timestamp_ms, shot_id FROM canonical_frames "
                "WHERE batch_id IN (?,?,?,?) AND video_id=? AND source_frame_idx=? AND index_ready=1",
                (*_BATCHES, *key),
            ).fetchmany(2)
            if len(matches) != 1:
                raise ValueError("Missing or ambiguous VBS frame")
            batch, ordinal, ms, shot = matches[0]
            if not shot or type(ms) is not int or ms < 0:
                raise ValueError("Missing a shot or frame time")
            result[key] = dict(
                batch_id=batch,
                video_id=key[0],
                source_frame_idx=key[1],
                keyframe_ordinal=ordinal,
                timestamp_ms=ms,
                shot_id=shot,
            )
        for name in ("batch_id", "timestamp_ms", "shot_id", "keyframe_ordinal"):
            if name in row and row[name] != result[key][name]:
                raise ValueError("Frame metadata differs from the ledger")
    if len({(r["batch_id"], r["video_id"], r["shot_id"]) for r in result.values()}) != len(result):
        raise ValueError("Replay requires distinct shots per video")
    return result


def _video(row: dict) -> tuple[str, str]:
    return row["batch_id"], row["video_id"]


def _retain_videos(before: list[dict], original: list[dict]) -> list[dict]:
    """Offer a missed third peak only in a redundant tail slot, preserving all videos."""
    top = original[:10]
    third = before[2]
    if len({_video(r) for r in before[:3]}) == 1 and _key(third) not in _keys(top):
        for slot in (9, 8):
            victim = _video(top[slot])
            if victim != _video(third) and any(_video(r) == victim for r in top[:slot]):
                top[slot] = third
                break
    return top


def replay(payload: dict, db: sqlite3.Connection) -> dict:
    """Vary only the first 20 candidates and compare the resulting top ten.

    Requires the standard 2/5 quotas, cutoff 20 and 3000 ms separation. The
    saved raw-refinement prefix must feed diversity directly (no sequence
    fusion). Replay refuses repeated shots or a mismatching baseline prefix.
    """
    trace = payload["query_processing"]["rank_trace"]
    before = trace["raw_refinement"]
    after = trace["diversity"]
    hits = payload["hits"]
    for rows in (before, after):
        if len(rows) != 20 or [r["rank"] for r in rows] != list(range(1, 21)):
            raise ValueError("Expected a complete 20-row rank trace")
    if len(hits) < 20 or any(
        r.get("batch_id") not in _BATCHES or "temporal_sequence" in (r.get("channel_ranks") or {})
        for r in hits[:20]
    ):
        raise ValueError("Expected an ordinary, non-sequence VBS search")
    if (
        len(set(_keys(before))) != 20
        or len(set(_keys(after))) != 20
        or _keys(hits[:20]) != _keys(after)
    ):
        raise ValueError("Trace has duplicates or disagrees with the response")
    lookup = _load_frames(db, before + after + hits[:20])
    raw = [lookup[k] for k in _keys(before)]
    baseline = [lookup[k] for k in _keys(after)]
    original = diversify(raw)
    if _keys(original) != _keys(baseline[: len(original)]):
        raise ValueError("Could not reproduce the original prefix")
    # Newly admitted frames all belong to videos with two earlier selections.
    # Under the original suffix cap those videos are already saturated.
    suffix = baseline[len(original) :]
    if set(_keys(suffix)) & set(_keys(raw)):
        raise ValueError("Rejected frame unexpectedly resurfaced in the suffix")
    variants = {"baseline": baseline[:10]}
    for quota in (2, 3, 5, 10):
        for gap in (3000, 0):
            changed = diversify(
                raw, early_per_video=quota, late_per_video=max(quota, 5), min_separation_ms=gap
            )
            variants[f"quota{quota}_gap{gap}"] = (changed + suffix)[:10]
    variants["keep_first_three"] = (
        raw[:3] + [r for r in baseline if _key(r) not in _keys(raw[:3])]
    )[:10]
    variants["retain_videos"] = _retain_videos(raw, baseline)
    return {
        name: dict(
            videos=len({_video(r) for r in ranking}),
            hits=[
                dict(
                    batch_id=r["batch_id"],
                    video_id=r["video_id"],
                    source_frame_idx=r["source_frame_idx"],
                    timestamp_ms=r["timestamp_ms"],
                )
                for r in ranking
            ],
        )
        for name, ranking in variants.items()
    }


def region_trials(raw: list[dict], baseline: list[dict], log: list[dict]) -> dict[str, list[dict]]:
    """Replay two fixed-size alternatives on validated VBS top-50 decisions only.

    The first arm adds a distant second moment for a singleton from the first
    twelve. The second retries early quota rejections just after rank twenty,
    exchanging only a later slot of the same video. Neither uses target labels.
    """
    if len(baseline) != 50 or len(log) != len(raw):
        raise ValueError("Expected a complete top 50 and one decision per candidate")
    times = defaultdict(list)
    for row in baseline:
        times[_video(row)].append(row["timestamp_ms"])
    protected = {frame_identity_key(row) for row in baseline}
    singletons = {
        _video(row): None for row in baseline[:12] if len(times[_video(row)]) == 1
    }
    deferred = {}
    for item, decision in zip(raw[:300], log[:300], strict=True):
        video = _video(item)
        if video not in times or frame_identity_key(item) in protected:
            continue
        if any(abs(item["timestamp_ms"] - ts) < 8_000 for ts in times[video]):
            continue
        if video in singletons and singletons[video] is None:
            singletons[video] = item
        if (
            len(deferred) < 2 and decision["reason"] == "video_quota"
            and decision["quota"] == 2 and len(times[video]) > 2
        ):
            deferred.setdefault(video, item)

    repeats = Counter(map(_video, baseline))
    drop = set()
    last = {}
    choices = [item for item in singletons.values() if item is not None][:2]
    for index in range(49, 19, -1):
        video = _video(baseline[index])
        if len(drop) < len(choices) and repeats[video] > 1:
            repeats[video] -= 1
            drop.add(index)
        if video in deferred:
            last.setdefault(video, index)
    # Reconstruct by position to handle ties and retain the order of surviving rows.
    removed = set(last.values())
    second = [row for i, row in enumerate(baseline) if i not in drop] + choices[:len(drop)]
    retry = baseline[:20] + [item for v, item in deferred.items() if v in last] + [
        baseline[i] for i in range(20, 50) if i not in removed
    ]
    return {
        name: [dict(item, rank=i) for i, item in enumerate(rows, 1)]
        for name, rows in (("second_region", second), ("retry_quota", retry))
    }


def replay_trace(trace: dict, *, regions: bool = False) -> dict:
    """Reconstruct the actual input, including rejected frames beyond the UI trace."""
    policy = trace["policy"]
    limit = policy["limit"]
    if (
        type(limit) is not int
        or not 1 <= limit <= 100
        or policy
        != dict(
            limit=limit,
            min_separation_ms=3000,
            early_cutoff=20,
            early_per_video=2,
            late_per_video=5,
        )
    ):
        raise ValueError("Expected the standard 2/5, 20-result, 3000 ms policy")
    ordered = {}
    recorded = {}
    expected = {}
    seen = set()
    for row in trace["frames"]:
        _key(row)
        key = frame_identity_key(row)
        if row["batch_id"] not in _BATCHES or key in seen:
            raise ValueError("Expected unique VBS frame identities")
        seen.add(key)
        stages = row["stages"]
        final = stages.get("diversity")
        if final:
            expected[key] = final["rank"]
        for item in row.get("decisions", ()):
            rank = item["input_rank"]
            ms = item["timestamp_ms"]
            if type(rank) is not int or rank in ordered or type(ms) is not int or ms < 0:
                raise ValueError("Duplicate or invalid rank, or missing VBS timestamp")
            ordered[rank] = dict(
                batch_id=key[0],
                video_id=key[1],
                source_frame_idx=key[2],
                timestamp_ms=ms,
                shot_id=item["shot_id"],
            )
            recorded[rank] = {
                k: v for k, v in item.items() if k not in {"input_rank", "timestamp_ms", "shot_id"}
            }
    indices = range(1, len(ordered) + 1)
    if not ordered or len(ordered) != trace["input_count"] or set(ordered) != set(indices):
        raise ValueError("Missing diversity input ranks")
    raw = [ordered[i] for i in indices]
    log = []
    baseline = diversify(raw, limit=limit, decisions=log)
    if log != [recorded[i] for i in indices] or expected != {
        frame_identity_key(h): h["rank"] for h in baseline
    }:
        raise ValueError("Trace disagrees with original decisions or selected ranks")
    if regions and limit != 50:
        raise ValueError("Region trials require limit 50")
    # Mask only shot IDs to exercise the existing same-video gap test across cuts.
    strict = diversify([dict(r, shot_id=None) for r in raw], limit=limit)
    return {
        name: [
            dict(
                batch_id=h["batch_id"],
                video_id=h["video_id"],
                source_frame_idx=h["source_frame_idx"],
                timestamp_ms=h["timestamp_ms"],
            )
            for h in hits
        ]
        for name, hits in {
            "baseline": baseline,
            "quota3": diversify(raw, limit=limit, early_per_video=3),
            "quota2_all": diversify(raw, limit=limit, late_per_video=2),
            "no_gap": diversify(raw, limit=limit, min_separation_ms=0),
            "gap_all_shots": strict,
            **(region_trials(raw, baseline, log) if regions else {}),
        }.items()
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--response", type=Path, help="Saved /v1/kis/search JSON")
    source.add_argument("--frame-trace", type=Path, help="Complete KIS FrameTrace.export() JSON")
    parser.add_argument("--ledger", type=Path, help="Local artifacts SQLite for --response only")
    parser.add_argument(
        "--regions", action="store_true", help="Compare distant alternatives on a full top-50 trace"
    )
    args = parser.parse_args()
    if args.regions and not args.frame_trace:
        parser.error("--regions requires --frame-trace")
    if bool(args.response) != bool(args.ledger):
        parser.error("Pass --ledger only and always with --response")
    try:
        with _direct(args.response or args.frame_trace).open("rb") as stream:
            data = stream.read(_LIMIT + 1)
        if len(data) > _LIMIT:
            raise ValueError("Response exceeds 16 MiB")
        if args.frame_trace:
            result = replay_trace(json.loads(data), regions=args.regions)
        else:
            uri = _direct(args.ledger).resolve().as_uri() + "?mode=ro"
            with closing(sqlite3.connect(uri, uri=True)) as db:
                db.execute("BEGIN")
                result = replay(json.loads(data), db)
    except (
        ValueError,
        OSError,
        sqlite3.Error,
        KeyError,
        TypeError,
        AttributeError,
        RecursionError,
    ) as exc:
        parser.error(str(exc))
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
