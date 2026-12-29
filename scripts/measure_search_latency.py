"""Measure a fixed KIS panel against a loopback server without logging query text."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path
from time import perf_counter
from urllib.parse import urlsplit

import requests


def parse_server_timing(header: str) -> dict[str, float]:
    """Extract the duration metrics emitted by src.search_timing, in milliseconds."""
    return {
        name: float(value)
        for name, value in re.findall(
            r"(?:^|,)\s*([\w-]+)\s*;\s*dur=(\d+(?:\.\d+)?)(?=\s*[,;]|\s*$)", header
        )
    }


def summarise(rows: list[dict]) -> dict[str, dict[str, float]]:
    """Use linear interpolation between adjacent observations, ignoring absent stages."""
    samples = defaultdict(list)
    for row in rows:
        for key, value in row["stages"].items():
            samples[key].append(value)
        if "wall_ms" in row:
            samples["wall_ms"].append(row["wall_ms"])

    def percentile(values: list[float], p: int) -> float:
        i, remainder = divmod((len(values) - 1) * p, 100)
        if not remainder:
            return values[i]
        return (values[i] * (100 - remainder) + values[i + 1] * remainder) / 100

    result = {}
    for name, values in samples.items():
        values.sort()
        result[name] = {
            "p50": percentile(values, 50),
            "p95": percentile(values, 95),
            "n": len(values),
        }
    return result


def compare(baseline: list[dict], candidate: list[dict]) -> dict:
    """Pair the nth observation of each query, preserving batch and frame identity."""

    def keyed(rows: list[dict]) -> dict:
        by_id = defaultdict(list)
        for row in rows:
            by_id[row["query_id"]].append(row)
        return {(k, i): r for k, group in by_id.items() for i, r in enumerate(group, 1)}

    before, after = keyed(baseline), keyed(candidate)
    if not before or before.keys() != after.keys():
        raise ValueError("Compare requires identical queries and repeat counts")
    overlaps, lost, labelled = [], set(), 0
    unlabelled = set()
    for key, old in before.items():
        new = after[key]
        if old.get("request_hash") != new.get("request_hash"):
            raise ValueError("Different requests or target labels")
        left, right = (set(map(tuple, row["hits"][:50])) for row in (old, new))
        if not left or not right:
            raise ValueError("Cannot compare empty results")
        overlaps.append(len(left & right) / max(len(left), len(right)))
        if old.get("target_hit") is not None and new.get("target_hit") is not None:
            labelled += 1
            if old["target_hit"] and not new["target_hit"]:
                lost.add(key[0])
        else:
            unlabelled.add(key[0])
    return {
        "overlap": sum(overlaps) / len(overlaps),
        "min_overlap": min(overlaps),
        "lost_targets": sorted(lost) if labelled else None,
        "unlabelled": sorted(unlabelled),
        "labelled": labelled,
    }


def _matches(hit: dict, target: dict) -> bool:
    if any(hit[k] != target[k] for k in ("batch_id", "video_id")):
        return False
    if "source_frame_idx" in target:
        return hit["source_frame_idx"] == target["source_frame_idx"]
    return target["start_ms"] <= hit["timestamp_ms"] <= target["end_ms"]


def _measure(client: requests.Session, url: str, case: dict, target: dict | None) -> dict:
    request = {"query": case["query"], "batch_filters": case["batch_filters"], "top_k": 50}
    started = perf_counter()
    response = client.post(url, json=request, timeout=(5, 180), allow_redirects=False)
    wall = (perf_counter() - started) * 1000
    response.raise_for_status()
    stages = parse_server_timing(response.headers.get("Server-Timing", ""))
    # Visual-only candidates can skip timed SQLite text-anchor resolution entirely.
    if response.status_code != 200 or not {"total", "qdrant"} <= stages.keys():
        raise ValueError(f"Missing search timings for {case['query_id']}")
    doc = response.json()
    hits = doc["hits"][:50]
    keys = [[h["batch_id"], h["video_id"], h["source_frame_idx"]] for h in hits]
    if not hits or len(set(map(tuple, keys))) != len(keys):
        raise ValueError(f"Empty or duplicated hits for {case['query_id']}")
    return {
        "query_id": case["query_id"],
        "request_hash": hashlib.sha256(
            json.dumps([request, target], sort_keys=True).encode()
        ).hexdigest(),
        "wall_ms": round(wall, 3),
        "stages": stages,
        "hits": keys,
        "target_hit": any(_matches(h, target) for h in hits) if target else None,
        "unavailable_channels": doc["evidence"]["unavailable_channels"],
        "conventional_available": doc["evidence"]["conventional_available"],
    }


def main(argv: list[str] | None = None) -> int:
    """Run warmup sweeps then record only measured rounds. Read sibling targets.json if present."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queries", required=True, type=Path)
    parser.add_argument("--base-url", default="http://127.0.0.1:8081")
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--compare", type=Path)
    args = parser.parse_args(argv)
    if not re.fullmatch(r"http://(?:127\.0\.0\.1|localhost|\[::1\])(?::\d+)?/?", args.base_url):
        parser.error("Only a local HTTP server is supported")
    if urlsplit(args.base_url).port == 0 or args.repeat < 1 or args.warmup < 0:
        parser.error("Invalid port or round count")
    if args.out.exists():
        parser.error("Use a new output filename")
    cases = [
        json.loads(line)
        for line in args.queries.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]
    ids = {case["query_id"] for case in cases}
    if not cases or len(ids) != len(cases):
        parser.error("Expected distinct query IDs")
    labels = args.queries.with_name("targets.json")
    targets = json.loads(labels.read_text(encoding="utf-8-sig")) if labels.is_file() else {}
    if targets and set(targets) != ids:
        parser.error("Target IDs must match the panel")
    url = args.base_url.rstrip("/") + "/v1/search"
    rows = []
    with requests.Session() as client:
        client.trust_env = False
        for iteration in range(1 - args.warmup, args.repeat + 1):
            for case in cases:
                row = _measure(client, url, case, targets.get(case["query_id"]))
                if iteration > 0:
                    rows.append({"round": iteration, **row})
            print(f"Completed round {iteration}", flush=True)
    result = {
        "summary": summarise(rows),
        "incomplete_rows": sum(len(row["hits"]) != 50 for row in rows),
        "degraded_rows": sum(
            1 for row in rows if row["unavailable_channels"] or not row["conventional_available"]
        ),
    }
    if args.compare:
        baseline = json.loads(args.compare.read_text(encoding="utf-8-sig"))
        result["comparison"] = compare(baseline["rows"], rows)
    with args.out.open("x", encoding="utf-8") as output:
        json.dump({**result, "rows": rows}, output, allow_nan=False)
    print(json.dumps(result, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
