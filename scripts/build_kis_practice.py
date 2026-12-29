"""Build private timed KIS decks from filtered VBS rounds and local SQLite receipts."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import sqlite3
import sys
import unicodedata
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path
from typing import Any

import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from scripts.index_vectors import vector_receipt_prefix
from src.evaluation.vbs_archive import ReplayTask, load_archive

_BATCH = "vbs-v3c"
_LEAK = re.compile(
    r"\d{5,}|\b\d{1,3}:\d{2}\b|://|[/\\]\w+[/\\]|\.(?:webp|mp4|jpg|srt)\b"
    r"|\b(?:V3C\d?|vbs-v3c|video[_ ]?id|start_ms|end_ms|frame[_ ]?(?:id|idx|#|\d))\b"
    r"|\b(?:\d+\s*(?:ms|milliseconds?)|frame\s*#?\s*\d+)\b|[<>]",
    re.I,
)


def _read_only(path: Path) -> sqlite3.Connection:
    if path.as_posix().startswith("//") or not path.is_file():
        raise ValueError("Expected an existing local SQLite file")
    db = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=5)
    db.execute("PRAGMA query_only=ON")
    db.execute("BEGIN")
    return db


def _clue(task: ReplayTask) -> tuple[str, str, int, int]:
    if task.kind != "KIST" or len(task.targets) != 1 or task.interval_ms is None:
        raise ValueError("not_single_kist")
    video = next(iter(task.targets))
    lo, hi = task.interval_ms
    if not re.fullmatch(r"[0-9]{5}", video) or not 1 <= int(video) <= 28450:
        raise ValueError("invalid_video")
    if type(lo) is not int or type(hi) is not int or not 0 <= lo <= hi <= 86_400_000:
        raise ValueError("invalid_interval")
    initial = [hint for ms, hint in task.hints if ms == 0]
    if len(initial) != 1:
        raise ValueError("missing_or_ambiguous_initial_text")
    query = " ".join(initial[0].split())
    folded = unicodedata.normalize("NFKC", query)
    if (
        not 1 <= len(query) <= 500
        or not any(c.isalpha() for c in query)
        or not folded.isprintable()
        or _LEAK.search(folded)
        or re.search(rf"(?<!\d){int(video)}(?!\d)", folded)
    ):
        raise ValueError("unsafe_clue")
    return query, video, lo, hi


def _eligible(jobs: sqlite3.Connection, prefix: str) -> dict[str, str]:
    if not prefix:
        raise ValueError("Missing vector destination")
    rows = jobs.execute(
        """
        SELECT v.video_id, f.fingerprint, q.fingerprint
        FROM videos v
        JOIN stages f USING(batch_id, video_id)
        JOIN stages q USING(batch_id, video_id)
        WHERE v.batch_id = ? AND v.active = 1
          AND f.stage_name = 'vbs_frames' AND f.state = 'completed'
          AND q.stage_name = 'qdrant_vectors' AND q.state = 'completed'
        """,
        (_BATCH,),
    )
    return {video: fp for video, fp, qfp in rows if fp and qfp.startswith(prefix)}


def _witness(
    frames: sqlite3.Connection, root: Path, fp: str, video: str, lo: int, hi: int
) -> dict[str, Any]:
    rows = frames.execute(
        """
        SELECT source_frame_idx, timestamp_ms, image_uri FROM canonical_frames
        WHERE batch_id = ? AND video_id = ? AND index_ready = 1
            AND artifact_fingerprint = ? AND timestamp_ms BETWEEN ? AND ?
        ORDER BY timestamp_ms, source_frame_idx
        """,
        (_BATCH, video, fp, lo, hi),
    )
    found = False
    for idx, ms, uri in rows:
        found = True
        path = Path(uri)
        if (
            path.parent != root / "v3c" / "keyframes" / video
            or path.suffix.lower() != ".webp"
            or type(ms) is not int
            or type(idx) is not int
            or idx < 0
        ):
            continue
        try:
            if path.resolve() != path.absolute() or not 0 < path.stat().st_size <= 8 << 20:
                continue
            raw = path.read_bytes()
            with Image.open(io.BytesIO(raw), formats=["WEBP"]) as image:
                if image.width * image.height > 16_000_000:
                    continue
                image.load()
        except (ValueError, OSError, SyntaxError, Image.DecompressionBombError):
            continue
        return dict(frame_idx=idx, timestamp_ms=ms, image_sha256=hashlib.sha256(raw).hexdigest())
    raise ValueError("no_readable_frame" if found else "no_indexed_frame_in_interval")


def build(
    tasks: list[ReplayTask],
    root: Path,
    jobs: sqlite3.Connection,
    frames: sqlite3.Connection,
    vector_prefix: str,
) -> tuple[dict[str, dict], dict]:
    """Prioritize played rounds. Reject ambiguous clues before consulting coverage."""
    available = _eligible(jobs, vector_prefix)
    reasons: dict[str, str] = {}
    claims: dict[str, set] = defaultdict(set)
    candidates = []
    seen = set()
    for task in tasks:
        if task.kind != "KIST":
            continue
        source = f"{task.year}/{task.name}"
        if source in seen:
            raise ValueError("Ambiguous archive source key")
        seen.add(source)
        try:
            query, video, lo, hi = _clue(task)
        except ValueError as exc:
            reasons[source] = str(exc)
            continue
        key = re.sub(r"\W+", " ", unicodedata.normalize("NFKC", query).casefold()).strip()
        claims[key].add((video, lo, hi))
        candidates.append((not task.played, source, key, query, video, lo, hi))

    decks = {
        name: {"version": 1, "tasks": []}
        for name in ("kis-practice", "kis-practice-a", "kis-practice-b")
    }
    taken, evidence = set(), {}
    for unused, source, key, query, video, lo, hi in sorted(candidates):
        if len(claims[key]) != 1:
            reasons[source] = "ambiguous_query"
        elif video in taken:
            reasons[source] = "duplicate_video"
        elif video not in available:
            reasons[source] = "inactive_or_incomplete"
        else:
            try:
                proof = _witness(frames, root, available[video], video, lo, hi)
            except ValueError as exc:
                reasons[source] = str(exc)
                continue
            token = "kis-" + hashlib.sha256(key.encode()).hexdigest()[:12]
            if token in evidence:
                raise ValueError("Duplicate task identifier")
            item = dict(
                id=token, query=query, batch_id=_BATCH, video_id=video, start_ms=lo, end_ms=hi
            )
            decks["kis-practice"]["tasks"].append(item)
            split = "kis-practice-b" if unused else "kis-practice-a"
            decks[split]["tasks"].append(item)
            evidence[token] = dict(source=source, played=not unused, deck=split, **proof)
            taken.add(video)

    summary = dict(
        eligible_videos=len(available),
        selected=evidence,
        omitted=reasons,
        counts=dict(Counter(reasons.values())),
    )
    return {name: deck for name, deck in decks.items() if deck["tasks"]}, summary


def save(output: Path, results: dict[str, dict]) -> None:
    """Recheck every existing file before publishing any new deck."""
    if not all(re.fullmatch("[a-z0-9-]+", name) for name in results):
        raise ValueError("Expected a local output name")
    payloads = {
        output / f"{name}.json": (json.dumps(obj, ensure_ascii=False, indent=2) + "\n").encode()
        for name, obj in results.items()
    }
    for path, raw in payloads.items():
        if path.is_symlink() or (path.exists() and path.read_bytes() != raw):
            raise ValueError(f"Existing results differ, select a new output directory: {path.name}")
    output.mkdir(parents=True, exist_ok=True)
    for path, raw in payloads.items():
        if not path.exists():
            with path.open("xb") as file:
                file.write(raw)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--state-dir", type=Path, required=True, help="Selected SQLite pair")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--settings", type=Path, default=ROOT / "config/settings.yaml")
    args = parser.parse_args()
    root = args.data_root.resolve(strict=True)
    if args.out.resolve().is_relative_to(root) or args.out.resolve().is_relative_to(
        args.state_dir.resolve()
    ):
        parser.error("Keep private output separate from input data and databases")
    archive = root / "vbs_archive"
    tasks = []
    sources = {}
    for year in (2025, 2026):
        path = archive / str(year) / f"VBS{year}_run_filtered.json"
        sources[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        tasks.extend(load_archive(archive, year))
    cfg = yaml.safe_load(args.settings.read_text(encoding="utf8"))
    prefix = vector_receipt_prefix(cfg["services"]["qdrant"], _BATCH)
    with (
        closing(_read_only(args.state_dir / "jobs.sqlite3")) as jobs,
        closing(_read_only(args.state_dir / "artifacts.sqlite3")) as frames,
    ):
        decks, report = build(tasks, root, jobs, frames, prefix)
        older = archive / "aggregated/VBS_TextualQueries_19-24.json"
        if older.is_file():
            data = older.read_bytes()
            sources[older.name] = hashlib.sha256(data).hexdigest()
            legacy = json.loads(data)
            ids = set(_eligible(jobs, prefix))
            report["legacy"] = dict(
                queries=len(legacy), with_active_video=sum(r["answer"] in ids for r in legacy)
            )
    if not decks:
        parser.error("No playable KIST tasks in these local stores")
    report.update(source_sha256=sources, vector_prefix=prefix)
    save(args.out, {**decks, "evidence": report})
    print(
        json.dumps(
            dict(decks={k: len(v["tasks"]) for k, v in decks.items()}, omitted=report["counts"])
        )
    )


if __name__ == "__main__":
    main()
