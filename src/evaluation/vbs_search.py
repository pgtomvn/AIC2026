"""Offline V3C baselines. Neither backend receives tasks, targets or judgements."""

from __future__ import annotations

import heapq
import json
import re
import sqlite3
import zipfile
from collections.abc import Sequence
from contextlib import closing
from dataclasses import dataclass, field
from itertools import zip_longest
from pathlib import Path

import numpy as np

from src.embedding.siglip_encoder import SigLIP2Encoder
from src.evaluation.vbs_visione import VisioneTextEncoder
from src.ingest.vbs_importer import decode_bytes_with_fallback, v3c_part_for_video_id
from src.query.vbs_decomposition import Decomposition
from src.retrieval.vbs_hints import VideoMatch


@dataclass
class Rankings:
    available: set[str]
    by_text: dict[str, list[VideoMatch]]
    ordered: dict[str, list[VideoMatch]] = field(default_factory=dict)
    empty_documents: int = 0
    timelines: dict[str, np.ndarray] = field(default_factory=dict)
    decompositions: dict[str, Decomposition] = field(default_factory=dict)
    pair_rankings: dict[tuple[str, ...], list[VideoMatch]] = field(default_factory=dict)


_STOP = frozenset(
    "the and this that with for from are was were you she his her they their its there into "
    "has have been who what where how which does can find show shot shots video seen".split()
)


def _fts_query(query: str) -> str:
    # Never pass query syntax, column names or scoring operators to SQLite.
    terms = re.findall(r"[^\W_]+", query.casefold())
    unique = dict.fromkeys(t for t in terms if t not in _STOP and (len(t) > 2 or t.isdecimal()))
    return " OR ".join(f'"{word}"' for word in list(unique)[:128])


def whisper_rankings(folder: Path, queries: Sequence[str], limit: int) -> Rankings:
    """One BM25 document per nonempty Whisper transcript, kept in RAM."""
    available: set[str] = set()
    seen: set[str] = set()
    results: dict[str, list[VideoMatch]] = {}
    with closing(sqlite3.connect(":memory:")) as db:
        db.execute("PRAGMA temp_store = MEMORY")
        db.execute(
            "CREATE VIRTUAL TABLE speech USING fts5(words, tokenize='porter unicode61', content='')"
        )
        for part in ("V3C1", "V3C2", "V3C3"):
            with zipfile.ZipFile(folder / f"{part}.zip") as archive:
                for info in archive.infolist():
                    if not info.filename.endswith(".txt"):
                        continue
                    video = Path(info.filename).stem
                    if (
                        not re.fullmatch(r"[0-9]{5}", video)
                        or video in seen
                        or v3c_part_for_video_id(video) != part
                        or info.file_size > 2**20
                    ):
                        raise ValueError(
                            f"invalid, duplicate or oversized transcript: {info.filename}"
                        )
                    seen.add(video)
                    text, _ = decode_bytes_with_fallback(archive.read(info))
                    text = " ".join(
                        line
                        for line in text.splitlines()
                        if line.strip().casefold() not in {"music", "[music]", "(music)", "♪"}
                    )
                    if not re.search(r"\w", text):
                        continue
                    db.execute("INSERT INTO speech(rowid, words) VALUES (?, ?)", (int(video), text))
                    available.add(video)
        if not available:
            raise ValueError("no usable Whisper transcripts")
        for query in queries:
            expression = _fts_query(query)
            rows = (
                db.execute(
                    "SELECT rowid FROM speech WHERE speech MATCH ? ORDER BY rank, rowid LIMIT ?",
                    (expression, limit),
                )
                if expression
                else ()
            )
            results[query] = [VideoMatch(f"{row[0]:05d}") for row in rows]
    return Rankings(available, results, empty_documents=len(seen) - len(available))


def _matrix(path: Path, fingerprint: str, dim: int) -> tuple[np.ndarray, list[int]]:
    metadata = json.loads(path.read_text(encoding="utf-8"))
    frames = metadata["frames"]
    video = path.stem
    if (
        metadata["batch_id"] != "vbs-v3c"
        or metadata["video_id"] != video
        or metadata["model_fingerprint"] != fingerprint
        or metadata["vector_dimension"] != dim
        or not frames
        or any(f["video_id"] != video or f["batch_id"] != "vbs-v3c" for f in frames)
    ):
        raise ValueError(f"incompatible VBS matrix metadata: {path.name}")
    times = [f["timestamp_ms"] for f in frames]
    if any(type(t) is not int or t < 0 for t in times) or any(
        a >= b for a, b in zip(times, times[1:])
    ):
        raise ValueError(f"invalid timeline: {path.name}")
    matrix = np.load(path.with_suffix(".npy"), allow_pickle=False).astype(np.float32)
    if matrix.shape != (len(frames), dim):
        raise ValueError(f"incompatible matrix shape: {path.name}")
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or (norms <= 0).any():
        raise ValueError(f"invalid vectors: {path.name}")
    return matrix / norms, times


def interleave_visual(first: Rankings, second: Rankings, limit: int) -> Rankings:
    """Merge disjoint visual panels by rank alone, with the first panel winning ties."""
    if first.available & second.available or not first.available or not second.available:
        raise ValueError("expected disjoint nonempty V3C panels")
    if first.decompositions != second.decompositions:
        raise ValueError("different query decisions across panels")

    def merge(left: dict, right: dict) -> dict:
        if left.keys() != right.keys():
            raise ValueError("different queries across panels")
        return {
            key: [
                match
                for pair in zip_longest(left[key], right[key])
                for match in pair
                if match is not None
            ][:limit]
            for key in left
        }

    return Rankings(
        first.available | second.available,
        merge(first.by_text, second.by_text),
        merge(first.ordered, second.ordered),
        timelines=first.timelines | second.timelines,
        decompositions=first.decompositions,
        pair_rankings=merge(first.pair_rankings, second.pair_rankings),
    )


def visual_rankings(
    folders: Sequence[Path],
    queries: Sequence[str],
    limit: int,
    encoder: SigLIP2Encoder | VisioneTextEncoder,
    *,
    decompositions: dict[str, Decomposition] | None = None,
    action_steps: Sequence[tuple[str, ...]] = (),
) -> Rankings:
    """Stream one compatible matrix at a time and retain each query's best K videos."""
    from src.retrieval.temporal_router import parse_english_steps
    from src.retrieval.trake_alignment import strict_monotonic_alignment

    paths: dict[str, Path] = {}
    for folder in folders:
        files = [p for p in folder.glob("*.json") if re.fullmatch(r"[0-9]{5}", p.stem)]
        if not files:
            raise ValueError(f"no V3C matrices in {folder}")
        for path in files:
            v3c_part_for_video_id(path.stem)
            if path.stem in paths:
                raise ValueError(f"duplicate V3C video: {path.stem}")
            paths[path.stem] = path

    steps = {}
    decompositions = decompositions or {}
    pairs = set()
    views = dict.fromkeys(queries)
    for phrases in action_steps:
        views.update(dict.fromkeys(phrases))
        pairs.update((phrases, phrases[::-1]))
    for text, plan in decompositions.items():
        if text not in views:
            raise ValueError("decomposition outside query set")
        if plan.mode != "single":
            views.update(dict.fromkeys(plan.parts))
        if plan.mode == "ordered":
            pairs.update((plan.parts, plan.parts[::-1]))
    texts = views.copy()
    for query in queries:
        pair = parse_english_steps(query)["steps"]
        if len(pair) == 2:
            steps[query] = tuple(pair)
            pairs.add(tuple(pair))
            texts.update(dict.fromkeys(pair))
    vectors = []
    starts = {}
    for text in texts:
        starts[text] = len(vectors)
        chunks, _ = encoder.encode_text_with_diagnostics(text)
        vectors.extend(chunks)
    text_matrix = np.stack(vectors)
    if not np.isfinite(text_matrix).all():
        raise ValueError("non-finite query vector")
    offsets = list(starts.values())
    positions = {text: i for i, text in enumerate(texts)}
    heaps: dict[tuple[str, str | tuple[str, ...]], list] = {}

    def keep(
        branch: str,
        query: str | tuple[str, ...],
        score: float,
        anchors: tuple[int, ...],
        alternatives: tuple[int, ...] = (),
    ) -> None:
        heap = heaps.setdefault((branch, query), [])
        entry = (float(score), -int(video), anchors, alternatives)
        if len(heap) < limit:
            heapq.heappush(heap, entry)
        else:
            heapq.heappushpop(heap, entry)

    timelines = {}
    for video, path in sorted(paths.items()):
        matrix, times = _matrix(path, encoder.fingerprint, text_matrix.shape[1])
        timelines[video] = np.asarray(times, dtype=np.int64)
        # Max over token chunks, then max over frames. Many shots still yield one vote.
        similarities = np.maximum.reduceat(text_matrix @ matrix.T, offsets, axis=0)
        for query in views:
            scores = similarities[positions[query]]
            best = scores.argmax()
            heap = heaps.get(("single", query), ())
            if len(heap) == limit and float(scores[best]) <= heap[0][0]:
                continue  # sorted video IDs make a later tie lose
            options = (-scores).argsort(kind="stable")[1:5]
            keep("single", query, scores[best], (times[best],), tuple(times[i] for i in options))
        for pair in pairs:
            aligned = strict_monotonic_alignment(
                similarities[[positions[s] for s in pair]],
                timestamps_ms=times,
                max_gap_ms=120_000,
                gap_penalty_per_second=0.001,
            )
            if aligned:
                indices, score = aligned
                keep("ordered", pair, score, tuple(times[i] for i in indices))

    def ranked(branch: str, query: str | tuple[str, ...]) -> list[VideoMatch]:
        return [
            VideoMatch(f"{-v:05d}", times, extra)
            for _, v, times, extra in sorted(heaps.get((branch, query), []), reverse=True)
        ]

    by_pair = {pair: ranked("ordered", pair) for pair in pairs}
    return Rankings(
        set(paths),
        {q: ranked("single", q) for q in views},
        {q: by_pair[pair] for q, pair in steps.items()},
        timelines=timelines,
        decompositions=decompositions,
        pair_rankings=by_pair,
    )
