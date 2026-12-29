"""Check an ordered pair of spoken phrases against the local V3C ASR snapshot."""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.evaluation.vbs_temporal_graph import build_speech_graph, estimated_term_ms
from src.graph.topic_graph import AsrSegment
from src.ingest.vbs_state import vbs_state_config
from src.utils.io_helpers import load_config


def review(
    database: Path, first: str, then: str, *, max_span_ms: int = 30_000, limit: int = 5
) -> dict:
    """Only return sufficiently supported speech pairs. Never assign frame IDs."""
    if type(limit) is not int or not 1 <= limit <= 100:
        raise ValueError("limit must be between 1 and 100")
    conn = sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)
    try:
        rows = conn.execute(
            "SELECT video_id, start_ms, end_ms, text_nfc FROM canonical_text_segments "
            "WHERE batch_id='vbs-v3c' AND kind='asr' AND index_ready=1 "
            "ORDER BY video_id, start_ms, end_ms, segment_id"
        )
        graph = build_speech_graph((AsrSegment(*row) for row in rows), {})
    finally:
        conn.close()
    if not graph.vertices:
        raise ValueError("No indexed V3C ASR segments available")
    matches = graph.speech_pairs(first, then, max_span_ms=max_span_ms)
    results = []
    for m in matches[:limit]:
        steps = []
        for i, center in zip(m.segments, m.candidate.times_ms, strict=True):
            cue = graph.vertices[i]
            steps.append(
                dict(start_ms=cue.start_ms, end_ms=cue.end_ms, midpoint_ms=center, text=cue.text)
            )
        a, b = (
            estimated_term_ms(graph.vertices[i], phrase)
            for i, phrase in zip(m.segments, (first, then), strict=True)
        )
        estimate = None
        if a is not None and b is not None and 0 < b - a <= max_span_ms:
            estimate = [a, b]
        results.append(
            dict(
                video_id=m.candidate.video_id,
                support=m.support,
                steps=steps,
                estimated_term_times_ms=estimate,
            )
        )
    return dict(
        review_only=True,
        clock="asr_midpoints",
        max_span_ms=max_span_ms,
        matches=len(matches),
        results=results,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--first", required=True)
    parser.add_argument("--then", required=True)
    parser.add_argument("--max-span-ms", type=int, default=30_000)
    parser.add_argument("--limit", type=int, default=5)
    parser.add_argument("--database", type=Path, help="Override the local artifact database")
    args = parser.parse_args()
    try:
        data = review(
            args.database or Path(vbs_state_config(load_config(), "vbs-v3c")["data"]["artifact_db"]),
            args.first,
            args.then,
            max_span_ms=args.max_span_ms,
            limit=args.limit,
        )
    except (sqlite3.Error, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(data, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
