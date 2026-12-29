"""Nearest-frame lookup must preserve all metadata and the legacy tie order."""

from __future__ import annotations

import random
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from src.contracts import FrameRecord
from src.ingest.artifacts import ArtifactRepository


def _frame(video: str, idx: int, ms: int, batch: str = "vbs-v3c") -> FrameRecord:
    return FrameRecord(
        batch_id=batch,
        video_id=video,
        keyframe_ordinal=idx + 1,
        source_frame_idx=idx,
        pts=ms,
        time_base="1/1000",
        timestamp_ms=ms,
        fps_num=25,
        fps_den=1,
        shot_id=f"shot-{idx}",
        sampling_reasons=("reference",),
        image_uri=f"frames://{batch}/{video}/{idx}.webp",
        video_uri=f"videos://{batch}/{video}.mp4",
        source_sha256="b" * 64,
        extractor_version="nearest-test-v1",
    )


@pytest.fixture
def repo(tmp_path: Path) -> ArtifactRepository:
    store = ArtifactRepository(tmp_path / "nearest.sqlite3")
    store.initialize()
    store.upsert_frames(
        [
            _frame("a", 4, 300),
            _frame("a", 3, 300),
            _frame("a", 2, 100),
            _frame("b", 1, 200),
            _frame("a", 1, 200, batch="vbs-mvk1"),
        ]
    )
    store.upsert_frames([_frame("a", 1, 100)], index_ready=False)
    return store


@pytest.mark.parametrize("legacy_syntax", [False, True])
def test_both_boundaries_duplicate_times_and_missing_rows(
    repo: ArtifactRepository, monkeypatch: pytest.MonkeyPatch, legacy_syntax: bool
) -> None:
    if legacy_syntax:
        monkeypatch.setattr(sqlite3, "sqlite_version_info", (3, 34, 0))
    anchors = [
        ("b", 0),
        ("a", 200),
        ("absent", 100),
        ("a", 201),
        ("a", 199),
        ("a", 100),
        ("a", 300),
        ("a", 0),
        ("a", 200),
        ("a", 2**63 - 1),
    ]
    result = repo.nearest_frames("vbs-v3c", anchors)
    assert list(result) == list(dict.fromkeys(key for key in anchors if key[0] != "absent"))
    assert list(result.values()) == [
        _frame("b", 1, 200),
        _frame("a", 1, 100),
        _frame("a", 3, 300),
        _frame("a", 1, 100),
        _frame("a", 1, 100),
        _frame("a", 3, 300),
        _frame("a", 1, 100),
        _frame("a", 3, 300),
    ]
    for video, ms in anchors:
        assert repo.nearest_frame("vbs-v3c", video, ms) == result.get((video, ms))
    assert repo.nearest_frames("vbs-v3c", [("a", 200)] * 101) == {("a", 200): _frame("a", 1, 100)}
    assert repo.nearest_frame("vbs-mvk1", "a", 200) == _frame("a", 1, 200, "vbs-mvk1")
    repo.upsert_frames([_frame("a", 5, 200), _frame("absent", 1, 100)])
    assert repo.nearest_frame("vbs-v3c", "a", 200) == _frame("a", 5, 200)
    assert repo.nearest_frame("vbs-v3c", "absent", 100) == _frame("absent", 1, 100)


def test_one_statement_for_100_anchors_matches_full_ordering(
    repo: ArtifactRepository,
) -> None:
    randomizer = random.Random(38)
    video = "long'video"
    stamps = sorted(randomizer.randrange(0, 1500) * 10 for _ in range(1024))
    repo.upsert_frames([_frame(video, i, ms) for i, ms in enumerate(stamps)])
    anchors = [(video, ms) for ms in randomizer.sample(range(16_000), 100)]
    with closing(repo._connection()) as connection:
        expected = {}
        for key in anchors:
            row = connection.execute(
                """
                SELECT * FROM canonical_frames WHERE batch_id = ? AND video_id = ?
                ORDER BY ABS(timestamp_ms - ?), timestamp_ms, source_frame_idx LIMIT 1
                """,
                ("vbs-v3c", *key),
            ).fetchone()
            expected[key] = repo._frame_from_row(row)

    statements: list[str] = []
    repo.read_connection().set_trace_callback(statements.append)
    assert repo.nearest_frames("vbs-v3c", anchors + anchors) == expected
    assert len(statements) == 1
