"""Private KIS deck checks using synthetic transcripts, WebP and local SQLite."""

import hashlib
import json
import sqlite3
from contextlib import closing
from dataclasses import replace

import pytest
from PIL import Image

from scripts.build_kis_practice import _clue, _read_only, build, save
from src.evaluation.vbs_archive import ReplayTask

BATCH = "vbs-v3c"
PREFIX = "qdrant-vectors-v3:test:"
FIRST = ReplayTask(
    2025,
    "first",
    "KIST",
    True,
    ((0, " A person  crossing a street. "), (60000, "A later clue.")),
    frozenset({"00006"}),
    (100, 200),
)
SECOND = ReplayTask(
    2026, "second", "KIST", False, ((0, "A bird flying."),), frozenset({"01400"}), (0, 86400000)
)


@pytest.fixture
def stores(tmp_path):
    jobs = sqlite3.connect(":memory:")
    frames = sqlite3.connect(":memory:")
    jobs.executescript("""
        CREATE TABLE videos (batch_id, video_id, active);
        CREATE TABLE stages (batch_id, video_id, stage_name, state, fingerprint);
    """)
    frames.execute("""CREATE TABLE canonical_frames (
        batch_id,video_id,index_ready,source_frame_idx,timestamp_ms,image_uri,artifact_fingerprint
    )""")
    for video, ms in [("00006", 200), ("01400", 0)]:
        path = tmp_path / "v3c" / "keyframes" / video / "img.webp"
        path.parent.mkdir(parents=True)
        Image.new("RGB", (4, 6), "blue").save(path)
        jobs.execute("INSERT INTO videos VALUES (?,?,1)", (BATCH, video))
        for stage, fp in [("vbs_frames", "images"), ("qdrant_vectors", PREFIX + "checked")]:
            jobs.execute(
                "INSERT INTO stages VALUES (?, ?, ?, 'completed', ?)", (BATCH, video, stage, fp)
            )
        frames.execute(
            "INSERT INTO canonical_frames VALUES (?, ?, 1, 42, ?, ?, 'images')",
            (BATCH, video, ms, str(path)),
        )
    try:
        yield tmp_path, jobs, frames, PREFIX
    finally:
        frames.close()
        jobs.close()


def test_closed_intervals_no_late_hint_and_disjoint_subsets(stores):
    root = stores[0]
    copy = replace(FIRST, name="reused", played=False)
    deck, report = build([copy, SECOND, FIRST, replace(FIRST, kind="QA")], *stores)
    assert deck == build([FIRST, SECOND, copy], *stores)[0]
    full = deck["kis-practice"]
    assert set(full) == {"version", "tasks"} and full["version"] == 1
    a, b = (deck["kis-practice-" + k]["tasks"] for k in ("a", "b"))
    assert len(a) == len(b) == 1 and full["tasks"] == a + b and a[0]["id"] != b[0]["id"]
    assert set(a[0]) == {"id", "query", "batch_id", "video_id", "start_ms", "end_ms"}
    assert a[0]["query"] == "A person crossing a street."
    assert a[0]["video_id"] == "00006" and a[0]["batch_id"] == BATCH
    assert b[0]["end_ms"] == 86400000 and b[0]["start_ms"] == 0
    assert report["counts"] == {"duplicate_video": 1}
    selected = report["selected"][a[0]["id"]]
    assert selected["source"] == "2025/first" and selected["timestamp_ms"] == 200
    assert (
        selected["image_sha256"]
        == hashlib.sha256((root / "v3c/keyframes/00006/img.webp").read_bytes()).hexdigest()
    )


@pytest.mark.parametrize(
    "damage",
    [
        "wrong_service",
        "inactive",
        "unfinished",
        "missing_frames",
        "wrong_batch",
        "not_ready",
        "early",
        "late",
        "stale",
        "outside",
        "corrupt",
    ],
)
def test_only_real_verified_current_frames(stores, damage):
    root, jobs, frames, _ = stores
    path = root / "v3c/keyframes/00006/img.webp"
    if damage == "wrong_service":
        jobs.execute("UPDATE stages SET fingerprint='other' WHERE stage_name='qdrant_vectors'")
    elif damage == "inactive":
        jobs.execute("UPDATE videos SET active=0")
    elif damage == "unfinished":
        jobs.execute("UPDATE stages SET state='running' WHERE stage_name='qdrant_vectors'")
    elif damage == "missing_frames":
        jobs.execute("DELETE FROM stages WHERE stage_name='vbs_frames'")
    elif damage == "wrong_batch":
        frames.execute("UPDATE canonical_frames SET batch_id='vbs-v3c-test'")
    elif damage == "not_ready":
        frames.execute("UPDATE canonical_frames SET index_ready=0")
    elif damage in ("early", "late"):
        frames.execute(
            "UPDATE canonical_frames SET timestamp_ms=?", (99 if damage == "early" else 201,)
        )
    elif damage == "stale":
        frames.execute("UPDATE canonical_frames SET artifact_fingerprint='stale'")
    elif damage == "outside":
        frames.execute(
            "UPDATE canonical_frames SET image_uri=?", (str(path.parent.parent / "01400/img.webp"),)
        )
    else:
        path.write_bytes(b"damaged")
    deck, report = build([FIRST], *stores)
    assert not deck and len(report["omitted"]) == 1


def test_recover_using_another_frame_in_the_same_interval(stores):
    root, jobs, frames, _ = stores
    path = root / "v3c/keyframes/00006/missing.webp"
    frames.execute(
        "INSERT INTO canonical_frames VALUES (?, ?, 1, 20, 100, ?, 'images')",
        (BATCH, "00006", str(path)),
    )
    _, report = build([FIRST], *stores)
    (proof,) = report["selected"].values()
    assert proof["frame_idx"] == 42


@pytest.mark.parametrize(
    "change",
    [
        dict(targets=frozenset(["00006", "00007"])),
        dict(targets=frozenset(["6"])),
        dict(kind="KISC"),
        dict(interval_ms=None),
        dict(interval_ms=(0, 86400001)),
        dict(interval_ms=(0, True)),
        dict(interval_ms=(0, 2.0)),
        dict(interval_ms=(51, 50)),
        dict(hints=((0, "One"), (0, "Two"))),
        dict(hints=((60000, "Too late"),)),
    ],
)
def test_reject_ambiguous_or_out_of_contract_data(change):
    with pytest.raises(ValueError):
        _clue(replace(FIRST, **change))


@pytest.mark.parametrize(
    "prompt",
    [
        "Video 00006",
        "Ｖｉｄｅｏ ００００６",
        "Find 01:30",
        "clip.mp4",
        "vbs-v3c",
        "Frame ID 42",
        "Frame #123",
        "Ends at 800 ms",
        "A path https://example.org",
        "<img src=x>",
        "A\u200bB",
        " ",
    ],
)
def test_exclude_answer_leaks_and_markup(prompt):
    with pytest.raises(ValueError):
        _clue(replace(FIRST, hints=((0, prompt),)))


def test_reject_conflicting_hint_even_if_second_target_missing(stores):
    conflict = replace(
        FIRST,
        name="other",
        targets=frozenset(["00007"]),
        hints=((0, "A PERSON crossing a street!"),),
    )
    decks, report = build([FIRST, conflict], *stores)
    assert not decks and report["counts"] == {"ambiguous_query": 2}


def test_no_ambiguous_provenance_or_output_escape(stores):
    with pytest.raises(ValueError, match="source key"):
        build([FIRST, FIRST], *stores)
    with pytest.raises(ValueError, match="local output"):
        save(stores[0] / "private", {"../unrelated": {}})
    assert not (stores[0] / "unrelated.json").exists()


def test_read_only_open_and_repeatable_publication(stores):
    root = stores[0]
    db = root / "example.sqlite3"
    with pytest.raises(ValueError):
        _read_only(db)
    assert not db.exists()
    with closing(sqlite3.connect(db)) as conn:
        conn.execute("CREATE TABLE t (x)")
    with closing(_read_only(db)) as conn:
        assert conn.execute("PRAGMA query_only").fetchone() == (1,)
        with pytest.raises(sqlite3.OperationalError):
            conn.execute("INSERT INTO t VALUES (5)")
    decks, _ = build([FIRST, SECOND], *stores)
    out = root / "private"
    save(out, decks)
    full = out / "kis-practice.json"
    stamp = full.stat().st_mtime_ns
    save(out, decks)
    assert full.stat().st_mtime_ns == stamp
    assert json.loads(full.read_bytes()) == decks["kis-practice"]
    with pytest.raises(ValueError):
        save(out, {"new": {}, "kis-practice": {}})
    assert not (out / "new.json").exists()
