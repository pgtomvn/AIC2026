"""Offline invariants for local captions produced alongside the fixed VBS frames."""

import sqlite3
from contextlib import closing

import pytest

from src.retrieval import frame_captions as index

BATCH = "vbs-v3c"
ENGINE = "local model v1.0 / prompt-03"
VIDEO = "00042"
SOURCE = "a" * 64
DIGEST = "b" * 64
ROWS = [
    (55, 1, 1900, "A fish swims."),
    (87, 2, 2600, "A fish swims."),
    (94, 3, 2700, "A sea turtle."),
]


@pytest.fixture
def path(tmp_path):
    return tmp_path / "t" / "captions.sqlite3"


def _write(path):
    with closing(index.open_writer(path, BATCH, ENGINE)) as db:
        assert index.append_video(db, VIDEO, SOURCE, DIGEST, ROWS)


@pytest.mark.parametrize(
    "batch,video",
    [
        (BATCH, VIDEO),
        ("vbs-mvk1", "NusaPenida_Jul2022_0100"),
        ("vbs-mvk2", "BigIsland1_Jan2023_0001"),
        ("vbs-lhe", "LHE01"),
    ],
)
def test_frame_identity_coverage_and_snapshot(path, batch, video):
    with closing(index.open_writer(path, batch, ENGINE)) as db:
        assert index.coverage(path, batch) == dict(videos=0, frames=0, distinct=0, engine=ENGINE)
        assert not index.search_phrases(path, batch, ("fish",))
        assert index.append_video(db, video, SOURCE, DIGEST, ROWS)
        assert tuple(db.execute("SELECT video_id,digest,frames FROM videos").fetchone()) == (
            video,
            DIGEST,
            3,
        )
        assert index.coverage(path, batch) == dict(videos=1, frames=3, distinct=2, engine=ENGINE)
    data = path.read_bytes()
    with closing(index.open_writer(path, batch, ENGINE)) as db:
        assert not index.append_video(db, video, SOURCE, DIGEST, ROWS)
    hits = index.search_phrases(path, batch, ("a FISH", "swims"))
    assert [h["keyframe_ordinal"] for h in hits] == [1, 2]
    assert hits[0] == dict(
        batch_id=batch,
        video_id=video,
        source_sha256=SOURCE,
        source_frame_idx=55,
        keyframe_ordinal=1,
        timestamp_ms=1900,
        text="A fish swims.",
        score=1.0,
    )
    assert hits[:1] == index.search_phrases(path, batch, ("fish",), limit=1)
    assert path.read_bytes() == data and list(path.parent.iterdir()) == [path]


def test_common_caption_is_bounded_before_fanout_and_video_diverse(path, monkeypatch):
    common = "The blue sea."
    with closing(index.open_writer(path, BATCH, ENGINE)) as db:
        index.append_video(
            db, "00001", SOURCE, DIGEST, [(i, i + 1, 100 * i, common) for i in range(3000)]
        )
        for i in range(2, 6):
            index.append_video(
                db, f"{i:05}", SOURCE, DIGEST, [(0, 1, 0, common), (1, 2, 10, f"The blue sea {i}")]
            )
    assert index.coverage(path, BATCH)["distinct"] == 5
    real = index.phrase_matcher
    checked = []

    def counting(phrases):
        def match(text):
            checked.append(text)
            return real(phrases)(text)

        return match

    monkeypatch.setattr(index, "phrase_matcher", counting)
    first = index.search_phrases(path, BATCH, ("blue sea",), limit=4)
    assert [h["video_id"] for h in first] == ["00001", "00002", "00003", "00004"]
    assert checked.count(common) == 1
    assert all("The blue sea " not in text for text in checked)
    hits = index.search_phrases(path, BATCH, ("blue sea",), limit=10)
    assert first == hits[:4]
    assert [(int(h["video_id"]), h["keyframe_ordinal"]) for h in hits] == [
        (i, k) for k in (1, 2) for i in range(1, 6)
    ]
    assert index.search_phrases(path, BATCH, ("blue sea 5",), limit=1)[0]["video_id"] == "00005"


def test_match_original_before_limit_and_ignore_fts_operators(path):
    captions = ["A diver can't turn.", "The diver can turn.", "A café.", "A red, red fish.", "OR"]
    rows = [(i, i + 1, i, text) for i, text in enumerate(captions)]
    with closing(index.open_writer(path, BATCH, ENGINE)) as db:
        index.append_video(db, VIDEO, SOURCE, DIGEST, rows)

    def lookup(*phrases):
        return [x["text"] for x in index.search_phrases(path, BATCH, phrases, limit=1)]

    assert lookup("can") == [captions[1]]
    assert lookup("CAN’T TURN") == [captions[0]]
    assert lookup("the diver", "turn") == [captions[1]]
    assert lookup("red red fish") == [captions[3]]
    assert lookup("OR") == ["OR"]
    assert not lookup("red red red")
    assert not lookup("caf")
    assert not lookup("a diver", "fish")
    assert not lookup("fish red")
    assert not lookup("a red fish")
    assert not lookup('" OR 1=1; DROP TABLE captions --')
    assert not lookup("*")
    assert not lookup()
    assert not lookup("a", "red", "the", "blue", "five")
    assert lookup("fish") == [captions[3]]


def test_fail_closed_on_wrong_scope_version_path_or_engine(path):
    with pytest.raises((OSError, sqlite3.Error, ValueError)):
        index.coverage(path, BATCH)
    assert not path.parent.exists()
    with pytest.raises(ValueError):
        index.open_writer(path, "aic25-b1-reference", ENGINE)
    assert not path.parent.exists()
    _write(path)
    before = path.read_bytes()
    with pytest.raises(ValueError):
        index.open_writer(path, BATCH, "new prompt")
    with pytest.raises(ValueError):
        index.coverage(path, "vbs-mvk2")
    with pytest.raises(ValueError):
        index.search_phrases(path, "vbs-lhe", ("fish",))
    with pytest.raises(ValueError):
        index.search_phrases(path, BATCH, ("fish",), limit=True)
    assert path.read_bytes() == before
    with closing(sqlite3.connect(path)) as db:
        db.execute("UPDATE header SET version='invalid'")
        db.commit()
    with pytest.raises(ValueError):
        index.coverage(path, BATCH)
    with pytest.raises(ValueError):
        index.open_writer(path, BATCH, ENGINE)


def test_atomic_failure_rolls_back_sentences_counts_and_fts(path):
    _write(path)
    with closing(index.open_writer(path, BATCH, ENGINE)) as db:
        db.execute("""CREATE TEMP TRIGGER guard BEFORE INSERT ON frames WHEN NEW.keyframe_ordinal=2
                      BEGIN SELECT RAISE(ABORT, 'interrupted'); END""")
        rows = [(0, 1, 0, "A goldfish."), (1, 2, 9, "The shark.")]
        with pytest.raises(sqlite3.IntegrityError):
            index.append_video(db, "00043", SOURCE, DIGEST, rows)
        assert index.coverage(path, BATCH) == dict(videos=1, frames=3, distinct=2, engine=ENGINE)
        assert db.execute("SELECT count(*) FROM captions").fetchone()[0] == 2
        assert not index.search_phrases(path, BATCH, ("goldfish",))
        db.execute("DROP TRIGGER guard")
        assert index.append_video(db, "00043", SOURCE, DIGEST, rows)
    assert len(index.search_phrases(path, BATCH, ("goldfish",))) == 1


def test_conflicting_video_not_skipped_or_replaced(path):
    _write(path)
    before = path.read_bytes()
    with closing(index.open_writer(path, BATCH, ENGINE)) as db:
        for source, digest, rows in [
            (DIGEST, DIGEST, ROWS),
            (SOURCE, SOURCE, ROWS),
            (SOURCE, DIGEST, ROWS[:1]),
            (SOURCE, DIGEST, [ROWS[0], (87, 2, 2600, "Sea."), ROWS[2]]),
            (SOURCE, DIGEST, [ROWS[0], (88, 2, 2600, ROWS[1][3]), ROWS[2]]),
        ]:
            with pytest.raises(ValueError, match="Conflicting"):
                index.append_video(db, VIDEO, source, digest, rows)
    assert path.read_bytes() == before


@pytest.mark.parametrize(
    "rows",
    [
        [],
        [(0, 1, 0, "  ")],
        [(0, 1, 0, "\0bad")],
        [(0, 1, 0, "x" * 1025)],
        [(True, 1, 0, "bird")],
        [(0, 0, 0, "fox")],
        [(0, 1, -1, "bird")],
        [(0, 1, 2**63, "fox")],
        [(0, 2, 3, "fox")],
        [(1, 1, 2, "fox"), (1, 2, 3, "fox")],
        [(1, 1, 2, "fox"), (2, 2, 1, "fox")],
    ],
)
def test_malformed_rows_and_identifiers(path, rows):
    with closing(index.open_writer(path, BATCH, ENGINE)) as db:
        with pytest.raises(ValueError):
            index.append_video(db, VIDEO, SOURCE, DIGEST, rows)
        with pytest.raises(ValueError):
            index.append_video(db, "LHE01", SOURCE, DIGEST, ROWS)
        with pytest.raises(ValueError):
            index.append_video(db, VIDEO, SOURCE, "fake", ROWS)
        assert index.coverage(path, BATCH)["frames"] == 0
