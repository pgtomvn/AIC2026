"""Offline phrase and temporal checks. Never connect to a running search service."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from types import SimpleNamespace

import pytest

from src.retrieval.spoken_phrase import (
    SpokenUnavailable,
    contains_phrases,
    match_spoken,
    phrase_matcher,
    search_spoken,
)

BATCH = "vbs-v3c"
PHRASE = ("open mic night",)


class Store:
    def __init__(self):
        self.hits = []
        self.calls = []
        self.available = True

    def search(self, query, *, top_k, filters):
        self.calls.append((query, top_k, filters))
        return self.hits

    def is_available(self, filters):
        assert filters == "batch_id = 'vbs-v3c'"
        return self.available


@pytest.fixture
def app(tmp_path):
    path = tmp_path / "artifacts.sqlite3"
    with closing(sqlite3.connect(path)) as db:
        db.executescript("""
            CREATE TABLE canonical_frames(
                batch_id TEXT, video_id TEXT,source_frame_idx INTEGER,keyframe_ordinal INTEGER,
                timestamp_ms INTEGER,shot_id TEXT,index_ready INTEGER,
                PRIMARY KEY(batch_id,video_id,source_frame_idx));
            CREATE TABLE canonical_text_segments(
                batch_id TEXT, video_id TEXT,segment_id TEXT,kind TEXT,text_nfc TEXT,
                start_ms INTEGER,end_ms INTEGER,index_ready INTEGER,
                PRIMARY KEY(batch_id,video_id,segment_id));
            INSERT INTO canonical_frames VALUES
                ('vbs-v3c','17677',0,1,1000,'A',1),
                ('vbs-v3c','17677',1,2,1400,'B',0),
                ('vbs-v3c','17677',2,3,1800,'C',1),
                ('vbs-v3c','17677',3,4,1800,'D',1),
                ('vbs-v3c','17677',4,5,1801,'E',1),
                ('vbs-v3c','17677',5,6,999,'F',1),
                ('vbs-v3c','17678',0,1,1000,'G',1),
                ('other','17677',8,1,1400,'H',1);
            INSERT INTO canonical_text_segments VALUES
                ('vbs-v3c','17677','a','asr','OPEN, mic-night tonight!',1000,1800,1),
                ('vbs-v3c','17677','b','asr','Another open mic night.',1500,2100,1),
                ('vbs-v3c','17677','c','asr','Open mic night',2801,2850,1),
                ('vbs-v3c','17677','d','asr','Open mic night',2802,2850,1),
                ('vbs-v3c','17677','e','asr','Not ready',1000,1800,0),
                ('vbs-v3c','17677','f','ocr','Text only',1000,1800,1),
                ('vbs-v3c','17677','g','asr','Hello there',1100,1500,1),
                ('vbs-v3c','17678','a','asr','Different clip',1000,1800,1),
                ('other','17677','a','asr','Foreign batch',1000,1800,1);
        """)
    store = Store()
    ctx = SimpleNamespace(
        pipeline=SimpleNamespace(lexical_channels=[SimpleNamespace(name="asr", store=store)]),
        artifact_repository=SimpleNamespace(path=path),
        validate_batch_filters=lambda requested: requested,
    )
    return ctx, store


def _hit(segment="a", text="OPEN, mic-night tonight!", start=1000, end=1800, **overrides):
    payload = dict(
        batch_id=BATCH,
        video_id="17677",
        segment_id=segment,
        kind="asr",
        start_ms=start,
        end_ms=end,
        text_nfc=text,
        source_frame_idx=None,
    )
    return {"payload": {**payload, **overrides}}


def _frame(source=0, ms=1000, **extra):
    return {
        **dict(
            batch_id=BATCH,
            video_id="17677",
            source_frame_idx=source,
            timestamp_ms=ms,
            text="NIGHT",
            score=0.65,
        ),
        **extra,
    }


@pytest.mark.parametrize(
    ("text", "phrases", "expected"),
    [
        ("An OPEN—MIC, night!  Tonight.", PHRASE, True),
        ("Tonight, we invite you to an open mic night.", (*PHRASE, "tonight"), True),
        ("They can’t go", ("can't go",), True),
        ("They can’t go", ("can",), False),
        ("Cafe\u0301", ("caf",), False),
        ("Open mic nightly", PHRASE, False),
        ("Open new mic night", PHRASE, False),
        ("Mic open night", PHRASE, False),
        ("Open micc night", PHRASE, False),
        ("Open mic night", (*PHRASE, "you"), False),
        ("Open mic night", (), False),
        ("Open mic night", ("",), False),
        ("Open mic night", ("open", "***"), False),
        ("Open mic night", ("night", "open", "mic", "open", "night"), False),
        ("Open mic night", ("night!" * 110,), False),
    ],
)
def test_exact_tokens(text, phrases, expected):
    assert contains_phrases(text, phrases) is expected
    assert phrase_matcher(phrases)(text) is expected


def test_request_scoped_sqlite_callback():
    with closing(sqlite3.connect(":memory:")) as db:
        db.create_function("matches", 1, phrase_matcher(("open mic", "night")))
        assert db.execute(
            "SELECT matches(?),matches(?),matches(NULL)",
            ("night, open-mic!", "open new mic night"),
        ).fetchone() == (1, 0, 0)
        db.create_function("matches", 1, phrase_matcher(("other",)))
        assert db.execute("SELECT matches('open mic night'),matches('other')").fetchone() == (0, 1)


def test_rank_dedupe_ready_ties_and_time_limit(app):
    context, store = app
    another = _hit("b", "Another open mic night.", 1500, 2100)
    store.hits = [
        _hit("d", "Open mic night", 2802, 2850),
        another,
        another,
        _hit(),
        _hit("c", "Open mic night", 2801, 2850),
    ]
    before = context.artifact_repository.path.read_bytes()
    result = search_spoken(context, PHRASE)
    assert store.calls == [('"open mic night"', 100, "batch_id = 'vbs-v3c'")]
    assert [(r["segment_id"], r["source_frame_idx"]) for r in result] == [
        ("b", 2),
        ("a", 0),
        ("c", 4),
    ]
    assert result[1] == dict(
        batch_id=BATCH,
        video_id="17677",
        source_frame_idx=0,
        keyframe_ordinal=1,
        timestamp_ms=1000,
        shot_id="A",
        segment_id="a",
        text="OPEN, mic-night tonight!",
        start_ms=1000,
        end_ms=1800,
    )
    assert search_spoken(context, PHRASE, limit=1) == result[:1]
    assert context.artifact_repository.path.read_bytes() == before


def test_never_trust_fuzzy_partial_stale_or_out_of_scope_hits(app):
    context, store = app
    store.hits = [
        _hit(text="Open micc night"),
        _hit(text="Open mic"),
        _hit(text="night mic open"),
        _hit(batch_id="other"),
        _hit(kind="ocr"),
        _hit(video_id="17678"),
        _hit(segment="missing"),
        _hit(segment="e", text="Open mic night"),
        _hit(start=999),
        _hit(segment="b", text="Open mic night", start=1500, end=2100),
    ]
    assert search_spoken(context, PHRASE) == []
    assert len(store.calls) == 1
    store.hits = [_hit("e", "Not ready")]
    assert search_spoken(context, ("not ready",)) == []
    store.hits = [_hit("f", "Text only")]
    assert search_spoken(context, ("text only",)) == []
    store.hits = [_hit(), _hit("g", "Hello there", 1100, 1500)]
    assert search_spoken(context, ("hello", "mic night")) == []
    assert store.calls[-1][0] == "hello mic night"


def test_missing_or_bad_service_and_catalog(app):
    context, store = app
    assert search_spoken(context, PHRASE) == []
    store.available = False
    with pytest.raises(SpokenUnavailable):
        search_spoken(context, PHRASE)
    store.hits = [_hit(start=True)]
    with pytest.raises(SpokenUnavailable):
        search_spoken(context, PHRASE)

    def bad_service(*args, **kwargs):
        raise RuntimeError("private URL or token")

    store.search = bad_service
    with pytest.raises(SpokenUnavailable) as error:
        search_spoken(context, PHRASE)
    assert "private" not in str(error.value)
    context.pipeline.lexical_channels = []
    with pytest.raises(SpokenUnavailable):
        search_spoken(context, PHRASE)
    context.artifact_repository.path = context.artifact_repository.path.with_name("missing.sqlite3")
    with pytest.raises(SpokenUnavailable):
        match_spoken(context, [_frame()], PHRASE)
    assert not context.artifact_repository.path.exists()


def test_ocr_intersection_exact_timestamp_multiple_cues_no_service(app):
    context, store = app
    context.pipeline = None
    first = _frame(2, 1800, tag="unchanged")
    second = _frame()
    incoming = [
        first,
        _frame(1, 1400),
        _frame(5, 999),
        _frame(2, 1799),
        _frame(8, 1400),
        _frame(batch_id="other"),
        _frame(video_id="17678"),
        _frame(source=False),
        second,
    ]
    assert match_spoken(context, incoming, PHRASE) == [
        {**first, "speech": dict(text="Another open mic night.", start_ms=1500, end_ms=2100)},
        {**second, "speech": dict(text="OPEN, mic-night tonight!", start_ms=1000, end_ms=1800)},
    ]
    assert "speech" not in first and "speech" not in second
    assert match_spoken(context, [first], (*PHRASE, "tonight"))[0]["speech"]["end_ms"] == 1800
    assert match_spoken(context, [first], ("tonight", "another")) == []
    assert match_spoken(context, [first], ("not ready",)) == []
    assert match_spoken(context, [first], ("text only",)) == []
    assert match_spoken(context, [first], ("open micc night",)) == []
    assert store.calls == []


def test_scope_and_bounds_before_lookup(app):
    context, store = app
    with pytest.raises(ValueError):
        search_spoken(context, PHRASE, limit=101)
    with pytest.raises(ValueError):
        match_spoken(context, [_frame()] * 101, PHRASE)
    assert search_spoken(context, ("***",)) == []
    assert match_spoken(context, [_frame()], ()) == []
    context.validate_batch_filters = lambda unused: ("vbs-mvk1",)
    with pytest.raises(SpokenUnavailable):
        search_spoken(context, PHRASE)
    with pytest.raises(SpokenUnavailable):
        match_spoken(context, [_frame()], PHRASE)
    assert not store.calls
