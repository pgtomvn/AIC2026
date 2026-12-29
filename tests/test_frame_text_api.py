"""Offline frame-text route checks. Use only test files and an in-memory ASGI client."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from fastapi import APIRouter, FastAPI
from fastapi.testclient import TestClient

from src import frame_text_api as api
from src.api import _public_hits, _runtime_batch_filters
from src.contracts import FrameRecord
from src.ingest.artifacts import ArtifactRepository, ArtifactRepositoryError

_ROUTE = "/v1/search/frame-text"
_MVK = "vbs-mvk1"
_V3C = "vbs-v3c"
_VIDEO = "Cove_Jan2012_0001"
_QUERY = {"query": "sea turtle", "source": "caption"}


def _frame(i: int, *, batch: str = _MVK) -> FrameRecord:
    vid = _VIDEO if batch == _MVK else "00006"
    ms = 500 + i * 1000
    return FrameRecord(
        batch_id=batch,
        video_id=vid,
        source_frame_idx=i * 25 + 12,
        keyframe_ordinal=i + 1,
        timestamp_ms=ms,
        pts=ms,
        time_base="1/1000",
        fps_num=25,
        fps_den=1,
        shot_id=f"shot-{i}",
        image_uri=f"frames://{vid}/{i}.jpg",
        video_uri=f"reference://{batch}/{vid}",
        source_sha256="a" * 64,
        extractor_version="test:v1",
        sampling_reasons=("scene",),
    )


def _key(frame: FrameRecord) -> tuple[str, int]:
    return frame.video_id, frame.source_frame_idx


def _match(frame: FrameRecord, **changes) -> dict:
    result = dict(
        video_id=frame.video_id,
        source_frame_idx=frame.source_frame_idx,
        keyframe_ordinal=frame.keyframe_ordinal,
        timestamp_ms=frame.timestamp_ms,
        text="A sea turtle",
        score=0.81,
    )
    if frame.batch_id == _MVK:
        result.update(batch_id=frame.batch_id, source_sha256=frame.source_sha256)
    return {**result, **changes}


@pytest.fixture
def route(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "_ROOT", tmp_path)
    repo = Mock(spec=ArtifactRepository)
    ctx = SimpleNamespace(
        artifact_repository=repo,
        validate_batch_filters=Mock(side_effect=lambda ids: ids or (_MVK, _V3C)),
    )
    sources = {}
    for source, name, module in (
        ("caption", "mvk1.sqlite3", api.mvk_captions),
        ("ocr", "v3c.sqlite3", api.v3c_ocr),
    ):
        path = tmp_path / name
        path.touch()
        info = Mock(return_value={"videos": 3, "frames": 11})
        find = Mock(return_value=[])
        monkeypatch.setattr(module, "coverage", info)
        monkeypatch.setattr(module, "search", find)
        sources[source] = SimpleNamespace(path=path, info=info, find=find)
    app = FastAPI()
    router = APIRouter()
    api.install_frame_text_route(
        router, ctx, validate_batches=_runtime_batch_filters, public_hits=_public_hits
    )
    app.include_router(router)
    for source in sources.values():
        source.find.assert_not_called()
        source.info.assert_not_called()
    with TestClient(app) as client:
        yield SimpleNamespace(http=client, ctx=ctx, repo=repo, **sources)


@pytest.mark.parametrize("source,batch,other", [("caption", _MVK, "ocr"), ("ocr", _V3C, "caption")])
def test_route_selects_one_source_and_uses_canonical_ids(route, source, batch, other):
    backend = getattr(route, source)
    frame = _frame(2, batch=batch)
    backend.find.return_value = [_match(frame, text="x" * 1700)]
    route.repo.get_frames.return_value = {_key(frame): frame}
    payload = dict(
        query_id="issue-40", source=source, query="  sea turtle  ", batch_filters=[batch], top_k=4
    )
    response = route.http.post(_ROUTE, json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["query_id"] == "issue-40"
    assert (
        data["frame_text"].items()
        >= {"source": source, "batch_id": batch, "videos": 3, "frames": 11, "skipped": 0}.items()
    )
    (hit,) = data["hits"]
    assert hit["frame_text"] == "x" * 1024
    assert (
        hit["thumbnail_uri"]
        == f"/v1/frames/{batch}/{frame.video_id}/{frame.source_frame_idx}/image"
    )
    assert hit["rank"] == 1 and hit["sources"] == [source] and hit["channel_ranks"] == {source: 1}
    assert hit["shot_id"] == frame.shot_id and hit["fused_score"] == 0.81
    for field in ("batch_id", "video_id", "source_frame_idx", "keyframe_ordinal", "timestamp_ms"):
        assert hit[field] == getattr(frame, field)
    assert "source_sha256" not in hit and "image_uri" not in hit
    route.ctx.validate_batch_filters.assert_called_once_with((batch,))
    route.repo.get_frames.assert_called_once_with(batch, [_key(frame)], index_ready_only=True)
    backend.info.assert_called_once_with(backend.path)
    backend.find.assert_called_once_with(backend.path, "sea turtle", limit=4)
    getattr(route, other).find.assert_not_called()
    getattr(route, other).info.assert_not_called()


def test_all_vbs_scope_with_empty_result_never_queries_repository(route):
    response = route.http.post(_ROUTE, json=_QUERY)
    assert response.status_code == 200 and response.json()["hits"] == []
    assert response.json()["frame_text"]["skipped"] == 0
    route.ctx.validate_batch_filters.assert_called_once_with(None)
    route.repo.get_frames.assert_not_called()


@pytest.mark.parametrize(
    "source,batches", [("caption", [_V3C]), ("ocr", [_MVK]), ("caption", [_MVK, "aic26-b2"])]
)
def test_invalid_scope_rejected_before_search(route, source, batches):
    response = route.http.post(_ROUTE, json={**_QUERY, "source": source, "batch_filters": batches})
    assert (
        response.status_code == 422 and response.json()["detail"] == "frame_text_wrong_collection"
    )
    route.caption.info.assert_not_called()
    route.ocr.info.assert_not_called()


def test_runtime_rejection_is_not_a_server_error(route):
    route.ctx.validate_batch_filters.side_effect = ValueError("private details")
    response = route.http.post(_ROUTE, json=_QUERY)
    assert response.status_code == 422 and response.json()["detail"] == "search_batch_invalid"
    route.caption.info.assert_not_called()


@pytest.mark.parametrize(
    "invalid",
    [
        {"source": "asr"},
        {"query": " "},
        {"query": "!?*&"},
        {"query": "a >> b"},
        {"query": "sea cá"},
        {"query": "fish ９"},
        {"query": "x" * 513},
        {"query": " ".join(str(i) for i in range(13))},
        {"path": "other.db"},
        {"batch_filters": [_MVK] * 5},
        {"top_k": 0},
        {"top_k": 101},
        {"top_k": True},
        {"top_k": "2"},
    ],
)
def test_invalid_request_does_not_read_index(route, invalid):
    result = route.http.post(_ROUTE, json={**_QUERY, **invalid})
    assert result.status_code == 422
    route.caption.info.assert_not_called()
    route.repo.get_frames.assert_not_called()


@pytest.mark.parametrize(
    "failure", ["missing", "repository", "schema", "io", "sqlite", "frames", "bad_hit"]
)
def test_unavailable_index_does_not_expose_diagnostics(route, failure):
    if failure == "missing":
        route.caption.path.unlink()
    elif failure == "repository":
        route.ctx.artifact_repository = None
    elif failure == "schema":
        route.caption.info.side_effect = ValueError("private schema")
    elif failure == "io":
        route.caption.find.side_effect = OSError("private path")
    elif failure == "sqlite":
        route.caption.info.side_effect = sqlite3.DatabaseError("private path")
    elif failure == "bad_hit":
        route.caption.find.return_value = [{}]
    else:
        route.caption.find.return_value = [_match(_frame(0))]
        route.repo.get_frames.side_effect = ArtifactRepositoryError("private path")
    result = route.http.post(_ROUTE, json=_QUERY)
    assert result.status_code == 503
    assert result.json() == {"detail": "frame_text_unavailable"}


@pytest.mark.parametrize(
    "counts",
    [
        {"videos": 1},
        {"videos": True, "frames": 1},
        {"videos": 1, "frames": -1},
        {"videos": 1, "frames": 2.5},
    ],
)
def test_invalid_coverage_stops_before_lexical_search(route, counts):
    route.caption.info.return_value = counts
    result = route.http.post(_ROUTE, json=_QUERY)
    assert result.status_code == 503 and result.json() == {"detail": "frame_text_unavailable"}
    route.caption.find.assert_not_called()
    route.repo.get_frames.assert_not_called()


def test_caption_needs_provenance_and_exact_frame_key(route):
    frames = [_frame(i) for i in range(4)]
    matches = [_match(f) for f in frames]
    del matches[0]["source_sha256"]
    matches[1]["batch_id"] = _V3C
    route.caption.find.return_value = matches
    rows = {_key(f): f for f in frames}
    rows[_key(frames[2])] = replace(frames[2], video_id="Cove_Jan2012_0002")
    rows[_key(frames[3])] = replace(frames[3], source_frame_idx=999)
    route.repo.get_frames.return_value = rows
    result = route.http.post(_ROUTE, json=_QUERY)
    assert result.status_code == 200 and result.json()["hits"] == []
    assert result.json()["frame_text"]["skipped"] == 4


def test_drop_stale_unready_or_malformed_hits_before_dense_ranking(route):
    f = [_frame(i) for i in range(10)]
    rows = [_match(x) for x in f]
    rows[1]["timestamp_ms"] += 1
    rows[2]["keyframe_ordinal"] += 1
    rows[3]["source_sha256"] = "b" * 64
    rows[4]["text"] = None
    rows[5]["score"] = float("nan")
    rows[6]["score"] = float("inf")
    route.caption.find.return_value = rows
    frames = {_key(frame): frame for frame in f if frame != f[7]}
    frames[_key(f[8])] = _frame(8, batch=_V3C)
    route.repo.get_frames.return_value = frames
    result = route.http.post(_ROUTE, json=_QUERY)
    assert result.status_code == 200
    data = result.json()
    assert data["frame_text"]["skipped"] == 8
    assert [(h["rank"], h["source_frame_idx"], h["channel_ranks"]) for h in data["hits"]] == [
        (1, f[0].source_frame_idx, {"caption": 1}),
        (2, f[9].source_frame_idx, {"caption": 2}),
    ]
    route.repo.get_frames.assert_called_once_with(_MVK, [_key(x) for x in f], index_ready_only=True)


def test_sql_ready_filter_excludes_staged_rows_and_preserves_default(tmp_path):
    repo = ArtifactRepository(tmp_path / "canonical.sqlite3")
    repo.initialize()
    ready, staged = _frame(0), _frame(1)
    repo.upsert_frame(ready, index_ready=True)
    repo.upsert_frame(staged, index_ready=False)
    keys = [_key(staged), _key(ready), _key(ready), (_VIDEO, 9999)]
    assert repo.get_frames(_MVK, keys) == {_key(ready): ready, _key(staged): staged}
    assert repo.get_frames(_MVK, keys, index_ready_only=True) == {_key(ready): ready}
    assert repo.get_frames(_V3C, keys, index_ready_only=True) == {}
    repo.upsert_frame(staged, index_ready=True)
    assert repo.get_frames(_MVK, keys, index_ready_only=True) == repo.get_frames(_MVK, keys)


_CLUES = "/v1/search/clues"


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"asr": [""]},
        {"asr": ["noise", "  "]},
        {"caption": ["sea cá"]},
        {"ocr": ["stop"] * 5},
        {"ocr": ["!" * 512 + "x"]},
        {"asr": ["stop"], "ocr": ["green"], "scene": "x >> y"},
        {"ocr": ["stop"], "asr": ["x >> y"]},
        {"asr": ["power"], "caption": ["light"], "batch_filters": [_MVK]},
        {"caption": ["sea"], "ocr": ["exit"], "batch_filters": [_MVK]},
        {"ocr": ["stop"], "batch_filters": [_MVK]},
        {"asr": ["power"], "batch_filters": [_MVK]},
        {"caption": ["turtle"], "batch_filters": ["L21"]},
        {"ocr": ["stop"], "top_k": True},
        {"ocr": ["stop"], "other": True},
    ],
)
def test_clues_reject_ambiguous_or_wrong_scope_before_search(route, body):
    assert route.http.post(_CLUES, json=body).status_code == 422
    route.caption.info.assert_not_called()
    route.ocr.info.assert_not_called()
    route.repo.get_frames.assert_not_called()


def test_phrase_intersection_before_visual_ranking_and_cutoff(route, monkeypatch):
    frames = [_frame(i, batch=_V3C) for i in range(4)]
    route.repo.get_frames.return_value = {_key(f): f for f in frames[1:]}
    route.ocr.find.return_value = [_match(f, text="Look here") for f in frames]
    speech = dict(text="Yes", start_ms=3100, end_ms=3800)

    def intersect(context, rows, phrases):
        assert context is route.ctx and phrases == ("yes",)
        assert [f["keyframe_ordinal"] for f in rows] == [2, 3, 4]
        return [{**f, "speech": speech} for f in rows[1:]]

    def rank(context, batch, rows, scene):
        assert context is route.ctx and batch == _V3C and scene == "red sign"
        assert [f["keyframe_ordinal"] for f in rows] == [3, 4]
        return [{**f, "scene_score": 0.9 - i / 10} for i, f in enumerate(reversed(rows))]

    monkeypatch.setattr(api.spoken_phrase, "match_spoken", intersect)
    monkeypatch.setattr(api.clue_rank, "rank_clues", rank)
    body = dict(ocr=["Look", "here"], asr=["yes"], scene="red sign", top_k=1)
    response = route.http.post(_CLUES, json=body)
    assert response.status_code == 200
    route.ocr.find.assert_called_once_with(
        route.ocr.path, "Look here", limit=100, phrases=("Look", "here")
    )
    data = response.json()
    assert data["frame_text"]["source"] == "ocr+asr"
    assert data["frame_text"]["skipped"] == 1 and data["frame_text"]["candidates"] == 2
    (hit,) = data["hits"]
    assert hit["rank"] == 1 and hit["keyframe_ordinal"] == 4 and hit["fused_score"] == 0.9
    assert hit["frame_text"] == "Look here" and hit["speech"] == speech
    assert hit["sources"] == ["ocr", "asr", "visual"]
    assert hit["channel_ranks"] == {"ocr": 3, "visual": 1}


def test_spoken_only_uses_one_card_per_frame_and_exposes_only_public_fields(route, monkeypatch):
    f = _frame(1, batch=_V3C)
    cue = dict(
        **_match(f, text="Look here"),
        batch_id=_V3C,
        shot_id=f.shot_id,
        segment_id="private",
        start_ms=1000,
        end_ms=2000,
    )
    lookup = Mock(return_value=[cue, cue])
    monkeypatch.setattr(api.spoken_phrase, "search_spoken", lookup)
    response = route.http.post(_CLUES, json={"asr": ["Look here"]})
    (hit,) = response.json()["hits"]
    assert hit["speech"] == dict(start_ms=1000, end_ms=2000, text="Look here")
    assert hit["sources"] == ["asr"] and hit["channel_ranks"] == {"asr": 1}
    assert "private" not in response.text
    lookup.side_effect = api.spoken_phrase.SpokenUnavailable("secret")
    response = route.http.post(_CLUES, json={"asr": ["Look here"]})
    assert response.status_code == 503 and response.json() == {"detail": "speech_unavailable"}


def test_caption_filters_before_ranking_and_does_not_fake_missing_scores(route, monkeypatch):
    f = _frame(1)
    route.repo.get_frames.return_value = {_key(f): f}
    find = Mock(return_value=[])
    rank = Mock(side_effect=api.clue_rank.ClueRankUnavailable("secret"))
    monkeypatch.setattr(api.mvk_captions, "search_phrases", find)
    monkeypatch.setattr(api.clue_rank, "rank_clues", rank)
    body = dict(caption=["sea turtle"], scene="dark water")
    assert route.http.post(_CLUES, json=body).json()["hits"] == []
    rank.assert_not_called()
    find.assert_called_once_with(route.caption.path, ("sea turtle",), limit=100)
    find.return_value = [_match(f)]
    response = route.http.post(_CLUES, json=body)
    assert response.status_code == 503 and response.json() == {"detail": "clue_rank_unavailable"}
    body["scene"] = ""
    (hit,) = route.http.post(_CLUES, json=body).json()["hits"]
    assert hit["sources"] == ["caption"] and hit["frame_text"] == "A sea turtle"
    route.caption.find.assert_not_called()


def _templates(route, batch, frames, text, source="a" * 64):
    directory = route.caption.path.parent
    route.repo.path = directory / "artifacts.sqlite3"
    path = directory / "frame-captions" / f"{batch}.sqlite3"
    with closing(api.frame_captions.open_writer(path, batch, "siglip2-template-v1:abc123")) as db:
        api.frame_captions.append_video(
            db,
            frames[0].video_id,
            source,
            "b" * 64,
            [(f.source_frame_idx, f.keyframe_ordinal, f.timestamp_ms, text) for f in frames],
        )
    return path


def test_caption_switch_requires_all_receipts_and_preserves_v1_phrases(route):
    module = api.frame_captions
    frames = [_frame(i, batch=_V3C) for i in range(2)]
    route.repo.get_frames.return_value = {_key(f): f for f in frames}
    route.repo.path = route.caption.path.parent / "artifacts.sqlite3"
    folder = route.repo.path.parent / "frame-captions"
    old = folder / "vbs-v3c.sqlite3"
    new = folder / "vbs-v3c-v2.sqlite3"
    old_engine = "siglip2-template-v1:" + module.domain_captions.V3C_FINGERPRINT

    def append(path, version, video, digest, text):
        with closing(module.open_writer(path, _V3C, version)) as db:
            rows = [(f.source_frame_idx, f.keyframe_ordinal, f.timestamp_ms, text) for f in frames]
            module.append_video(db, video, "a" * 64, digest * 64, rows)

    def fetch(phrase):
        reply = route.http.post(_CLUES, json={"batch_filters": [_V3C], "caption": [phrase]})
        assert reply.status_code == 200
        return reply.json()["hits"][0]

    append(
        old, old_engine, frames[0].video_id, "b", "The image shows a woman looking at the camera."
    )
    append(new, module.V3C_V2_ENGINE, "22222", "b", "The image shows a title card.")
    # Counts match, identities do not.
    assert fetch("the image shows")["caption_engine"] == "SigLIP2 templates"
    append(new, module.V3C_V2_ENGINE, frames[0].video_id, "b", "The image shows a title card.")
    assert fetch("the image shows")["caption_engine"] == "SigLIP2 templates v2"
    assert fetch("a woman looking at the camera")["caption_engine"] == "SigLIP2 templates"
    # One video in common has a changed vector receipt. Invalidate the cached decision.
    append(old, old_engine, "22222", "c", "The image shows a woman.")
    assert fetch("the image shows")["caption_engine"] == "SigLIP2 templates"


def test_three_clues_intersect_by_canonical_id_before_cutoff(route, monkeypatch):
    frames = [_frame(i, batch=_V3C) for i in range(108)]
    _templates(route, _V3C, frames, "A bright screen.")
    route.repo.get_frames.return_value = {_key(f): f for f in frames}
    route.ocr.find.return_value = [_match(frames[-1], text="WELCOME")]

    def match(ctx, hits, phrases):
        assert phrases == ("hello",) and len(hits) == 1
        return [dict(hits[0], speech={"text": "hello", "start_ms": 107000, "end_ms": 108000})]

    monkeypatch.setattr(api.spoken_phrase, "match_spoken", match)
    body = dict(ocr=["WELCOME"], caption=["bright screen"], asr=["hello"])
    response = route.http.post(_CLUES, json=body)
    assert response.status_code == 200
    result = response.json()
    (hit,) = result["hits"]
    assert hit["keyframe_ordinal"] == 108 and hit["frame_text"] == "WELCOME"
    assert hit["speech"]["text"] == "hello" and hit["caption_text"] == "A bright screen."
    assert hit["caption_engine"] == "SigLIP2 templates"
    assert hit["sources"] == ["ocr", "asr", "caption"]
    assert result["frame_text"]["source"] == "ocr+asr+caption"
    assert len(result["frame_text"]["coverage"]) == 2
    monkeypatch.setattr(api.spoken_phrase, "match_spoken", Mock(side_effect=AssertionError))
    assert not route.http.post(_CLUES, json={**body, "caption": ["screen bright"]}).json()["hits"]


def test_all_caption_groups_rotate_then_use_shared_visual_scores(route, monkeypatch):
    mvk = [_frame(i) for i in range(3)]
    v3c = [_frame(i, batch=_V3C) for i in range(3)]
    _templates(route, _V3C, v3c, "A blue boat")
    route.repo.get_frames.return_value = {_key(f): f for f in mvk + v3c}
    monkeypatch.setattr(
        api.mvk_captions,
        "search_phrases",
        Mock(return_value=[_match(f, text="blue sea") for f in mvk]),
    )
    body = dict(caption=["blue"], top_k=2, batch_filters=[_MVK, _V3C, "vbs-lhe"])
    result = route.http.post(_CLUES, json=body).json()
    assert [h["caption_engine"] for h in result["hits"]] == ["ClipCap", "SigLIP2 templates"]
    assert result["frame_text"]["missing"] == ["vbs-lhe"]
    assert result["frame_text"]["candidates"] == 6

    def rank(ctx, batch, rows, scene):
        assert scene == "sky" and len(rows) == 3 and all(f["batch_id"] == batch for f in rows)
        return [dict(r, scene_score=0.8 if batch == _V3C else 0.2) for r in rows]

    monkeypatch.setattr(api.clue_rank, "rank_clues", rank)
    result = route.http.post(_CLUES, json={**body, "scene": "sky"}).json()
    assert [h["batch_id"] for h in result["hits"]] == [_V3C] * 2
    assert [h["keyframe_ordinal"] for h in result["hits"]] == [1, 2]
    assert all("source_sha256" not in h for h in result["hits"])


def test_templates_only_use_verified_active_source(route):
    body = dict(caption=["blue"], batch_filters=[_V3C])
    response = route.http.post(_CLUES, json=body)
    assert response.status_code == 503 and response.json()["detail"] == "frame_caption_unavailable"
    v = _frame(0, batch=_V3C)
    _templates(route, _V3C, [v], "Blue day", source="c" * 64)
    route.repo.get_frames.return_value = {_key(v): v}
    data = route.http.post(_CLUES, json=body).json()
    assert not data["hits"] and data["frame_text"]["skipped"] == 1
