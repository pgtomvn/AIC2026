"""Local text decomposition, opt-in API and order controls without a live model."""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.browser_api import install_browser_routes
from src.evaluation.vbs_archive import ReplayTask
from src.evaluation.vbs_replay import compare, evaluate
from src.evaluation.vbs_search import visual_rankings
from src.query.vbs_decomposition import (
    Decomposition,
    DecompositionUnavailable,
    LocalDecomposer,
    context_id,
    decode_choice,
    excerpts,
)
from src.retrieval.vbs_hints import plan_hints

SETTINGS = {"port": 11439, "timeout_seconds": 10, "model": "test:1", "digest": "a" * 64}
TEXT = "A man walks, then a woman sits."
PAIR = {"mode": "ordered", "first": 1, "second": 2}


def test_only_source_excerpts_and_same_time_guard():
    assert excerpts(TEXT) == ("A man walks", "a woman sits")
    assert decode_choice(TEXT, PAIR).parts == ("A man walks", "a woman sits")
    assert decode_choice("A man walks while a woman sits", PAIR).mode == "unordered"
    assert decode_choice("A man walks after a woman sits", PAIR).parts == (
        "a woman sits",
        "A man walks",
    )
    assert decode_choice("Before A man walks, a woman sits", PAIR).parts[0] == "a woman sits"
    assert decode_choice("After a woman sits, a man walks", PAIR).parts[0] == "a woman sits"
    assert context_id(TEXT) != context_id(TEXT + " More details.")
    assert LocalDecomposer(SETTINGS).choose("one scene")["mode"] == "single"


def test_static_details_and_implicit_action_pairs():
    assert decode_choice("A surfer on a wave. The ocean is blue.", PAIR).mode == "unordered"
    assert excerpts("A pier (wood, stone), a red flag") == ("A pier (wood, stone)", "a red flag")
    query = "A girl enters a house, opens a box. Her shirt is yellow."
    assert excerpts(query) == ("A girl enters a house", "opens a box")
    assert decode_choice(query, PAIR).mode == "ordered"
    assert decode_choice("A man walks, as a bus turns left", PAIR).mode == "unordered"
    assert (
        decode_choice("A girl enters a house, opens a box", dict(PAIR, mode="unordered")).mode
        == "unordered"
    )


@pytest.mark.parametrize(
    "fields",
    [
        {"first": True},
        {"first": -1},
        {"first": 3},
        {"second": 1},
        {"mode": "action"},
        {"mode": "single"},
        {"second": "invented text"},
        {"url": "extra"},
    ],
)
def test_malformed_choice_rejected(fields):
    with pytest.raises(ValueError):
        decode_choice(TEXT, {**PAIR, **fields})


def test_generation_pins_digest_and_never_passes_a_label(monkeypatch):
    model = LocalDecomposer(SETTINGS)
    calls = []

    def generate(path, body=None):
        calls.append((path, body))
        if path == "/api/tags":
            return {"models": [{"name": model.model, "digest": model.digest}]}
        answer = {"sequence": True, "first": 1, "second": 2}
        return {"done": True, "message": {"content": json.dumps(answer)}}

    monkeypatch.setattr(model, "_request", generate)
    assert model.choose(TEXT) == PAIR
    assert [path for path, _ in calls] == ["/api/tags", "/api/chat"]
    body = calls[-1][1]
    assert body["options"]["num_gpu"] == 0 and body["stream"] is False
    assert body["format"]["additionalProperties"] is False
    assert set(json.loads(body["messages"][1]["content"])) == {"description", "excerpts"}
    monkeypatch.setattr(model, "_request", lambda *_: {"models": []})
    with pytest.raises(DecompositionUnavailable, match="digest"):
        model.choose(TEXT)


def test_no_contact_on_unsupported_input_or_bad_model(monkeypatch):
    def forbidden(*args):
        raise AssertionError("unexpected network access")

    monkeypatch.setattr(LocalDecomposer, "_request", forbidden)
    with pytest.raises(ValueError):
        LocalDecomposer(dict(SETTINGS, model="http://outside"))
    for query in ("", " " * 2, "a >> b", "x" * 1201):
        with pytest.raises(ValueError):
            LocalDecomposer(SETTINGS).choose(query)


@pytest.mark.parametrize(
    "answer",
    [
        {"sequence": "true", "first": 1, "second": 2},
        {"sequence": True, "first": 1, "second": 1},
        {"sequence": True, "first": 1, "second": 2, "text": "invented"},
    ],
)
def test_model_response_requires_two_valid_excerpts(monkeypatch, answer):
    model = LocalDecomposer(SETTINGS)

    def request(path, body=None):
        if path == "/api/tags":
            return {"models": [{"name": model.model, "digest": model.digest}]}
        return {"done": True, "message": {"content": json.dumps(answer)}}

    monkeypatch.setattr(model, "_request", request)
    with pytest.raises(DecompositionUnavailable):
        model.choose(TEXT)


def test_api_is_scoped_and_suggestions_do_not_launch_search(monkeypatch):
    app = FastAPI()
    ctx = SimpleNamespace(config={"assistant": {"vbs_decomposition": SETTINGS}})
    scope = ["aic25-b1-reference"]

    def forbidden(*args):
        raise AssertionError("unexpected search")

    install_browser_routes(
        app, ctx, search=forbidden, public_hits=forbidden, validate_batches=lambda *_: tuple(scope)
    )
    calls = []

    def choose(self, text):
        calls.append(text)
        return PAIR

    monkeypatch.setattr(LocalDecomposer, "choose", choose)
    client = TestClient(app)
    path = "/v1/search/decompose"
    payload = {"query": "A man walks,", "refinement": TEXT}
    assert client.post(path, json=payload).status_code == 422
    assert not calls
    scope[:] = ["vbs-v3c", "vbs-mvk1"]
    assert client.post(path, json=payload).json() == {
        "mode": "ordered",
        "parts": ["A man walks", "a woman sits"],
    }
    assert calls == [TEXT]

    def fail(self, text):
        raise DecompositionUnavailable("private backend detail")

    monkeypatch.setattr(LocalDecomposer, "choose", fail)
    response = client.post(path, json=payload)
    assert response.status_code == 503 and "private" not in response.text


def test_forward_reverse_and_neutral_replay_keep_distinct_denominators(tmp_path):
    class Encoder:
        fingerprint = "local"

        def encode_text_with_diagnostics(self, text):
            return np.array([{"red": [1, 0], "blue": [0, 1]}.get(text, [0.5, 0.5])]), None

    for vid, matrix in (("00001", np.eye(2)), ("00002", np.eye(2)[::-1])):
        item = {"video_id": vid, "batch_id": "vbs-v3c"}
        np.save(tmp_path / f"{vid}.npy", matrix)
        (tmp_path / f"{vid}.json").write_text(
            json.dumps(
                {
                    **item,
                    "vector_dimension": 2,
                    "model_fingerprint": "local",
                    "frames": [dict(item, timestamp_ms=t) for t in (1000, 2000)],
                }
            ),
            encoding="utf-8",
        )
    contexts = {
        "red then blue": Decomposition("ordered", ("red", "blue")),
        "blue, red": Decomposition("unordered", ("blue", "red")),
    }
    rankings = visual_rankings([tmp_path], list(contexts), 10, Encoder(), decompositions=contexts)
    a = compare(plan_hints(["red then blue"]), rankings, 10)
    assert a["ordered_only"][0].video_id == "00001"
    assert a["reversed_only"][0].video_id == "00002"
    assert a["ordered_only"][0].times_ms == (1000, 2000)
    b = compare(plan_hints(["blue, red"]), rankings, 10)
    assert "ordered_only" not in b and b["llm_parts_rrf"] == b["llm_temporal_rrf"]
    tasks = [
        ReplayTask(2026, text, "KIST", True, ((0, text),), frozenset({"00001"}), (500, 1500))
        for text in reversed(contexts)
    ]
    report = evaluate(tasks, rankings, 10)
    scores = report["summary"]["played_KIST"]["final_reveal"]
    assert scores["ordered_only"]["eligible"] == 1 and scores["llm_parts_rrf"]["eligible"] == 2
    assert scores["ordered_only"]["top1"] == 1 and scores["reversed_only"]["top1"] == 0
    assert scores["ordered_only"]["timed_eligible"] == 1
    assert scores["ordered_only"]["both_anchors_in_interval"] == 0
    hit = report["tasks"][-1]["stages"][-1]["results"]["ordered_only"]
    assert hit["anchor_in_interval"] and not hit["both_anchors_in_interval"]
