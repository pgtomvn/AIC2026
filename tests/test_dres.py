"""DRES client API v2 integration, exercised against an in-memory fake server."""

from __future__ import annotations

import http.client
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from urllib.parse import parse_qs, urlsplit

import pytest
import yaml
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src import CONFIG_DIR
from src.submission.dres import (
    QUERY_EVENT_CATEGORIES,
    DresAnswerRequest,
    DresClient,
    DresError,
    DresService,
    ResolvedFrame,
    avs_answer,
    classify_submission,
    install_dres_routes,
    kis_answer,
    normalize_server_url,
    qa_answer,
    query_event_log,
    query_result_log,
    submission_body,
    trake_answer,
)

_ALLOWED_ANSWER_KEYS = {
    "text",
    "mediaItemName",
    "mediaItemCollectionName",
    "start",
    "end",
}
_ALLOWED_ANSWER_SET_KEYS = {"taskId", "taskName", "answers"}


def assert_oas_answer(answer: dict) -> None:
    """Assert strict compliance with ``ApiClientAnswer`` (additionalProperties: false)."""
    assert isinstance(answer, dict)
    assert set(answer) <= _ALLOWED_ANSWER_KEYS
    for key in ("text", "mediaItemName", "mediaItemCollectionName"):
        if key in answer and answer[key] is not None:
            assert isinstance(answer[key], str) and answer[key] != ""
    for key in ("start", "end"):
        if key in answer and answer[key] is not None:
            assert not isinstance(answer[key], bool) and isinstance(answer[key], int)
    if "start" in answer or "end" in answer:
        assert "start" in answer and "end" in answer
        assert answer["start"] <= answer["end"]


def assert_oas_submission(body: dict) -> None:
    """Assert strict compliance with ``ApiClientSubmission`` (additionalProperties: false)."""
    assert isinstance(body, dict)
    assert set(body) == {"answerSets"}
    assert isinstance(body["answerSets"], list) and len(body["answerSets"]) >= 1
    for answer_set in body["answerSets"]:
        assert isinstance(answer_set, dict)
        assert set(answer_set) <= _ALLOWED_ANSWER_SET_KEYS
        assert "answers" in answer_set and len(answer_set["answers"]) >= 1
        for answer in answer_set["answers"]:
            assert_oas_answer(answer)


def assert_oas_query_event(event: dict) -> None:
    """Assert strict compliance with ``QueryEvent`` (additionalProperties: false)."""
    assert isinstance(event, dict)
    assert set(event) == {"timestamp", "category", "type", "value"}
    assert not isinstance(event["timestamp"], bool) and isinstance(event["timestamp"], int)
    assert event["category"] in QUERY_EVENT_CATEGORIES
    assert isinstance(event["type"], str) and event["type"] != ""
    assert isinstance(event["value"], str)


def assert_oas_query_event_log(body: dict) -> None:
    """Assert strict compliance with ``QueryEventLog`` (additionalProperties: false)."""
    assert isinstance(body, dict)
    assert set(body) == {"timestamp", "events"}
    assert not isinstance(body["timestamp"], bool) and isinstance(body["timestamp"], int)
    assert isinstance(body["events"], list) and len(body["events"]) >= 1
    for event in body["events"]:
        assert_oas_query_event(event)


def assert_oas_query_result_log(body: dict) -> None:
    """Assert strict compliance with ``QueryResultLog`` (additionalProperties: false)."""
    assert isinstance(body, dict)
    assert set(body) == {
        "timestamp",
        "sortType",
        "resultSetAvailability",
        "results",
        "events",
    }
    assert not isinstance(body["timestamp"], bool) and isinstance(body["timestamp"], int)
    assert isinstance(body["sortType"], str)
    assert isinstance(body["resultSetAvailability"], str)
    assert isinstance(body["results"], list)
    for item in body["results"]:
        assert set(item) == {"answer", "rank"}
        assert not isinstance(item["rank"], bool) and isinstance(item["rank"], int)
        assert_oas_answer(item["answer"])
    assert isinstance(body["events"], list)
    for event in body["events"]:
        assert_oas_query_event(event)


class FakeDres:
    """Records requests and answers like DRES 2.x."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.requests: list[tuple[str, str, dict, object]] = []
        self.verdict = (
            200,
            {"status": True, "submission": "CORRECT", "description": "Submission correct!"},
        )
        self.sessions: dict[str, str] = {
            "S1": "team",
            "pasted-session-123": "session",
        }
        self.credentials: dict[str, tuple[str, str]] = {
            "team": ("pw", "S1"),
            "alice": ("pw-alice", "S-alice"),
            "bob": ("pw-bob", "S-bob"),
        }
        self.server_time_ms: int | None = 1_700_000_007_500
        self.evaluation_states: dict[str, dict] = {
            "e1": {
                "evaluationStatus": "ACTIVE",
                "taskId": "task-1",
                "taskStatus": "RUNNING",
                "taskTemplateId": "tpl-kis-01",
                "timeLeft": 245,
                "timeElapsed": 55,
            },
            "e-old": {
                "evaluationStatus": "TERMINATED",
                "taskId": "task-old",
                "taskStatus": "ENDED",
                "taskTemplateId": "tpl-old",
                "timeLeft": 0,
                "timeElapsed": 300,
            },
        }
        self.log_gate: threading.Event | None = None
        self.log_started = threading.Event()
        self.state_error: tuple[int, str] | None = None
        self.raw_submit_responses: dict[str, bytes] = {}

    def __call__(self, request, timeout):
        parts = urlsplit(request.full_url)
        body = json.loads(request.data) if request.data else None
        query = parse_qs(parts.query)
        with self._lock:
            self.requests.append((request.get_method(), parts.path, query, body))

        if parts.path == "/api/v2/login":
            user = body["username"]
            expected = self.credentials.get(user)
            if expected is None:
                if body["password"] != "pw":
                    return (
                        401,
                        json.dumps({"status": False, "description": "Invalid credentials"}).encode(),
                    )
                token = f"S-{user}"
            else:
                expected_pw, token = expected
                if body["password"] != expected_pw:
                    return (
                        401,
                        json.dumps({"status": False, "description": "Invalid credentials"}).encode(),
                    )
            with self._lock:
                self.sessions[token] = user
            return (
                200,
                json.dumps(
                    {
                        "id": f"u-{user}",
                        "username": user,
                        "role": "PARTICIPANT",
                        "sessionId": token,
                    }
                ).encode(),
            )

        if parts.path == "/api/v2/status/time":
            if self.server_time_ms is None:
                return 404, json.dumps({"status": False, "description": "not found"}).encode()
            return 200, json.dumps({"timeStamp": self.server_time_ms}).encode()

        session_tokens = query.get("session") or []
        session_token = session_tokens[0] if session_tokens else ""
        with self._lock:
            valid_session = session_token in self.sessions
        if not valid_session:
            return 401, json.dumps({"status": False, "description": "Unauthorized"}).encode()

        if parts.path == "/api/v2/client/evaluation/list":
            return (
                200,
                json.dumps(
                    [
                        {
                            "id": "e-old",
                            "name": "Warm-up",
                            "type": "SYNCHRONOUS",
                            "status": "TERMINATED",
                            "templateId": "t",
                            "teams": [],
                            "taskTemplates": [],
                        },
                        {
                            "id": "e1",
                            "name": "Final",
                            "type": "SYNCHRONOUS",
                            "status": "ACTIVE",
                            "templateId": "t",
                            "teams": ["team"],
                            "taskTemplates": [
                                {"name": "kis-01", "taskGroup": "kis", "taskType": "KIS"}
                            ],
                        },
                    ]
                ).encode(),
            )
        if parts.path == "/api/v2/client/evaluation/currentTask/e1":
            return (
                200,
                json.dumps(
                    {"name": "kis-01", "taskGroup": "kis", "taskType": "KIS", "duration": 300}
                ).encode(),
            )
        if parts.path.startswith("/api/v2/evaluation/") and parts.path.endswith("/state"):
            if self.state_error is not None:
                code, text = self.state_error
                return code, json.dumps({"status": False, "description": text}).encode()
            eval_id = parts.path.split("/")[4]
            state = self.evaluation_states.get(eval_id)
            if state is None:
                return 404, json.dumps({"status": False, "description": "not found"}).encode()
            return 200, json.dumps(state).encode()
        if parts.path.startswith("/api/v2/submit/"):
            assert_oas_submission(body)
            status, value = self.verdict
            video = body["answerSets"][0]["answers"][0].get("mediaItemName")
            return status, self.raw_submit_responses.get(video, json.dumps(value).encode())
        if parts.path.startswith("/api/v2/log/result/"):
            assert_oas_query_result_log(body)
            if self.log_gate is not None:
                self.log_started.set()
                self.log_gate.wait(timeout=5.0)
            return 200, json.dumps({"status": True, "description": "ok"}).encode()
        if parts.path.startswith("/api/v2/log/query/"):
            assert_oas_query_event_log(body)
            if self.log_gate is not None:
                self.log_started.set()
                self.log_gate.wait(timeout=5.0)
            return 200, json.dumps({"status": True, "description": "ok"}).encode()
        if parts.path == "/api/v2/logout":
            with self._lock:
                self.sessions.pop(session_token, None)
            return 200, json.dumps({"status": True, "description": "bye"}).encode()
        return 404, json.dumps({"status": False, "description": "not found"}).encode()


class Repository:
    def get_frame(self, batch, video, source):
        if video == "L21_V001" and source in {100, 250, 400}:
            return SimpleNamespace(
                batch_id=batch,
                video_id=video,
                source_frame_idx=source,
                keyframe_ordinal=source // 50,
                timestamp_ms=source * 40,
            )
        vbs_catalog = {
            ("v3c1", "00006", 10): 12_340,
            ("v3c1", "00006", 25): 48_900,
            ("v3c3", "20100", 5): 75_250,
            ("mvk1", "Jeju_Jul2022_0039", 8): 7_500,
            ("lhe75", "LHE26", 15): 134_000,
        }
        ts = vbs_catalog.get((batch, video, source))
        if ts is not None:
            return SimpleNamespace(
                batch_id=batch,
                video_id=video,
                source_frame_idx=source,
                keyframe_ordinal=1,
                timestamp_ms=ts,
            )
        return None

    def get_ordinal_frame(self, batch, video, ordinal):
        return None


def client(tmp_path, fake=None, settings=None, clock_ms=None):
    fake = fake or FakeDres()
    app = FastAPI()
    config = {
        "services": {
            "dres": {"submission_log": str(tmp_path / "dres.jsonl"), **(settings or {})}
        }
    }
    service = install_dres_routes(
        app,
        SimpleNamespace(config=config, artifact_repository=Repository()),
        transport=fake,
    )
    if clock_ms is not None:
        service._clock_ms = clock_ms
    return TestClient(app), fake, service


FRAME = {"batch_id": "aic25-b1-reference", "video_id": "L21_V001", "source_frame_idx": 250}
V3C_FRAME_A = {"batch_id": "v3c1", "video_id": "00006", "source_frame_idx": 10}
V3C_FRAME_A_DUP = {"batch_id": "v3c1", "video_id": "00006", "source_frame_idx": 25}
V3C3_FRAME = {"batch_id": "v3c3", "video_id": "20100", "source_frame_idx": 5}
MVK_FRAME = {"batch_id": "mvk1", "video_id": "Jeju_Jul2022_0039", "source_frame_idx": 8}
LHE_FRAME = {"batch_id": "lhe75", "video_id": "LHE26", "source_frame_idx": 15}


def login(http, *, username="team", password="pw", headers=None, contestant=None):
    payload = {"server_url": "http://dres.local:8080/", "username": username, "password": password}
    if contestant is not None:
        payload["contestant"] = contestant
    return http.post("/v1/dres/login", json=payload, headers=headers or {})


# ---- Existing AIC default profile regression tests --------------------------


def test_payload_shapes_follow_the_client_api():
    frame = ResolvedFrame("b1", "L21_V001", 250, 5, 10_000)
    body = submission_body([kis_answer(frame, {}, None)])
    assert body == {
        "answerSets": [{"answers": [{"mediaItemName": "L21_V001", "start": 10_000, "end": 10_000}]}]
    }
    assert_oas_submission(body)
    assert kis_answer(frame, {"kis_end_offset_ms": 500}, "AIC")["end"] == 10_500
    assert kis_answer(frame, {}, "AIC")["mediaItemCollectionName"] == "AIC"
    assert qa_answer(frame, "3", {"qa_text": "QA-{answer}-{video_id}-{time_ms}"}) == {
        "text": "QA-3-L21_V001-10000"
    }
    frames = [ResolvedFrame("b1", "L21_V001", n, None, n * 40) for n in (100, 250, 400)]
    assert trake_answer(frames, {"trake_text": "TR-{video_id}-{frames}"}) == {
        "text": "TR-L21_V001-100,250,400"
    }
    with pytest.raises(ValueError):
        trake_answer(list(reversed(frames)), {})


@pytest.mark.parametrize(
    "url",
    ["ftp://x", "dres.local", "http://user:pw@dres.local", "http://h/?a=1"],
)
def test_server_url_is_validated(url):
    with pytest.raises(ValueError):
        normalize_server_url(url)


def test_login_selects_the_single_active_evaluation_and_keeps_no_password(tmp_path):
    http, fake, service = client(tmp_path)
    state = login(http).json()
    assert state["connected"] and state["evaluation_id"] == "e1" and state["evaluation_name"] == "Final"
    assert state["profile"] == "aic2026"
    assert [e["id"] for e in state["evaluations"]] == ["e-old", "e1"]
    assert "pw" not in json.dumps(service.state())
    assert http.get("/v1/dres/task").json()["task"]["name"] == "kis-01"


@pytest.mark.parametrize("active_ids", [[], ["e2"], ["e2", "e3"]])
def test_refresh_replaces_a_terminated_evaluation_only_with_one_active_choice(
    tmp_path, monkeypatch, active_ids
):
    http, _, service = client(tmp_path, settings={"profile": "vbs2027"})
    assert login(http).json()["evaluation_id"] == "e1"
    assert http.get("/v1/dres/evaluation/state").json()["state"]["running"]
    evaluations = [{"id": "e1", "status": "TERMINATED"}]
    evaluations.extend({"id": eid, "status": "ACTIVE"} for eid in active_ids)
    monkeypatch.setattr(service._sessions["default"].client, "evaluations", lambda _: evaluations)

    refreshed = http.post("/v1/dres/refresh").json()
    assert refreshed["evaluation_id"] == ("e2" if len(active_ids) == 1 else None)
    assert refreshed["task_status"] is None and refreshed["time_left"] is None
    if len(active_ids) == 2:
        service.select("e3")
        assert service.refresh()["evaluation_id"] == "e3"


def test_wrong_password_is_an_actionable_error(tmp_path):
    http, _, _ = client(tmp_path)
    response = http.post(
        "/v1/dres/login",
        json={"server_url": "http://dres.local", "username": "t", "password": "x"},
    )
    assert response.status_code == 401
    assert response.json()["detail"]["message"] == "Invalid credentials"


def test_submit_uses_canonical_time_not_browser_values(tmp_path):
    http, fake, _ = client(tmp_path)
    login(http)
    result = http.post(
        "/v1/dres/submit",
        json={"task": "kis", "frame": {**FRAME, "timestamp_ms": 1}},
    ).json()
    method, path, query, body = fake.requests[-1]
    assert (method, path, query["session"]) == ("POST", "/api/v2/submit/e1", ["S1"])
    assert body == {
        "answerSets": [{"answers": [{"mediaItemName": "L21_V001", "start": 10_000, "end": 10_000}]}]
    }
    assert result["accepted"] and result["verdict"] == "CORRECT" and result["status"] == "correct"
    logged = [
        json.loads(line)
        for line in (tmp_path / "dres.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert logged[0]["body"] == body and logged[0]["result"]["submission"] == "CORRECT"


def test_qa_and_trake_text_answers(tmp_path):
    http, fake, _ = client(tmp_path, settings={"qa_answer_spec": ""})
    login(http)
    http.post("/v1/dres/submit", json={"task": "qa", "frame": FRAME, "answer": "  3   quả "})
    assert fake.requests[-1][3]["answerSets"][0]["answers"][0]["text"] == "QA-3 quả-L21_V001-10000"
    frames = [{**FRAME, "source_frame_idx": n} for n in (100, 250, 400)]
    http.post("/v1/dres/submit", json={"task": "trake", "frames": frames})
    assert fake.requests[-1][3]["answerSets"][0]["answers"][0]["text"] == "TR-L21_V001-100,250,400"


def test_rejected_submission_is_a_verdict_not_a_crash(tmp_path):
    fake = FakeDres()
    fake.verdict = (412, {"status": False, "description": "Duplicate submission"})
    http, _, _ = client(tmp_path, fake)
    login(http)
    result = http.post("/v1/dres/submit", json={"task": "kis", "frame": FRAME}).json()
    assert result == {
        **result,
        "accepted": False,
        "status": "filtered",
        "filtered": True,
        "http_status": 412,
        "description": "Duplicate submission",
    }


@pytest.mark.parametrize(
    "payload",
    [
        {"task": "kis"},
        {"task": "kis", "frame": {**FRAME, "source_frame_idx": 7}},
        {"task": "qa", "frame": FRAME, "answer": " "},
        {"task": "qa", "frame": FRAME, "answer": "a\u0000b"},
        {"task": "kis", "frame": {**FRAME, "video_id": "../x"}},
    ],
)
def test_invalid_answers_never_reach_dres(tmp_path, payload):
    http, fake, _ = client(tmp_path)
    login(http)
    before = len(fake.requests)
    assert http.post("/v1/dres/submit", json=payload).status_code == 422
    assert len(fake.requests) == before


def test_submit_requires_a_session_and_preview_sends_nothing(tmp_path):
    http, fake, _ = client(tmp_path)
    assert http.post("/v1/dres/submit", json={"task": "kis", "frame": FRAME}).status_code == 409
    preview = http.post("/v1/dres/preview", json={"task": "kis", "frame": FRAME}).json()
    assert preview["body"]["answerSets"][0]["answers"][0]["start"] == 10_000
    assert "L21_V001" in preview["summary"]
    assert fake.requests == []


def test_result_logging_is_opt_in(tmp_path):
    http, fake, _ = client(tmp_path)
    login(http)
    assert http.post("/v1/dres/log", json={"query": "q", "frames": [FRAME]}).json() == {"sent": False}
    http, fake, service = client(tmp_path, settings={"log_results": True})
    login(http)
    assert http.post("/v1/dres/log", json={"query": "q", "frames": [FRAME]}).json() == {"sent": True}
    service.flush_logs()
    log = fake.requests[-1][3]
    assert log["results"][0] == {
        "answer": {"mediaItemName": "L21_V001", "start": 10_000, "end": 10_000},
        "rank": 1,
    }
    assert log["events"][0]["category"] == "TEXT"


def test_transport_failure_is_reported(tmp_path):
    def offline(request, timeout):
        raise OSError("connection refused")

    with pytest.raises(DresError) as error:
        DresClient("http://dres.local", transport=offline).login("a", "b")
    assert error.value.status == 0


def test_logout_clears_the_session(tmp_path):
    http, fake, _ = client(tmp_path)
    login(http)
    assert http.post("/v1/dres/logout").json()["connected"] is False
    assert fake.requests[-1][1] == "/api/v2/logout"


def test_a_pasted_session_id_is_validated_without_a_password_login(tmp_path):
    http, fake, _ = client(tmp_path)
    good = http.post(
        "/v1/dres/login",
        json={"server_url": "https://eventretrieval.one", "session_id": "pasted-session-123"},
    ).json()
    assert good["connected"] and good["evaluation_id"] == "e1"
    assert all(path != "/api/v2/login" for _, path, _, _ in fake.requests)
    http.post("/v1/dres/submit", json={"task": "kis", "frame": FRAME})
    assert fake.requests[-1][2]["session"] == ["pasted-session-123"]
    stale = http.post(
        "/v1/dres/login",
        json={"server_url": "https://eventretrieval.one", "session_id": "expired-session"},
    )
    assert stale.status_code == 401
    assert (
        http.post(
            "/v1/dres/login",
            json={"server_url": "https://h", "session_id": "bad token!"},
        ).status_code
        == 422
    )


def test_each_query_can_target_its_own_evaluation(tmp_path):
    fake = FakeDres()
    http, _, _ = client(tmp_path, fake)
    login(http)
    http.post("/v1/dres/submit", json={"task": "kis", "frame": FRAME, "evaluation_id": "e-old"})
    assert fake.requests[-1][1] == "/api/v2/submit/e-old"


# ---- VBS 2027 profile tests (T-13: 8 required modifications) ----------------


def test_settings_yaml_keeps_aic_default_and_supports_vbs2027_profile(tmp_path, monkeypatch):
    raw_yaml = yaml.safe_load((CONFIG_DIR / "settings.yaml").read_text(encoding="utf-8"))
    monkeypatch.delenv("DRES_PROFILE", raising=False)

    aic_service = DresService(
        raw_yaml,
        Repository(),
        log_path=tmp_path / "aic.jsonl",
    )
    assert aic_service.profile == "aic2026"
    assert aic_service.trake_enabled is True
    assert aic_service.require_running_task is False
    assert aic_service.log_results_enabled is False
    assert aic_service.log_queries_enabled is False
    assert aic_service.formats["qa_text"] == "QA-{answer}-{video_id}-{time_ms}"
    assert aic_service.formats["kis_end_offset_ms"] == 0
    assert aic_service.collections == {"v3c": "", "mvk": "", "lhe": ""}
    assert not (tmp_path / "aic.jsonl").exists()
    assert aic_service._log_executor is None

    monkeypatch.setenv("DRES_PROFILE", "vbs2027")
    vbs_service = DresService(
        raw_yaml,
        Repository(),
        log_path=tmp_path / "vbs.jsonl",
    )
    assert vbs_service.profile == "vbs2027"
    assert vbs_service.trake_enabled is False
    assert vbs_service.require_running_task is True
    assert vbs_service.log_results_enabled is True
    assert vbs_service.log_queries_enabled is True
    assert vbs_service.settings["qa_answer_spec"] == ""
    assert vbs_service.formats["qa_text"] == "{answer}"
    assert vbs_service.formats["kis_end_offset_ms"] == 0


def test_vbs2027_qa_is_plain_text_without_spec_normalisation_and_trake_is_disabled(tmp_path):
    http, fake, _ = client(
        tmp_path,
        settings={
            "profile": "vbs2027",
            "qa_answer_spec": "aic-2026-visual-qa-general-text-provisional-v1",
        },
    )
    login(http)

    # Plain-text QA with frame selected in browser: preserves casing and hyphens, no QA- prefix.
    res = http.post(
        "/v1/dres/submit",
        json={
            "task": "qa",
            "frame": V3C_FRAME_A,
            "answer": "  Louisiana   Long-Leaf Lumber Company \n",
        },
    )
    assert res.status_code == 200
    submit_reqs = [req for req in fake.requests if req[1] == "/api/v2/submit/e1"]
    assert submit_reqs[-1][3] == {
        "answerSets": [{"answers": [{"text": "Louisiana Long-Leaf Lumber Company"}]}]
    }
    assert_oas_submission(submit_reqs[-1][3])

    # Plain-text QA without a frame reference also works under vbs2027.
    res_numeric = http.post("/v1/dres/submit", json={"task": "qa", "answer": "40"})
    assert res_numeric.status_code == 200
    submit_reqs = [req for req in fake.requests if req[1] == "/api/v2/submit/e1"]
    assert submit_reqs[-1][3] == {"answerSets": [{"answers": [{"text": "40"}]}]}

    # TRAKE is rejected before polling or hitting DRES.
    before = len(fake.requests)
    trake_frames = [{**FRAME, "source_frame_idx": n} for n in (100, 250, 400)]
    trake_res = http.post("/v1/dres/submit", json={"task": "trake", "frames": trake_frames})
    assert trake_res.status_code == 422
    assert "TRAKE is disabled" in trake_res.json()["detail"]["message"]
    assert len(fake.requests) == before


def test_vbs2027_kis_sends_point_interval_and_per_batch_collections(tmp_path):
    # Default: collection names are empty -> mediaItemCollectionName is omitted.
    http_empty, fake_empty, _ = client(tmp_path, settings={"profile": "vbs2027"})
    login(http_empty)
    http_empty.post("/v1/dres/submit", json={"task": "kis", "frame": V3C_FRAME_A})
    submit_body = [r[3] for r in fake_empty.requests if r[1] == "/api/v2/submit/e1"][-1]
    assert submit_body == {
        "answerSets": [{"answers": [{"mediaItemName": "00006", "start": 12_340, "end": 12_340}]}]
    }
    assert_oas_submission(submit_body)

    # Configured per-family collections (V3C / MVK / LHE) plus sub-batch override.
    http_col, fake_col, _ = client(
        tmp_path,
        settings={
            "profile": "vbs2027",
            "collections": {"v3c": "V3C", "v3c3": "V3C3", "mvk": "MVK", "lhe": "LapGynLHE"},
        },
    )
    login(http_col)
    for frame_ref, expected_item, expected_col, expected_ms in (
        (V3C_FRAME_A, "00006", "V3C", 12_340),
        (V3C3_FRAME, "20100", "V3C3", 75_250),
        (MVK_FRAME, "Jeju_Jul2022_0039", "MVK", 7_500),
        (LHE_FRAME, "LHE26", "LapGynLHE", 134_000),
    ):
        resp = http_col.post("/v1/dres/submit", json={"task": "kis", "frame": frame_ref})
        assert resp.status_code == 200
        sent = [r[3] for r in fake_col.requests if r[1] == "/api/v2/submit/e1"][-1]
        assert sent == {
            "answerSets": [
                {
                    "answers": [
                        {
                            "mediaItemName": expected_item,
                            "mediaItemCollectionName": expected_col,
                            "start": expected_ms,
                            "end": expected_ms,
                        }
                    ]
                }
            ]
        }
        assert_oas_submission(sent)


def test_vbs2027_avs_submits_point_answers_one_by_one_and_deduplicates_per_video(tmp_path):
    fake = FakeDres()
    fake.verdict = (
        202,
        {
            "status": True,
            "submission": "INDETERMINATE",
            "description": "Submission received, awaiting verdict!",
        },
    )
    http, _, _ = client(tmp_path, fake, settings={"profile": "vbs2027"})
    login(http)

    # Preview inspects de-duplicated bodies without sending anything to /submit.
    preview = http.post(
        "/v1/dres/preview",
        json={"task": "avs", "frames": [V3C_FRAME_A, V3C_FRAME_A_DUP, V3C3_FRAME]},
    ).json()
    assert len(preview["bodies"]) == 2
    assert preview["skipped_videos"] == ["00006"]

    # Batch submit: two shots from video 00006 + one shot from 20100 -> 2 separate POST /submit calls.
    res = http.post(
        "/v1/dres/submit",
        json={"task": "avs", "frames": [V3C_FRAME_A, V3C_FRAME_A_DUP, V3C3_FRAME]},
    ).json()
    submit_calls = [r for r in fake.requests if r[1] == "/api/v2/submit/e1"]
    assert len(submit_calls) == 2
    assert submit_calls[0][3] == {
        "answerSets": [{"answers": [{"mediaItemName": "00006", "start": 12_340, "end": 12_340}]}]
    }
    assert submit_calls[1][3] == {
        "answerSets": [{"answers": [{"mediaItemName": "20100", "start": 75_250, "end": 75_250}]}]
    }
    assert res["status"] == "pending"
    assert res["pending"] is True
    assert res["accepted"] is True
    assert res["skipped_videos"] == ["00006"]
    assert len(res["submissions"]) == 2

    # Submitting another shot from already-submitted video 00006 in the same task is filtered locally.
    dup_res = http.post("/v1/dres/submit", json={"task": "avs", "frame": V3C_FRAME_A_DUP}).json()
    assert dup_res["status"] == "filtered"
    assert dup_res["filtered"] is True
    assert dup_res["accepted"] is False
    assert dup_res["skipped_videos"] == ["00006"]
    assert len([r for r in fake.requests if r[1] == "/api/v2/submit/e1"]) == 2

    # When DRES advances to a new taskId, per-task AVS video history resets automatically.
    fake.evaluation_states["e1"]["taskId"] = "task-2"
    next_task_res = http.post("/v1/dres/submit", json={"task": "avs", "frame": V3C_FRAME_A_DUP}).json()
    assert next_task_res["status"] == "pending"
    submit_calls = [r for r in fake.requests if r[1] == "/api/v2/submit/e1"]
    assert len(submit_calls) == 3
    assert submit_calls[-1][3] == {
        "answerSets": [{"answers": [{"mediaItemName": "00006", "start": 48_900, "end": 48_900}]}]
    }


@pytest.mark.parametrize(
    "http_code,payload,expected_status,expected_accepted,expected_pending,expected_filtered,expected_resubmit,expected_error",
    [
        (
            200,
            {"status": True, "submission": "CORRECT", "description": "ok"},
            "correct",
            True,
            False,
            False,
            False,
            False,
        ),
        (
            200,
            {"status": True, "submission": "WRONG", "description": "wrong segment"},
            "wrong",
            True,
            False,
            False,
            False,
            False,
        ),
        (
            200,
            {"status": True, "submission": "UNDECIDABLE", "description": "cannot judge"},
            "undecidable",
            True,
            False,
            False,
            False,
            False,
        ),
        (
            202,
            {"status": True, "submission": "INDETERMINATE", "description": "awaiting verdict"},
            "pending",
            True,
            True,
            False,
            False,
            False,
        ),
        (
            412,
            {"status": False, "description": "Duplicate submission"},
            "filtered",
            False,
            False,
            True,
            False,
            False,
        ),
        (
            400,
            {"status": False, "description": "Run manager is in wrong state"},
            "no_running_task",
            False,
            False,
            False,
            True,
            True,
        ),
    ],
)
def test_response_classification_covers_all_dres_status_codes(
    tmp_path,
    http_code,
    payload,
    expected_status,
    expected_accepted,
    expected_pending,
    expected_filtered,
    expected_resubmit,
    expected_error,
):
    fake = FakeDres()
    fake.verdict = (http_code, payload)
    http, _, _ = client(tmp_path, fake, settings={"profile": "vbs2027"})
    login(http)
    res = http.post("/v1/dres/submit", json={"task": "kis", "frame": V3C_FRAME_A})
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == expected_status
    assert body["accepted"] is expected_accepted
    assert body["pending"] is expected_pending
    assert body["filtered"] is expected_filtered
    assert body["should_resubmit"] is expected_resubmit
    assert body["is_error"] is expected_error
    assert body["http_status"] == http_code


def test_401_on_submit_signals_relogin_required(tmp_path):
    direct = classify_submission(401, {"status": False, "description": "Session expired"})
    assert direct["status"] == "relogin_required"
    assert direct["relogin_required"] is True
    assert direct["accepted"] is False

    fake = FakeDres()
    http, _, _ = client(tmp_path, fake, settings={"profile": "vbs2027"})
    login(http)
    # Expire session on server after login.
    fake.sessions.clear()
    res = http.post("/v1/dres/submit", json={"task": "kis", "frame": V3C_FRAME_A})
    assert res.status_code == 401
    detail = res.json()["detail"]
    assert detail["relogin_required"] is True
    assert detail["status"] == "relogin_required"


@pytest.mark.parametrize("fields", [{}, {"taskStatus": None}, {"taskStatus": "NEW_STATE"}])
def test_unknown_task_status_leaves_submission_to_dres(tmp_path, fields):
    http, fake, _ = client(tmp_path, settings={"profile": "vbs2027"})
    login(http)
    fake.evaluation_states["e1"] = {"taskId": "task-1", **fields}
    view = http.get("/v1/dres/evaluation/state").json()["state"]
    assert view["taskStatus"] == "unknown" and view["running"] is None
    assert http.get("/v1/dres/state").json()["task_status"] == "unknown"
    result = http.post("/v1/dres/submit", json={"task": "kis", "frame": V3C_FRAME_A}).json()
    assert result["task_status"] == "unknown" and not result["blocked"]
    assert result["status"] == "correct"
    assert sum(path == "/api/v2/submit/e1" for _, path, _, _ in fake.requests) == 1


@pytest.mark.parametrize("non_running", ["NO_TASK", "CREATED", "PREPARING", "ENDED", "IGNORED"])
def test_evaluation_state_blocks_submits_when_not_running_and_exposes_time_left(
    tmp_path, non_running
):
    fake = FakeDres()
    fake.evaluation_states["e1"] = {
        "evaluationStatus": "ACTIVE",
        "taskId": "task-1",
        "taskStatus": non_running,
        "taskTemplateId": "tpl-1",
        "timeLeft": 15,
        "timeElapsed": 285,
    }
    http, _, _ = client(tmp_path, fake, settings={"profile": "vbs2027"})
    login(http)

    state_view = http.get("/v1/dres/evaluation/state").json()["state"]
    assert state_view["taskStatus"] == non_running
    assert state_view["timeLeft"] == 15
    assert state_view["running"] is False

    blocked = http.post("/v1/dres/submit", json={"task": "kis", "frame": V3C_FRAME_A}).json()
    assert blocked["status"] == "no_running_task"
    assert blocked["blocked"] is True
    assert blocked["accepted"] is False
    assert blocked["task_status"] == non_running
    assert blocked["time_left"] == 15
    assert all(not path.startswith("/api/v2/submit/") for _, path, _, _ in fake.requests)


def test_clock_skew_from_status_time_aligns_result_and_query_logs(tmp_path):
    fake = FakeDres()
    fake.server_time_ms = 1_700_000_007_500
    http, _, service = client(
        tmp_path,
        fake,
        settings={"profile": "vbs2027", "collections": {"v3c": "V3C"}},
        clock_ms=lambda: 1_700_000_000_000,
    )
    state = login(http).json()
    assert state["clock_synced"] is True
    assert state["clock_skew_ms"] == 7_500
    assert state["log_results"] is True
    assert state["log_queries"] is True

    # Result log is enabled by default in vbs2027 and uses server-aligned timestamp + collection.
    res_log = http.post(
        "/v1/dres/log",
        json={"query": " diver coral reef ", "frames": [V3C_FRAME_A, MVK_FRAME]},
    ).json()
    assert res_log == {"sent": True}
    service.flush_logs()
    result_calls = [r for r in fake.requests if r[1] == "/api/v2/log/result/e1"]
    assert len(result_calls) == 1
    sent_result_log = result_calls[0][3]
    assert sent_result_log["timestamp"] == 1_700_000_007_500
    assert sent_result_log["results"] == [
        {
            "answer": {
                "mediaItemName": "00006",
                "mediaItemCollectionName": "V3C",
                "start": 12_340,
                "end": 12_340,
            },
            "rank": 1,
        },
        {
            "answer": {
                "mediaItemName": "Jeju_Jul2022_0039",
                "start": 7_500,
                "end": 7_500,
            },
            "rank": 2,
        },
    ]

    # Query interaction log supports TEXT / FILTER / BROWSING / IMAGE categories.
    q_log = http.post(
        "/v1/dres/log/query",
        json={
            "events": [
                {"category": "TEXT", "type": "query", "value": "diver coral reef"},
                {"category": "FILTER", "type": "refinement", "value": "blue fish"},
                {"category": "BROWSING", "type": "inspect", "value": "00006:12340"},
            ]
        },
    ).json()
    assert q_log == {"sent": True}
    service.flush_logs()
    query_calls = [r for r in fake.requests if r[1] == "/api/v2/log/query/e1"]
    assert len(query_calls) == 1
    assert query_calls[0][3] == {
        "timestamp": 1_700_000_007_500,
        "events": [
            {
                "timestamp": 1_700_000_007_500,
                "category": "TEXT",
                "type": "query",
                "value": "diver coral reef",
            },
            {
                "timestamp": 1_700_000_007_500,
                "category": "FILTER",
                "type": "refinement",
                "value": "blue fish",
            },
            {
                "timestamp": 1_700_000_007_500,
                "category": "BROWSING",
                "type": "inspect",
                "value": "00006:12340",
            },
        ],
    }


def test_async_query_and_result_logging_never_blocks_a_submission(tmp_path):
    fake = FakeDres()
    fake.log_gate = threading.Event()
    http, _, service = client(tmp_path, fake, settings={"profile": "vbs2027"})
    login(http)

    try:
        # Queue a query log while the fake DRES log endpoint is completely stalled.
        queued = service.log_query(
            [{"category": "TEXT", "type": "query", "value": "stalled log endpoint"}]
        )
        assert queued is True
        assert fake.log_started.wait(timeout=2.0)

        # Submitting while the log worker thread is blocked succeeds immediately without waiting.
        submit_result = service.submit(
            DresAnswerRequest(task="kis", frame=V3C_FRAME_A)
        )
        assert submit_result["status"] == "correct"
        assert submit_result["verdict"] == "CORRECT"
    finally:
        fake.log_gate.set()
        service.flush_logs(timeout=2.0)

    paths = [path for _, path, _, _ in fake.requests]
    assert "/api/v2/log/query/e1" in paths
    assert "/api/v2/submit/e1" in paths


def test_one_dres_session_per_contestant_stays_isolated(tmp_path):
    fake = FakeDres()
    fake.verdict = (
        202,
        {"status": True, "submission": "INDETERMINATE", "description": "awaiting judge"},
    )
    http, _, _ = client(tmp_path, fake, settings={"profile": "vbs2027"})

    alice_state = login(
        http,
        username="alice",
        password="pw-alice",
        headers={"X-DRES-Contestant": "alice"},
    ).json()
    bob_state = login(
        http,
        username="bob",
        password="pw-bob",
        contestant="bob",
    ).json()
    assert alice_state["username"] == "alice" and alice_state["contestant"] == "alice"
    assert bob_state["username"] == "bob" and bob_state["contestant"] == "bob"
    assert bob_state["active_contestants"] == ["alice", "bob"]

    # Default unauthenticated contestant slot is still disconnected.
    assert http.get("/v1/dres/state").json()["connected"] is False
    assert (
        http.get("/v1/dres/state", headers={"X-DRES-Contestant": "alice"}).json()["username"]
        == "alice"
    )
    assert http.get("/v1/dres/state?contestant=bob").json()["username"] == "bob"

    # Both contestants can submit the same AVS video independently under their own DRES accounts.
    alice_sub = http.post(
        "/v1/dres/submit",
        json={"task": "avs", "frame": V3C_FRAME_A},
        headers={"X-DRES-Contestant": "alice"},
    ).json()
    bob_sub = http.post(
        "/v1/dres/submit",
        json={"task": "avs", "frame": V3C_FRAME_A, "contestant": "bob"},
    ).json()
    assert alice_sub["status"] == "pending"
    assert bob_sub["status"] == "pending"

    submit_sessions = [q["session"] for _, path, q, _ in fake.requests if path == "/api/v2/submit/e1"]
    assert submit_sessions == [["S-alice"], ["S-bob"]]

    # Logging out Alice leaves Bob's session intact.
    http.post("/v1/dres/logout", headers={"X-DRES-Contestant": "alice"})
    assert (
        http.get("/v1/dres/state", headers={"X-DRES-Contestant": "alice"}).json()["connected"]
        is False
    )
    assert http.get("/v1/dres/state?contestant=bob").json()["connected"] is True

    bob_kis = http.post(
        "/v1/dres/submit?contestant=bob",
        json={"task": "kis", "frame": V3C3_FRAME},
    ).json()
    assert bob_kis["status"] == "pending"


def test_strict_schema_builders_reject_unknown_query_event_categories():
    frame = ResolvedFrame("v3c1", "00006", 10, 1, 12_340)
    assert_oas_submission(submission_body([avs_answer(frame, "V3C")]))
    assert_oas_query_event_log(
        query_event_log(
            [{"category": "IMAGE", "type": "similar_frame", "value": "00006:10"}],
            timestamp_ms=1_000,
        )
    )
    assert_oas_query_result_log(
        query_result_log(
            timestamp_ms=1_000,
            results=[(frame, "V3C")],
            events=[{"category": "TEXT", "type": "query", "value": "boat"}],
        )
    )
    with pytest.raises(ValueError):
        query_event_log(
            [{"category": "INVALID_CAT", "type": "query", "value": "x"}],
            timestamp_ms=1_000,
        )


@pytest.mark.parametrize("code", [403, 404, 500])
def test_state_gate_failure_never_blocks_a_vbs_submission(tmp_path, code):
    # DRES answers 403 on /evaluation/{id}/state when participantCanView is off, and 404 once the
    # evaluation has ended; the submission itself must still reach /submit.
    fake = FakeDres()
    fake.state_error = (code, "Access Denied")
    http, _, _ = client(tmp_path, fake, settings={"profile": "vbs2027"})
    login(http)

    first = http.post("/v1/dres/submit", json={"task": "kis", "frame": V3C_FRAME_A})
    assert first.status_code == 200
    assert first.json()["status"] == "correct"
    assert first.json()["gate"] == "unavailable"
    http.post("/v1/dres/submit", json={"task": "kis", "frame": V3C3_FRAME})

    paths = [path for _, path, _, _ in fake.requests]
    assert paths.count("/api/v2/submit/e1") == 2
    state_calls = paths.count("/api/v2/evaluation/e1/state")
    # A 403 disables the gate for the session; other errors are retried on the next submit.
    assert state_calls == (1 if code == 403 else 2)


@pytest.mark.parametrize("code,status", [(412, "filtered"), (200, "wrong")])
def test_rejected_avs_only_filters_the_exact_shot_in_this_task(tmp_path, code, status):
    http, fake, service = client(tmp_path, settings={"profile": "vbs2027"})
    login(http)
    fake.verdict = (code, {"status": code == 200, "submission": "WRONG"})
    shot = {"task": "avs", "frame": V3C_FRAME_A}
    first = http.post("/v1/dres/submit", json=shot).json()
    assert first["status"] == status and first["http_status"] == code

    fake.evaluation_states["e1"]["taskId"] = "other"
    assert http.post("/v1/dres/submit", json=shot).json()["http_status"] == code
    fake.evaluation_states["e1"]["taskId"] = "task-1"
    same = http.post("/v1/dres/submit", json=shot).json()
    assert same["filtered"] and same["http_status"] is None and not same["submissions"]
    other = {"task": "avs", "frame": V3C_FRAME_A_DUP}
    assert http.post("/v1/dres/submit", json=other).json()["http_status"] == code
    assert http.post("/v1/dres/submit", json=shot).json()["http_status"] is None
    service.reset_avs_history()
    assert http.post("/v1/dres/submit", json=shot).json()["http_status"] == code
    calls = [body for _, path, _, body in fake.requests if path == "/api/v2/submit/e1"]
    assert [b["answerSets"][0]["answers"][0]["start"] for b in calls] == [
        12_340, 12_340, 48_900, 12_340
    ]


def test_avs_wrong_shot_does_not_block_its_video_but_correct_does(tmp_path):
    # AvsTaskScorer groups verdicts per video: a correct shot after a wrong one still scores
    # 1 - penalty, while anything after the first correct shot of a video scores nothing.
    fake = FakeDres()
    fake.verdict = (200, {"status": True, "submission": "WRONG", "description": "wrong"})
    http, _, _ = client(tmp_path, fake, settings={"profile": "vbs2027"})
    login(http)

    assert http.post("/v1/dres/submit", json={"task": "avs", "frame": V3C_FRAME_A}).json()[
        "status"
    ] == "wrong"
    fake.verdict = (200, {"status": True, "submission": "CORRECT", "description": "ok"})
    retry = http.post("/v1/dres/submit", json={"task": "avs", "frame": V3C_FRAME_A_DUP}).json()
    assert retry["status"] == "correct"
    blocked = http.post("/v1/dres/submit", json={"task": "avs", "frame": V3C_FRAME_A}).json()
    assert blocked["status"] == "filtered"
    assert blocked["skipped_videos"] == ["00006"]
    assert [path for _, path, _, _ in fake.requests].count("/api/v2/submit/e1") == 2


def test_avs_history_resets_by_task_template_when_state_is_forbidden(tmp_path, monkeypatch):
    fake = FakeDres()
    fake.state_error = (403, "Access Denied")
    fake.verdict = (202, {"status": True, "submission": "INDETERMINATE", "description": "wait"})
    http, _, service = client(tmp_path, fake, settings={"profile": "vbs2027"})
    login(http)

    http.post("/v1/dres/submit", json={"task": "avs", "frame": V3C_FRAME_A})
    dup = http.post("/v1/dres/submit", json={"task": "avs", "frame": V3C_FRAME_A_DUP}).json()
    assert dup["status"] == "filtered"
    session = service._sessions["default"]
    assert ("e1", "template:kis-01") in session.avs_submitted_videos
    # A different task template name starts a fresh history.
    monkeypatch.setattr(session.client, "current_task", lambda *_: {"name": "next-task"})
    again = http.post("/v1/dres/submit", json={"task": "avs", "frame": V3C_FRAME_A_DUP}).json()
    assert again["status"] == "pending"


def test_avs_preview_is_offline_and_confirm_rechecks_current_task(tmp_path):
    http, fake, service = client(tmp_path, settings={"profile": "vbs2027"})
    payload = {"task": "avs", "frames": [V3C_FRAME_A_DUP, V3C_FRAME_A, V3C3_FRAME]}
    offline = http.post("/v1/dres/preview", json=payload).json()
    assert fake.requests == []
    assert offline["body"] == offline["bodies"][0]
    assert len(offline["bodies"]) == 2 and offline["skipped_videos"] == ["00006"]
    login(http)
    sent = http.post("/v1/dres/submit", json={"task": "avs", "frame": V3C_FRAME_A})
    assert sent.json()["status"] == "correct"
    one = {"task": "avs", "frame": V3C_FRAME_A_DUP}
    before = len(fake.requests)
    # The old task must not prevent the browser from enabling Confirm.
    assert http.post("/v1/dres/preview", json=one).json()["body"] == offline["body"]
    assert http.post("/v1/dres/preview", json=payload).json() == offline
    assert service.build(DresAnswerRequest(**payload)) == (offline["body"], offline["summary"])
    assert len(fake.requests) == before
    assert http.post("/v1/dres/submit", json=one).json()["status"] == "filtered"
    fake.evaluation_states["e1"]["taskId"] = "task-2"
    assert http.post("/v1/dres/preview", json=payload).json() == offline
    result = http.post("/v1/dres/submit", json=payload).json()
    assert result["body"] == offline["body"]
    assert [r["body"] for r in result["submissions"]] == offline["bodies"]
    assert result["skipped_videos"] == offline["skipped_videos"]
    assert sum(path == "/api/v2/submit/e1" for _, path, _, _ in fake.requests) == 3


def test_avs_history_is_scoped_by_contestant_evaluation_and_task(tmp_path):
    http, fake, service = client(tmp_path, settings={"profile": "vbs2027"})
    fake.evaluation_states["e-old"] = dict(fake.evaluation_states["e1"])
    login(http, contestant="one")
    login(http, contestant="two")

    def attempt(slot, evaluation):
        payload = {"task": "avs", "frame": V3C_FRAME_A, "evaluation_id": evaluation}
        headers = {"X-DRES-Contestant": slot}
        preview = http.post("/v1/dres/preview", json=payload, headers=headers)
        assert preview.status_code == 200
        result = http.post("/v1/dres/submit", json=payload, headers=headers).json()
        if result["accepted"]:
            assert result["body"] == preview.json()["body"]
        return result["status"]

    assert attempt("one", "e1") == "correct"
    assert attempt("one", "e-old") == "correct"
    assert attempt("one", "e1") == "filtered"
    assert attempt("two", "e1") == "correct"
    fake.evaluation_states["e1"]["taskId"] = "next"
    assert attempt("one", "e1") == "correct"
    assert attempt("one", "e-old") == "filtered"
    assert attempt("one", "e1") == "filtered"
    service.reset_avs_history(contestant="one")
    assert attempt("one", "e-old") == "correct"
    fake.evaluation_states["e1"]["taskId"] = "task-1"
    assert attempt("two", "e1") == "filtered"


def test_avs_relogin_preserves_shots_and_videos_only_for_same_account(tmp_path):
    http, fake, _ = client(tmp_path, settings={"profile": "vbs2027"})
    login(http)
    shot = {"task": "avs", "frame": V3C_FRAME_A}
    other = {"task": "avs", "frame": V3C3_FRAME}
    assert http.post("/v1/dres/submit", json=other).json()["accepted"]
    fake.verdict = (412, {"description": "filtered"})
    assert http.post("/v1/dres/submit", json=shot).json()["http_status"] == 412
    fake.credentials["team"] = ("pw", "replacement-token")
    fake.verdict = (200, {"status": True, "submission": "CORRECT"})
    assert login(http).status_code == 200
    for duplicate in (shot, other):
        assert http.post("/v1/dres/submit", json=duplicate).json()["http_status"] is None
    assert login(http, username="alice", password="pw-alice").status_code == 200
    assert http.post("/v1/dres/submit", json=other).json()["accepted"]
    http.post("/v1/dres/logout")
    login(http, username="alice", password="pw-alice")
    assert http.post("/v1/dres/submit", json=other).json()["accepted"]
    remote = {"server_url": "http://different.local", "username": "alice", "password": "pw-alice"}
    assert http.post("/v1/dres/login", json=remote).status_code == 200
    assert http.post("/v1/dres/submit", json=other).json()["accepted"]


def test_avs_pasted_session_does_not_share_history_across_tokens(tmp_path):
    http, fake, _ = client(tmp_path, settings={"profile": "vbs2027"})
    shot = {"task": "avs", "frame": V3C_FRAME_A}
    auth = {"server_url": "https://eventretrieval.one", "session_id": "pasted-session-123"}
    assert http.post("/v1/dres/login", json=auth).status_code == 200
    assert http.post("/v1/dres/submit", json=shot).json()["accepted"]
    assert http.post("/v1/dres/login", json=auth).status_code == 200
    assert http.post("/v1/dres/submit", json=shot).json()["http_status"] is None
    auth["session_id"] = "other-pasted-session"
    fake.sessions[auth["session_id"]] = "alice"
    assert http.post("/v1/dres/login", json=auth).status_code == 200
    assert http.post("/v1/dres/submit", json=shot).json()["accepted"]


def test_avs_unknown_task_cannot_inherit_another_evaluations_history(tmp_path):
    http, fake, _ = client(tmp_path, settings={"profile": "vbs2027"})
    login(http)
    shot = {"task": "avs", "frame": V3C_FRAME_A}
    assert http.post("/v1/dres/submit", json=shot).json()["status"] == "correct"
    fake.state_error = (403, "unavailable")
    # The second evaluation has no currentTask response. DRES remains authoritative.
    other = {**shot, "evaluation_id": "e-old"}
    assert http.post("/v1/dres/submit", json=other).json()["status"] == "correct"
    fake.state_error = None
    assert http.post("/v1/dres/submit", json=shot).json()["status"] == "filtered"
    posts = [p for _, p, _, _ in fake.requests if p.startswith("/api/v2/submit/")]
    assert posts == ["/api/v2/submit/e1", "/api/v2/submit/e-old"]


@pytest.mark.parametrize(
    "raw",
    [
        b"",
        b"<html>sign in</html>",
        b"[]{",
        b"[]",
        b"null",
        b"true",
        b"{}",
        b"\xff",
        b'{"description":"success"}',
        b'{"status":true}',
        b'{"submission":"CORRECT"}',
        b'{"status":false,"submission":"CORRECT"}',
        b'{"status":"false","submission":"WRONG"}',
        b'{"status":1,"submission":"INDETERMINATE"}',
        b'{"status":true,"submission":"MAYBE"}',
    ],
)
def test_unconfirmed_http_200_cannot_lock_avs_video(tmp_path, raw):
    http, fake, service = client(tmp_path, settings={"profile": "vbs2027"})
    fake.raw_submit_responses["00006"] = raw
    login(http)
    result = http.post("/v1/dres/submit", json={"task": "avs", "frame": V3C_FRAME_A}).json()
    assert result["http_status"] == 200 and result["status"] == "error"
    assert result["is_error"] and result["verdict"] is None
    assert not any(result[k] for k in ("accepted", "pending", "filtered", "should_resubmit"))
    assert not service._sessions["default"].avs_submitted_videos
    fake.raw_submit_responses.clear()
    retry = http.post("/v1/dres/submit", json={"task": "avs", "frame": V3C_FRAME_A_DUP}).json()
    assert retry["status"] == "correct"
    assert (
        http.post("/v1/dres/submit", json={"task": "avs", "frame": V3C_FRAME_A}).json()["status"]
        == "filtered"
    )


def test_mixed_batch_discloses_unconfirmed_avs_shot(tmp_path):
    http, fake, _ = client(tmp_path, settings={"profile": "vbs2027"})
    fake.raw_submit_responses["00006"] = b""
    login(http)
    batch = {"task": "avs", "frames": [V3C3_FRAME, V3C_FRAME_A]}
    result = http.post("/v1/dres/submit", json=batch).json()
    assert result["status"] == "error" and not result["accepted"] and result["verdict"] is None
    assert [s["status"] for s in result["submissions"]] == ["correct", "error"]
    assert result["body"] == result["submissions"][0]["body"]
    again = http.post("/v1/dres/submit", json=batch).json()
    assert again["skipped_videos"] == ["20100"] and again["status"] == "error"


def test_avs_missing_task_id_uses_current_template_and_scope(tmp_path):
    http, fake, _ = client(tmp_path, settings={"profile": "vbs2027"})
    login(http)
    fake.evaluation_states["e1"]["taskId"] = None
    shot = {"task": "avs", "frame": V3C_FRAME_A}
    assert http.post("/v1/dres/submit", json=shot).json()["status"] == "correct"
    assert http.post("/v1/dres/submit", json=shot).json()["status"] == "filtered"
    fake.evaluation_states["e1"]["taskTemplateId"] = "tpl-avs-02"
    assert http.post("/v1/dres/submit", json=shot).json()["status"] == "correct"


def test_explicit_indeterminate_on_http_200_remains_pending():
    outcome = classify_submission(200, {"status": True, "submission": "INDETERMINATE"})
    assert outcome["pending"] and outcome["accepted"] and not outcome["is_error"]


@pytest.mark.parametrize(
    "payload",
    [
        {"status": False},
        {"status": "true"},
        {"status": 1, "submission": "INDETERMINATE"},
        {"status": False, "submission": "WRONG"},
        {"submission": "CORRECT"},
        {"status": True, "submission": "MAYBE"},
    ],
)
def test_conflicting_202_does_not_lock_avs_video(tmp_path, payload):
    http, fake, service = client(tmp_path, settings={"profile": "vbs2027"})
    login(http)
    fake.verdict = (202, payload)
    shot = {"task": "avs", "frame": V3C_FRAME_A}
    result = http.post("/v1/dres/submit", json=shot).json()
    assert result["http_status"] == 202 and result["status"] == "error"
    assert result["is_error"] and result["verdict"] is None
    assert not any(result[k] for k in ("accepted", "pending", "filtered", "should_resubmit"))
    assert not service._sessions["default"].avs_submitted_videos
    fake.raw_submit_responses["00006"] = b""
    retry = http.post("/v1/dres/submit", json=shot).json()
    assert retry["accepted"] and retry["pending"] and retry["verdict"] == "INDETERMINATE"
    assert http.post("/v1/dres/submit", json=shot).json()["status"] == "filtered"


@pytest.mark.parametrize(
    "code,status", [(401, "relogin_required"), (404, "not_found"), (503, "error")]
)
def test_mixed_avs_reports_each_verdict_and_accepted_count(tmp_path, code, status):
    fake = FakeDres()

    def transport(request, timeout):
        outcome = fake(request, timeout)
        if urlsplit(request.full_url).path == "/api/v2/submit/e1":
            video = json.loads(request.data)["answerSets"][0]["answers"][0]["mediaItemName"]
            if video == "20100":
                return 200, b'{"status":true,"submission":"WRONG"}'
            if video == "LHE26":
                return code, b'{"description":"unavailable"}'
        return outcome

    http, _, _ = client(tmp_path, fake=transport, settings={"profile": "vbs2027"})
    login(http)
    batch = {"task": "avs", "frames": [V3C_FRAME_A, V3C3_FRAME, LHE_FRAME]}
    result = http.post("/v1/dres/submit", json=batch).json()
    assert [s["status"] for s in result["submissions"]] == ["correct", "wrong", status]
    assert result["status"] == status and result["is_error"] and not result["accepted"]
    assert "2/3 accepted" in result["summary"]
    assert "1 correct" in result["summary"] and "1 wrong" in result["summary"]
    assert "1 unconfirmed" in result["summary"]


@pytest.mark.parametrize("code", [400, 401, 404])
def test_avs_stopped_batch_distinguishes_unattempted_videos(tmp_path, code):
    http, fake, _ = client(tmp_path, settings={"profile": "vbs2027"})
    login(http)
    fake.verdict = (code, {"description": "unavailable"})
    batch = {"task": "avs", "frames": [V3C_FRAME_A, V3C3_FRAME, LHE_FRAME]}
    result = http.post("/v1/dres/submit", json=batch).json()
    assert [s["http_status"] for s in result["submissions"]] == [code]
    assert result["unsent_videos"] == ["20100", "LHE26"]
    assert "0/1 accepted" in result["summary"] and "2 not sent" in result["summary"]
    assert sum(path == "/api/v2/submit/e1" for _, path, _, _ in fake.requests) == 1


def test_mixed_avs_lost_reply_takes_precedence_over_retryable_errors(tmp_path):
    fake = FakeDres()

    def transport(request, timeout):
        outcome = fake(request, timeout)
        if urlsplit(request.full_url).path == "/api/v2/submit/e1":
            video = json.loads(request.data)["answerSets"][0]["answers"][0]["mediaItemName"]
            if video == "00006":
                return 503, b""
            if video == "20100":
                raise TimeoutError("lost reply")
        return outcome

    http, _, _ = client(tmp_path, fake=transport, settings={"profile": "vbs2027"})
    login(http)
    batch = {"task": "avs", "frames": [V3C_FRAME_A, V3C3_FRAME, LHE_FRAME]}
    result = http.post("/v1/dres/submit", json=batch).json()
    assert [s["status"] for s in result["submissions"]] == ["error", "unknown", "correct"]
    assert result["status"] == "unknown" and not result["should_resubmit"]
    assert "1/3 accepted" in result["summary"]


@pytest.mark.parametrize("code", [429, 500, 503])
@pytest.mark.parametrize("failed", ["00006", "20100"])
def test_mixed_avs_server_error_is_not_masked_by_success(tmp_path, code, failed):
    fake = FakeDres()

    def transport(request, timeout):
        status, raw = fake(request, timeout)
        if urlsplit(request.full_url).path == "/api/v2/submit/e1":
            answer = json.loads(request.data)["answerSets"][0]["answers"][0]
            if answer["mediaItemName"] == failed:
                return code, b'{"description":"unavailable"}'
        return status, raw

    http, _, _ = client(tmp_path, fake=transport, settings={"profile": "vbs2027"})
    login(http)
    batch = {"task": "avs", "frames": [V3C_FRAME_A, V3C3_FRAME]}
    result = http.post("/v1/dres/submit", json=batch).json()
    assert result["status"] == "error" and result["http_status"] == code
    assert result["is_error"] and not result["accepted"] and result["verdict"] is None
    assert sorted(item["status"] for item in result["submissions"]) == ["correct", "error"]
    retry = http.post("/v1/dres/submit", json=batch).json()
    assert len(retry["submissions"]) == 1
    assert retry["body"]["answerSets"][0]["answers"][0]["mediaItemName"] == failed


def test_avs_simultaneous_shots_reserve_only_this_task_and_video(tmp_path, monkeypatch):
    http, fake, service = client(tmp_path, settings={"profile": "vbs2027"})
    login(http)
    session = service._sessions["default"]
    original = session.client.submit
    entered, release = threading.Event(), threading.Event()

    def hold_first(*args):
        if not entered.is_set():
            entered.set()
            assert release.wait(timeout=5)
        return original(*args)

    monkeypatch.setattr(session.client, "submit", hold_first)
    shot = DresAnswerRequest(task="avs", frame=V3C_FRAME_A)
    other = DresAnswerRequest(task="avs", frame=V3C_FRAME_A_DUP)
    with ThreadPoolExecutor(max_workers=1) as pool:
        first = pool.submit(service.submit, shot)
        try:
            assert entered.wait(timeout=5)
            # Re-authenticating must also keep the in-flight reservation and its late verdict.
            login(http)
            duplicate = service.submit(other)
            assert duplicate["filtered"] and not duplicate["accepted"]
            assert duplicate["skipped_videos"] == ["00006"]
            batch = DresAnswerRequest(task="avs", frames=[V3C_FRAME_A_DUP, V3C3_FRAME])
            result = service.submit(batch)
            assert result["accepted"] and result["skipped_videos"] == ["00006"]
            fake.evaluation_states["e1"]["taskId"] = "task-2"
            assert service.submit(other)["accepted"]
        finally:
            release.set()
        assert first.result(timeout=5)["accepted"]
    fake.evaluation_states["e1"]["taskId"] = "task-1"
    assert service.submit(other)["filtered"]
    assert not session.avs_in_flight
    assert sum(path == "/api/v2/submit/e1" for _, path, _, _ in fake.requests) == 3


@pytest.mark.parametrize("code", [0, 401, 404])
def test_avs_reservation_released_after_exception(tmp_path, monkeypatch, code):
    http, _, service = client(tmp_path, settings={"profile": "vbs2027"})
    login(http)
    session = service._sessions["default"]

    def fail(*_):
        raise DresError(code, "interrupted")

    shot = DresAnswerRequest(task="avs", frame=V3C_FRAME_A)
    with monkeypatch.context() as patch:
        patch.setattr(session.client, "submit", fail)
        if code == 0:
            # No reply: reported as unknown (not raised), and the video is not marked as sent.
            assert service.submit(shot)["status"] == "unknown"
        else:
            with pytest.raises(DresError, match="interrupted"):
                service.submit(shot)
    assert not session.avs_in_flight and not session.avs_submitted_videos
    assert service.submit(shot)["accepted"]


class _LostSubmitReply(FakeDres):
    """DRES receives the submission, but its reply never arrives intact."""

    def __init__(self, failure: Exception) -> None:
        super().__init__()
        self.failure = failure

    def __call__(self, request, timeout):
        result = super().__call__(request, timeout)
        if urlsplit(request.full_url).path.startswith("/api/v2/submit/"):
            raise self.failure
        return result


@pytest.mark.parametrize(
    "failure",
    [TimeoutError("timed out"), http.client.IncompleteRead(b"{")],
    ids=["timeout", "truncated_reply"],
)
def test_submit_without_a_reply_is_unknown_and_never_invites_a_blind_resend(tmp_path, failure):
    # DRES may already have scored the answer: a resend risks a second wrong-answer penalty.
    fake = _LostSubmitReply(failure)
    api_client, _, _ = client(tmp_path, fake)
    login(api_client)
    res = api_client.post("/v1/dres/submit", json={"task": "kis", "frame": FRAME})
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "unknown"
    assert body["should_resubmit"] is False and body["accepted"] is False
    assert len([r for r in fake.requests if r[1].startswith("/api/v2/submit/")]) == 1
    logged = [json.loads(line) for line in (tmp_path / "dres.jsonl").read_text().splitlines()]
    assert logged[-1]["classification"] == "unknown"


def test_every_request_names_the_client():
    # Cloudflare in front of the VBS server refuses Python's default client name (error 1010).
    seen = []

    def transport(request, timeout):
        seen.append(request.get_header("User-agent"))
        return 200, b'{"sessionId": "s", "timeStamp": 1}'

    dres = DresClient("http://dres.local", transport=transport)
    dres.login("a", "b")
    dres.server_time()
    assert len(seen) == 2 and all(name and name.startswith("EviBind-Browser/") for name in seen)


def test_a_refusal_in_front_of_dres_says_why():
    def transport(request, timeout):
        return 403, b'{"title": "Error 1010: Access denied", "status": 403}'

    with pytest.raises(DresError, match="HTTP 403: Error 1010: Access denied") as refused:
        DresClient("http://dres.local", transport=transport).login("a", "b")
    assert refused.value.status == 403
