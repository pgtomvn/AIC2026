"""DRES (Distributed Retrieval Evaluation Server) client API v2 submission.

DRES is the evaluation server used by VBS and by the HCMC AI Challenge. The client flow is:
``POST /api/v2/login`` → ``GET /api/v2/client/evaluation/list`` → (optionally
``GET /api/v2/client/evaluation/currentTask/{id}`` and ``GET /api/v2/evaluation/{id}/state``) →
``POST /api/v2/submit/{id}`` with an ``ApiClientSubmission`` body
``{"answerSets": [{"answers": [...]}]}``.

Two competition profiles are supported under ``services.dres``:

* ``aic2026`` (default):
  - KIS: ``{"mediaItemName": video, "start": ms, "end": ms}``
  - Q&A: ``{"text": "QA-<answer>-<video>-<ms>"}`` (normalised by ``qa_answer_spec`` when set)
  - TRAKE: ``{"text": "TR-<video>-<frame_1>,...,<frame_n>"}``
* ``vbs2027``:
  - KIS: ``{"mediaItemName": video, "start": ms, "end": ms}`` (``start == end``, optional
    per-batch ``mediaItemCollectionName``)
  - AVS: one temporal point submission per de-duplicated video (``start == end`` in ms),
    sent one by one
  - Q&A: plain text ``{"text": "<answer>"}`` without ``QA-`` prefix or ``qa_answer_spec``
  - TRAKE: disabled
  - Evaluation state polling (``taskStatus == "RUNNING"``, ``timeLeft``), server clock skew
    from ``GET /api/v2/status/time``, and asynchronous result/query interaction logging enabled
    by default.

Times and frame numbers are always resolved from canonical frame records, never from browser
values. Nothing connects to a server, opens files, or spawns threads at import or construction
time.
"""

from __future__ import annotations

import http.client
import json
import re
import threading
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor, TimeoutError
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, Header, HTTPException, Query
from pydantic import BaseModel, ConfigDict, Field, field_validator

from src import PROJECT_ROOT
from src.ingest.frame_identity import resolve_image_frame

Profile = Literal["aic2026", "vbs2027"]
Task = Literal["kis", "qa", "trake", "avs"]
QueryEventCategory = Literal[
    "TEXT",
    "IMAGE",
    "SKETCH",
    "FILTER",
    "BROWSING",
    "COOPERATION",
    "OTHER",
]
SubmissionStatus = Literal[
    "correct",
    "wrong",
    "undecidable",
    "pending",
    "filtered",
    "no_running_task",
    "relogin_required",
    "not_found",
    "unknown",
    "error",
]

QUERY_EVENT_CATEGORIES: tuple[str, ...] = (
    "TEXT",
    "IMAGE",
    "SKETCH",
    "FILTER",
    "BROWSING",
    "COOPERATION",
    "OTHER",
)

_VIDEO = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}\Z")
_CONTESTANT = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}\Z")
_SESSION = re.compile(r"[A-Za-z0-9_.~-]{8,256}\Z")
_V3C_VIDEO_ID = re.compile(r"\d{5}\Z")
_LHE_VIDEO_ID = re.compile(r"(?i)LHE\d+\Z")
_NON_RUNNING_TASKS = {"NO_TASK", "CREATED", "PREPARING", "ENDED", "IGNORED"}

_DEFAULT_FORMATS: dict[str, Any] = {
    "qa_text": "QA-{answer}-{video_id}-{time_ms}",
    "trake_text": "TR-{video_id}-{frames}",
    "kis_end_offset_ms": 0,
}

_PROFILE_ALIASES: dict[str, Profile] = {
    "aic": "aic2026",
    "aic2026": "aic2026",
    "vbs": "vbs2027",
    "vbs2027": "vbs2027",
}

_PROFILES: dict[Profile, dict[str, Any]] = {
    "aic2026": {
        "qa_answer_spec": "",
        "trake_enabled": True,
        "require_running_task": False,
        "log_results": False,
        "log_queries": False,
        "formats": dict(_DEFAULT_FORMATS),
    },
    "vbs2027": {
        "qa_answer_spec": "",
        "trake_enabled": False,
        "require_running_task": True,
        "log_results": True,
        "log_queries": True,
        "formats": {
            "qa_text": "{answer}",
            "trake_text": "",
            "kis_end_offset_ms": 0,
        },
    },
}


class DresError(RuntimeError):
    """A DRES call failed; ``status`` is the HTTP status (0 for transport errors)."""

    def __init__(self, status: int, description: str) -> None:
        super().__init__(description)
        self.status = status
        self.description = description


def normalize_profile(value: Any) -> Profile:
    """Resolve a configured DRES profile name to its canonical identifier."""
    text = str(value if value is not None else "aic2026").strip().lower() or "aic2026"
    resolved = _PROFILE_ALIASES.get(text)
    if resolved is None:
        allowed = ", ".join(sorted(_PROFILES))
        raise ValueError(f"DRES profile must be one of: {allowed}")
    return resolved


def normalize_contestant(value: str | None) -> str:
    """Validate an operator/contestant slot key, defaulting to ``'default'``."""
    if value is None or not str(value).strip():
        return "default"
    token = str(value).strip()
    if not _CONTESTANT.fullmatch(token):
        raise ValueError("contestant must be 1-64 letters, digits, '.', '_' or '-'")
    return token


def normalize_server_url(value: str) -> str:
    """Accept only an absolute http(s) origin with an optional path prefix."""
    url = value.strip().rstrip("/")
    parsed = urllib.parse.urlsplit(url)
    if (
        parsed.scheme not in {"http", "https"}
        or not parsed.hostname
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError("DRES server must be an http(s) URL such as http://192.168.1.10:8080")
    if parsed.username or parsed.password:
        raise ValueError("put credentials in the login form, not in the URL")
    return url


def clean_answer(value: str, limit: int = 256) -> str:
    """Collapse whitespace and reject control characters in a free-text answer."""
    text = " ".join(unicodedata.normalize("NFC", str(value)).split())
    if not text or len(text) > limit or any(unicodedata.category(c)[0] == "C" for c in text):
        raise ValueError(f"answer must be 1-{limit} printable characters")
    return text


@dataclass(frozen=True, slots=True)
class ResolvedFrame:
    """Canonical coordinates used for a DRES answer."""

    batch_id: str
    video_id: str
    source_frame_idx: int
    keyframe_ordinal: int | None
    time_ms: int


def kis_answer(
    frame: ResolvedFrame,
    formats: Mapping[str, Any],
    collection: str | None,
) -> dict[str, Any]:
    """A temporal KIS answer: the frame time as a point or narrow interval inside the target."""
    offset = int(formats.get("kis_end_offset_ms", 0))
    answer: dict[str, Any] = {
        "mediaItemName": frame.video_id,
        "start": frame.time_ms,
        "end": frame.time_ms + max(0, offset),
    }
    if collection:
        answer["mediaItemCollectionName"] = collection
    return answer


def avs_answer(frame: ResolvedFrame, collection: str | None = None) -> dict[str, Any]:
    """A temporal point answer for Ad-hoc Video Search (``start == end`` in milliseconds)."""
    answer: dict[str, Any] = {
        "mediaItemName": frame.video_id,
        "start": frame.time_ms,
        "end": frame.time_ms,
    }
    if collection:
        answer["mediaItemCollectionName"] = collection
    return answer


def _avs_batch_summary(
    submissions: Sequence[Mapping[str, Any]], skipped: int, unsent: int
) -> str:
    """Distinguish DRES accepting a shot from judging that shot correct."""
    accepted = sum(item["accepted"] for item in submissions)
    parts = [f"AVS {accepted}/{len(submissions)} accepted"]
    counts = Counter("unconfirmed" if item["is_error"] else item["status"] for item in submissions)
    parts.extend(f"{count} {status}" for status, count in counts.items())
    if skipped:
        parts.append(f"{skipped} duplicate(s) skipped")
    if unsent:
        parts.append(f"{unsent} not sent")
    return " · ".join(parts)


def deduplicate_avs_frames(
    frames: Sequence[ResolvedFrame],
    *,
    seen_videos: set[tuple[str, str]] | None = None,
    collection_resolver: Callable[[ResolvedFrame], str | None] | None = None,
) -> tuple[list[ResolvedFrame], list[str]]:
    """Keep at most one shot per distinct video, preserving candidate order."""
    seen = set(seen_videos) if seen_videos is not None else set()
    unique: list[ResolvedFrame] = []
    skipped: list[str] = []
    for frame in frames:
        collection = collection_resolver(frame) if collection_resolver is not None else None
        key = (collection or "", frame.video_id)
        if key in seen:
            skipped.append(frame.video_id)
            continue
        seen.add(key)
        unique.append(frame)
    return unique, skipped


def qa_answer(
    frame: ResolvedFrame | None,
    answer: str,
    formats: Mapping[str, Any],
) -> dict[str, Any]:
    """Build a text QA answer, either plain text (VBS) or formatted with frame metadata (AIC)."""
    template = str(formats.get("qa_text", _DEFAULT_FORMATS["qa_text"]))
    needs_frame = any(token in template for token in ("{video_id", "{time_ms", "{frame"))
    if frame is None:
        if needs_frame:
            raise ValueError("choose a frame to submit")
        return {"text": template.format(answer=answer)}
    return {
        "text": template.format(
            answer=answer,
            video_id=frame.video_id,
            time_ms=frame.time_ms,
            frame=frame.source_frame_idx,
        )
    }


def trake_answer(frames: Sequence[ResolvedFrame], formats: Mapping[str, Any]) -> dict[str, Any]:
    """Build an ordered frame-index TRAKE text answer for AIC."""
    if not 1 <= len(frames) <= 20 or len({f.video_id for f in frames}) != 1:
        raise ValueError("TRAKE needs 1-20 frames from one video")
    numbers = [f.source_frame_idx for f in frames]
    if any(a >= b for a, b in zip(numbers, numbers[1:])):
        raise ValueError("TRAKE frames must be in increasing time order")
    template = str(formats.get("trake_text", _DEFAULT_FORMATS["trake_text"]))
    if not template:
        raise ValueError("TRAKE is disabled in the active DRES profile")
    return {
        "text": template.format(
            video_id=frames[0].video_id,
            frames=",".join(map(str, numbers)),
        )
    }


def submission_body(
    answers: Sequence[Mapping[str, Any]],
    task_name: str | None = None,
) -> dict[str, Any]:
    """Wrap answers in an ``ApiClientSubmission`` with one answer set and no extra fields."""
    answer_set: dict[str, Any] = {"answers": [dict(a) for a in answers]}
    if task_name:
        answer_set["taskName"] = task_name
    return {"answerSets": [answer_set]}


def classify_submission(
    http_status: int,
    payload: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Classify a DRES v2 submission response without conflating pending, filtered, and errors."""
    data = payload if isinstance(payload, Mapping) else {}
    raw_verdict = data.get("submission")
    verdict = str(raw_verdict).upper() if isinstance(raw_verdict, str) and raw_verdict else None
    description = str(data.get("description") or "")

    status: SubmissionStatus
    invalid_final = http_status == 200 and (
        data.get("status") is not True
        or verdict not in {"CORRECT", "WRONG", "UNDECIDABLE", "INDETERMINATE"}
    )
    # A bare 202 is pending. Any supplied fields must agree with that response.
    invalid_pending = http_status == 202 and (
        data.get("status", True) is not True
        or ("submission" in data and verdict != "INDETERMINATE")
    )
    if invalid_final or invalid_pending:
        # A proxy or login page may also answer HTTP 200. Do not propagate a
        # contradictory verdict into the UI or encourage a blind resubmission.
        return {
            "status": "error",
            "accepted": False,
            "pending": False,
            "filtered": False,
            "relogin_required": False,
            "should_resubmit": False,
            "is_error": True,
            "verdict": None,
            "description": "DRES did not confirm this submission. Check the evaluation before retrying.",
            "http_status": http_status,
        }
    if http_status == 202 or (http_status == 200 and verdict == "INDETERMINATE"):
        status = "pending"
        verdict = verdict or "INDETERMINATE"
        return {
            "status": status,
            "accepted": True,
            "pending": True,
            "filtered": False,
            "relogin_required": False,
            "should_resubmit": False,
            "is_error": False,
            "verdict": verdict,
            "description": description,
            "http_status": http_status,
        }
    if http_status == 200:
        return {
            "status": verdict.lower(),
            "accepted": True,
            "pending": False,
            "filtered": False,
            "relogin_required": False,
            "should_resubmit": False,
            "is_error": False,
            "verdict": verdict,
            "description": description,
            "http_status": http_status,
        }
    if http_status == 412:
        return {
            "status": "filtered",
            "accepted": False,
            "pending": False,
            "filtered": True,
            "relogin_required": False,
            "should_resubmit": False,
            "is_error": False,
            "verdict": None,
            "description": description,
            "http_status": http_status,
        }
    if http_status == 400:
        return {
            "status": "no_running_task",
            "accepted": False,
            "pending": False,
            "filtered": False,
            "relogin_required": False,
            "should_resubmit": True,
            "is_error": True,
            "verdict": None,
            "description": description,
            "http_status": http_status,
        }
    if http_status == 401:
        return {
            "status": "relogin_required",
            "accepted": False,
            "pending": False,
            "filtered": False,
            "relogin_required": True,
            "should_resubmit": True,
            "is_error": True,
            "verdict": None,
            "description": description,
            "http_status": http_status,
        }
    if http_status == 404:
        status = "not_found"
    elif http_status == 0:
        # No (complete) reply: DRES may already have scored it, so never invite a blind resend.
        status = "unknown"
        description = (
            "No reply from DRES. The answer may already be recorded: "
            "check DRES before resending."
        )
    else:
        status = "error"
    return {
        "status": status,
        "accepted": False,
        "pending": False,
        "filtered": False,
        "relogin_required": False,
        "should_resubmit": False,
        "is_error": True,
        "verdict": None,
        "description": description,
        "http_status": http_status,
    }


def _clean_query_event(event: Mapping[str, Any], default_timestamp_ms: int) -> dict[str, Any]:
    category = str(event.get("category") or "TEXT").strip().upper()
    if category not in QUERY_EVENT_CATEGORIES:
        allowed = ", ".join(QUERY_EVENT_CATEGORIES)
        raise ValueError(f"query event category must be one of: {allowed}")
    event_type = str(event.get("type") or "").strip()
    if not event_type or len(event_type) > 128:
        raise ValueError("query event type must be 1-128 characters")
    raw_value = str(event.get("value") if event.get("value") is not None else "")
    raw_ts = event.get("timestamp")
    timestamp = default_timestamp_ms if raw_ts is None else int(raw_ts)
    if timestamp < 0:
        raise ValueError("query event timestamp must be non-negative")
    return {
        "timestamp": timestamp,
        "category": category,
        "type": event_type[:128],
        "value": raw_value[:1000],
    }


def query_event_log(
    events: Sequence[Mapping[str, Any]],
    *,
    timestamp_ms: int,
) -> dict[str, Any]:
    """Build a schema-strict ``QueryEventLog`` body for ``POST /api/v2/log/query/{id}``."""
    if timestamp_ms < 0:
        raise ValueError("log timestamp must be non-negative")
    if not events:
        raise ValueError("at least one query event is required")
    return {
        "timestamp": int(timestamp_ms),
        "events": [_clean_query_event(event, int(timestamp_ms)) for event in events[:100]],
    }


def query_result_log(
    *,
    timestamp_ms: int,
    results: Sequence[tuple[ResolvedFrame, str | None]],
    events: Sequence[Mapping[str, Any]],
    sort_type: str = "score",
    result_set_availability: str = "top",
) -> dict[str, Any]:
    """Build a schema-strict ``QueryResultLog`` body for ``POST /api/v2/log/result/{id}``."""
    if timestamp_ms < 0:
        raise ValueError("log timestamp must be non-negative")
    ranked: list[dict[str, Any]] = []
    for rank, (frame, collection) in enumerate(results[:100], 1):
        ranked.append({"answer": avs_answer(frame, collection), "rank": rank})
    clean_events = [_clean_query_event(event, int(timestamp_ms)) for event in events[:100]]
    return {
        "timestamp": int(timestamp_ms),
        "sortType": str(sort_type or "score")[:128],
        "resultSetAvailability": str(result_set_availability or "top")[:128],
        "results": ranked,
        "events": clean_events,
    }


Transport = Callable[[urllib.request.Request, float], tuple[int, bytes]]


# Cloudflare in front of vbs.videobrowsing.org refuses Python's default name with error 1010.
_CLIENT_NAME = "EviBind-Browser/0.1 (DRES client)"


def _urllib_transport(request: urllib.request.Request, timeout: float) -> tuple[int, bytes]:
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310 - validated URL
            return response.status, response.read()
    except urllib.error.HTTPError as error:
        return error.code, error.read()


class DresClient:
    """Minimal JSON client for the DRES client API v2 (session passed as a query value)."""

    def __init__(
        self,
        server_url: str,
        *,
        timeout: float = 10.0,
        transport: Transport | None = None,
    ) -> None:
        self.server_url = normalize_server_url(server_url)
        self.timeout = float(timeout)
        self._transport = transport or _urllib_transport

    def _call(
        self,
        method: str,
        path: str,
        *,
        session: str | None = None,
        body: Any = None,
    ) -> tuple[int, Any]:
        query = f"?{urllib.parse.urlencode({'session': session})}" if session else ""
        data = None if body is None else json.dumps(body, ensure_ascii=False).encode("utf-8")
        headers = {"Accept": "application/json", "User-Agent": _CLIENT_NAME}
        if data is not None:
            headers["Content-Type"] = "application/json"
        request = urllib.request.Request(
            f"{self.server_url}{path}{query}",
            data=data,
            headers=headers,
            method=method,
        )
        try:
            status, raw = self._transport(request, self.timeout)
        except (OSError, urllib.error.URLError, http.client.HTTPException) as error:
            # HTTPException covers a reply cut short (IncompleteRead, RemoteDisconnected).
            reason = getattr(error, "reason", error)
            raise DresError(0, f"cannot reach DRES server: {reason}") from None
        try:
            value = json.loads(raw.decode("utf-8")) if raw else None
        except (UnicodeDecodeError, json.JSONDecodeError):
            value = None
        if status >= 400:
            detail = value if isinstance(value, dict) else {}
            # A proxy refusing the call answers with a title instead of a DRES description.
            title = f": {detail['title']}" if detail.get("title") else ""
            raise DresError(
                status, str(detail.get("description") or f"DRES returned HTTP {status}{title}")
            )
        return status, value

    def login(self, username: str, password: str) -> dict[str, Any]:
        _, user = self._call(
            "POST",
            "/api/v2/login",
            body={"username": username, "password": password},
        )
        if not isinstance(user, dict) or not user.get("sessionId"):
            raise DresError(502, "DRES login returned no session")
        return user

    def logout(self, session: str) -> None:
        self._call("GET", "/api/v2/logout", session=session)

    def evaluations(self, session: str) -> list[dict[str, Any]]:
        _, value = self._call("GET", "/api/v2/client/evaluation/list", session=session)
        return [item for item in value or [] if isinstance(item, dict) and item.get("id")]

    def current_task(self, session: str, evaluation_id: str) -> dict[str, Any] | None:
        quoted = urllib.parse.quote(evaluation_id, safe="")
        try:
            _, value = self._call(
                "GET",
                f"/api/v2/client/evaluation/currentTask/{quoted}",
                session=session,
            )
        except DresError as error:
            if error.status == 404:
                return None
            raise
        return value if isinstance(value, dict) else None

    def evaluation_state(self, session: str | None, evaluation_id: str) -> dict[str, Any]:
        """Fetch ``ApiEvaluationState`` (``taskStatus``, ``timeLeft``, ``timeElapsed``)."""
        quoted = urllib.parse.quote(evaluation_id, safe="")
        _, value = self._call(
            "GET",
            f"/api/v2/evaluation/{quoted}/state",
            session=session,
        )
        if not isinstance(value, dict):
            raise DresError(502, "DRES evaluation state returned an unexpected payload")
        return value

    def server_time(self, session: str | None = None) -> int:
        """Read the DRES server epoch clock in milliseconds from ``GET /api/v2/status/time``."""
        _, value = self._call("GET", "/api/v2/status/time", session=session)
        raw = value.get("timeStamp", value.get("timestamp")) if isinstance(value, dict) else None
        if isinstance(raw, bool) or not isinstance(raw, int):
            raise DresError(502, "DRES status/time returned no integer timeStamp")
        return raw

    def submit(self, session: str, evaluation_id: str, body: Mapping[str, Any]) -> dict[str, Any]:
        quoted = urllib.parse.quote(evaluation_id, safe="")
        status, value = self._call(
            "POST",
            f"/api/v2/submit/{quoted}",
            session=session,
            body=body,
        )
        result = dict(value) if isinstance(value, dict) else {}
        result["http_status"] = status
        return result

    def log_results(self, session: str, evaluation_id: str, log: Mapping[str, Any]) -> None:
        quoted = urllib.parse.quote(evaluation_id, safe="")
        self._call(
            "POST",
            f"/api/v2/log/result/{quoted}",
            session=session,
            body=log,
        )

    def log_query(self, session: str, evaluation_id: str, log: Mapping[str, Any]) -> None:
        quoted = urllib.parse.quote(evaluation_id, safe="")
        self._call(
            "POST",
            f"/api/v2/log/query/{quoted}",
            session=session,
            body=log,
        )


@dataclass(slots=True)
class _Session:
    client: DresClient
    session_id: str
    username: str
    contestant: str = "default"
    adopted: bool = False
    evaluations: list[dict[str, Any]] = field(default_factory=list)
    evaluation_id: str | None = None
    clock_skew_ms: int = 0
    clock_synced: bool = False
    evaluation_state: dict[str, Any] | None = None
    # Key both histories by evaluation and task, including late replies to a previous task.
    # Only correct/pending lock a video. A different point can still score after WRONG or 412.
    avs_submitted_videos: dict[tuple[str, str], set[tuple[str, str]]] = field(default_factory=dict)
    avs_rejected_shots: dict[tuple[str, str], set[tuple[str, str, int]]] = field(default_factory=dict)
    avs_in_flight: set[tuple[str, str | None, str, str]] = field(default_factory=set)
    # Permission to see run state can differ across evaluations.
    state_forbidden: set[str] = field(default_factory=set)


def _collection_family(batch_id: str, video_id: str, profile: Profile) -> str | None:
    batch = batch_id.strip().lower()
    if "v3c" in batch:
        return "v3c"
    if "mvk" in batch:
        return "mvk"
    if any(token in batch for token in ("lhe", "lapgyn", "gynsurg")):
        return "lhe"
    if profile == "vbs2027":
        if _V3C_VIDEO_ID.fullmatch(video_id):
            return "v3c"
        if _LHE_VIDEO_ID.fullmatch(video_id):
            return "lhe"
    return None


class DresService:
    """Holds one DRES session per contestant in server memory; passwords are never stored."""

    def __init__(
        self,
        config: Mapping[str, Any],
        repository: Any,
        *,
        transport: Transport | None = None,
        log_path: Path | None = None,
        clock_ms: Callable[[], int] | None = None,
    ) -> None:
        raw_settings = dict(config.get("services", {}).get("dres", {}) or {})
        raw_profile = raw_settings.get("profile")
        if "profile_env" in raw_settings:
            env_profile = _secret(raw_settings.get("profile_env"))
            if env_profile:
                raw_profile = env_profile
        self.profile: Profile = normalize_profile(raw_profile)

        preset = _PROFILES[self.profile]
        profiles_map = raw_settings.get("profiles")
        yaml_profile = (
            dict(profiles_map.get(self.profile) or {})
            if isinstance(profiles_map, Mapping)
            and isinstance(profiles_map.get(self.profile), Mapping)
            else {}
        )

        merged: dict[str, Any] = {**preset, **yaml_profile}
        for key in (
            "url",
            "url_env",
            "username_env",
            "password_env",
            "timeout_seconds",
            "collection",
            "collections",
            "qa_answer_spec",
            "trake_enabled",
            "require_running_task",
            "log_results",
            "log_queries",
            "submission_log",
        ):
            if key in raw_settings:
                merged[key] = raw_settings[key]

        merged_formats: dict[str, Any] = {
            **dict(preset.get("formats", {})),
            **dict(yaml_profile.get("formats", {}) or {}),
            **dict(raw_settings.get("formats", {}) or {}),
        }
        if self.profile == "vbs2027":
            # VBS 2027 contract invariants: plain-text QA without AIC spec normalisation; no TRAKE.
            merged["qa_answer_spec"] = ""
            merged["trake_enabled"] = False
            if "formats" not in raw_settings or "qa_text" not in (raw_settings.get("formats") or {}):
                merged_formats["qa_text"] = "{answer}"
            merged_formats["trake_text"] = ""

        self.settings = merged
        self.formats = merged_formats
        self.trake_enabled = bool(self.settings.get("trake_enabled", self.profile != "vbs2027"))
        self.require_running_task = bool(
            self.settings.get("require_running_task", self.profile == "vbs2027")
        )
        self.log_results_enabled = bool(self.settings.get("log_results", self.profile == "vbs2027"))
        self.log_queries_enabled = bool(self.settings.get("log_queries", self.profile == "vbs2027"))

        raw_collections = self.settings.get("collections")
        self.collections: dict[str, str] = (
            {
                str(k).strip().lower(): str(v or "").strip()
                for k, v in raw_collections.items()
                if str(k).strip()
            }
            if isinstance(raw_collections, Mapping)
            else {}
        )

        self.repository = repository
        self._transport = transport
        self._clock_ms: Callable[[], int] = clock_ms or (lambda: int(time.time() * 1000))
        self._sessions: dict[str, _Session] = {}
        self._lock = threading.RLock()
        self._log_executor: ThreadPoolExecutor | None = None
        self._pending_logs: set[Future[None]] = set()
        configured = self.settings.get("submission_log", "logs/dres-submissions.jsonl")
        path = Path(log_path or configured)
        self.log_path = path if path.is_absolute() else PROJECT_ROOT / path

    # ---- clock & collection helpers ------------------------------------------
    def collection_for(self, frame: ResolvedFrame) -> str | None:
        """Resolve ``mediaItemCollectionName`` for a frame's batch/dataset, or ``None`` if unset."""
        batch_key = frame.batch_id.strip().lower()
        if batch_key in self.collections:
            exact = self.collections[batch_key]
            if exact:
                return exact
        family = _collection_family(frame.batch_id, frame.video_id, self.profile)
        if family and family in self.collections:
            mapped = self.collections[family]
            return mapped or None
        if batch_key in self.collections:
            return None
        fallback = str(self.settings.get("collection") or "").strip()
        return fallback or None

    def _server_now_ms(self, session: _Session) -> int:
        return int(self._clock_ms()) + int(session.clock_skew_ms)

    def _sync_clock(self, session: _Session) -> int | None:
        before = self._clock_ms()
        try:
            remote_ms = session.client.server_time(session.session_id)
        except DresError:
            return None
        after = self._clock_ms()
        midpoint = int(round((before + after) / 2.0))
        skew = int(remote_ms) - midpoint
        with self._lock:
            session.clock_skew_ms = skew
            session.clock_synced = True
        return skew

    def sync_clock(self, *, contestant: str | None = None) -> dict[str, Any]:
        """Explicitly refresh server clock skew from ``GET /api/v2/status/time``."""
        session = self._require(contestant)
        before = self._clock_ms()
        remote_ms = session.client.server_time(session.session_id)
        after = self._clock_ms()
        skew = int(remote_ms) - int(round((before + after) / 2.0))
        with self._lock:
            session.clock_skew_ms = skew
            session.clock_synced = True
        return {
            "server_timestamp_ms": remote_ms,
            "clock_skew_ms": skew,
            "clock_synced": True,
        }

    # ---- session management (per contestant) ---------------------------------
    def state(self, *, contestant: str | None = None) -> dict[str, Any]:
        key = normalize_contestant(contestant)
        with self._lock:
            session = self._sessions.get(key)
            evaluation = None
            if session and session.evaluation_id:
                evaluation = next(
                    (e for e in session.evaluations if e.get("id") == session.evaluation_id),
                    None,
                )
            eval_state = session.evaluation_state if session else None
            return {
                "profile": self.profile,
                "contestant": key,
                "active_contestants": sorted(self._sessions),
                "connected": session is not None,
                "server_url": (
                    session.client.server_url
                    if session
                    else str(self.settings.get("url", "") or "")
                ),
                "username": session.username if session else "",
                "evaluations": [
                    _evaluation_summary(e) for e in (session.evaluations if session else [])
                ],
                "evaluation_id": session.evaluation_id if session else None,
                "evaluation_name": evaluation.get("name") if evaluation else None,
                "trake_enabled": self.trake_enabled,
                "log_results": self.log_results_enabled,
                "log_queries": self.log_queries_enabled,
                "clock_skew_ms": session.clock_skew_ms if session else 0,
                "clock_synced": session.clock_synced if session else False,
                "task_status": eval_state.get("taskStatus") if eval_state else None,
                "time_left": eval_state.get("timeLeft") if eval_state else None,
            }

    def login(
        self,
        server_url: str,
        username: str,
        password: str,
        session_id: str = "",
        *,
        contestant: str | None = None,
    ) -> dict[str, Any]:
        """Log in with credentials, or adopt a session ID issued by the DRES web client."""
        key = normalize_contestant(contestant)
        url = server_url or str(self.settings.get("url", "") or "")
        if not url:
            raise ValueError("enter the DRES server address")
        client = DresClient(
            url,
            timeout=float(self.settings.get("timeout_seconds", 10)),
            transport=self._transport,
        )
        token = session_id.strip()
        if token:
            if not _SESSION.fullmatch(token):
                raise ValueError("the session ID has unexpected characters")
            session = _Session(client, token, username or "session", contestant=key, adopted=True)
        else:
            user = username or _secret(self.settings.get("username_env", "DRES_USERNAME"))
            secret = password or _secret(self.settings.get("password_env", "DRES_PASSWORD"))
            if not user or not secret:
                raise ValueError("enter the DRES username and password, or a session ID")
            account = client.login(user, secret)
            session = _Session(
                client,
                str(account["sessionId"]),
                str(account.get("username") or user),
                contestant=key,
            )
        # Listing evaluations also proves that an adopted session is valid.
        session.evaluations = client.evaluations(session.session_id)
        active = [e for e in session.evaluations if e.get("status") == "ACTIVE"]
        if len(active) == 1:
            session.evaluation_id = str(active[0]["id"])
        self._sync_clock(session)
        with self._lock:
            previous = self._sessions.get(key)
            if (
                previous is not None
                and previous.client.server_url == session.client.server_url
                and (
                    previous.session_id == session.session_id
                    # A pasted session validates the token, not the supplied display name.
                    or (
                        not previous.adopted
                        and not session.adopted
                        and previous.username == session.username
                    )
                )
            ):
                # Share reservations and late verdicts, never credentials or old permissions.
                session.avs_submitted_videos = previous.avs_submitted_videos
                session.avs_rejected_shots = previous.avs_rejected_shots
                session.avs_in_flight = previous.avs_in_flight
            self._sessions[key] = session
        return self.state(contestant=key)

    def logout(self, *, contestant: str | None = None) -> dict[str, Any]:
        key = normalize_contestant(contestant)
        with self._lock:
            session = self._sessions.pop(key, None)
        if session:
            try:
                session.client.logout(session.session_id)
            except DresError:
                pass  # The local session is cleared either way.
        return self.state(contestant=key)

    def _require(self, contestant: str | None = None) -> _Session:
        key = normalize_contestant(contestant)
        with self._lock:
            session = self._sessions.get(key)
            if session is None:
                raise PermissionError("not connected to DRES")
            return session

    def refresh(self, *, contestant: str | None = None) -> dict[str, Any]:
        key = normalize_contestant(contestant)
        session = self._require(key)
        evaluations = session.client.evaluations(session.session_id)
        with self._lock:
            session.evaluations = evaluations
            selected = next((e for e in evaluations if e["id"] == session.evaluation_id), None)
            if selected is None or selected.get("status") == "TERMINATED":
                active = [e["id"] for e in evaluations if e.get("status") == "ACTIVE"]
                session.evaluation_id = str(active[0]) if len(active) == 1 else None
                session.evaluation_state = None
        return self.state(contestant=key)

    def select(self, evaluation_id: str, *, contestant: str | None = None) -> dict[str, Any]:
        key = normalize_contestant(contestant)
        session = self._require(key)
        if not any(e.get("id") == evaluation_id for e in session.evaluations):
            raise ValueError("unknown evaluation")
        with self._lock:
            if session.evaluation_id != evaluation_id:
                session.evaluation_state = None
            session.evaluation_id = evaluation_id
        return self.state(contestant=key)

    def current_task(self, *, contestant: str | None = None) -> dict[str, Any] | None:
        session = self._require(contestant)
        if not session.evaluation_id:
            return None
        return session.client.current_task(session.session_id, session.evaluation_id)

    def _update_session_task_state(
        self,
        session: _Session,
        evaluation_id: str,
        raw_state: dict[str, Any],
    ) -> dict[str, Any]:
        task_status = str(raw_state.get("taskStatus") or "")
        if task_status != "RUNNING" and task_status not in _NON_RUNNING_TASKS:
            task_status = "unknown"
        with self._lock:
            if session.evaluation_id == evaluation_id:
                session.evaluation_state = {**raw_state, "taskStatus": task_status}
        return {
            "evaluation_id": evaluation_id,
            "evaluationStatus": raw_state.get("evaluationStatus"),
            "taskId": raw_state.get("taskId"),
            "taskStatus": task_status,
            "taskTemplateId": raw_state.get("taskTemplateId"),
            "timeLeft": raw_state.get("timeLeft"),
            "timeElapsed": raw_state.get("timeElapsed"),
            "running": None if task_status == "unknown" else task_status == "RUNNING",
            "clock_skew_ms": session.clock_skew_ms,
        }

    def _avs_task_key(
        self,
        session: _Session,
        evaluation_id: str,
        state: Mapping[str, Any] | None,
    ) -> tuple[str, str] | None:
        """Bind one submission to a freshly identified task, never an old UI selection."""
        task_id = str((state or {}).get("taskId") or "").strip()
        if not task_id:
            template_id = str((state or {}).get("taskTemplateId") or "").strip()
            if template_id:
                task_id = f"template-id:{template_id}"
            else:
                try:
                    current = session.client.current_task(session.session_id, evaluation_id)
                except DresError as error:
                    if error.status == 401:
                        raise
                    return None
                name = str((current or {}).get("name") or "").strip()
                if not name:
                    return None
                task_id = f"template:{name}"
        return evaluation_id, task_id

    def evaluation_state(
        self,
        evaluation_id: str | None = None,
        *,
        contestant: str | None = None,
    ) -> dict[str, Any] | None:
        """Poll ``GET /api/v2/evaluation/{id}/state`` and expose ``taskStatus`` and ``timeLeft``."""
        session = self._require(contestant)
        target_id = evaluation_id or session.evaluation_id
        if not target_id:
            return None
        raw = session.client.evaluation_state(session.session_id, target_id)
        return self._update_session_task_state(session, target_id, raw)

    def reset_avs_history(self, *, contestant: str | None = None) -> None:
        """Clear locally remembered AVS shots and videos for a contestant session."""
        session = self._require(contestant)
        with self._lock:
            session.avs_submitted_videos.clear()
            session.avs_rejected_shots.clear()

    # ---- answers & submission ------------------------------------------------
    def resolve(self, reference: Mapping[str, Any]) -> ResolvedFrame:
        frame = resolve_image_frame(self.repository, reference)
        if frame is None:
            raise ValueError("frame is not in the canonical catalog")
        timestamp = getattr(frame, "timestamp_ms", None)
        if isinstance(timestamp, bool) or not isinstance(timestamp, int) or timestamp < 0:
            raise ValueError("frame has no canonical timestamp")
        raw_source = getattr(frame, "source_frame_idx", None)
        source_idx = 0 if raw_source is None else int(raw_source)
        return ResolvedFrame(
            str(reference["batch_id"]),
            frame.video_id,
            source_idx,
            getattr(frame, "keyframe_ordinal", None),
            timestamp,
        )

    def _resolve_avs_candidates(self, request: DresAnswerRequest) -> list[ResolvedFrame]:
        references = list(request.frames)
        if not references and request.frame is not None:
            references = [request.frame]
        if not references:
            raise ValueError("choose at least one frame to submit")
        return [self.resolve(item.model_dump()) for item in references]

    def build_submissions(
        self,
        request: DresAnswerRequest,
        *,
        seen_videos: set[tuple[str, str]] | None = None,
    ) -> tuple[list[tuple[ResolvedFrame | None, dict[str, Any], str]], list[str]]:
        """Prepare one or more ``ApiClientSubmission`` bodies and any skipped duplicate videos."""
        if request.task == "trake":
            if not self.trake_enabled:
                raise ValueError("TRAKE is disabled in the vbs2027 DRES profile")
            frames = [self.resolve(item.model_dump()) for item in request.frames]
            answer = trake_answer(frames, self.formats)
            indices = ", ".join(str(f.source_frame_idx) for f in frames)
            summary = f"TRAKE {frames[0].video_id}: frames {indices}"
            return [(None, submission_body([answer]), summary)], []

        if request.task == "avs":
            resolved = self._resolve_avs_candidates(request)
            unique, skipped = deduplicate_avs_frames(
                resolved,
                seen_videos=seen_videos,
                collection_resolver=self.collection_for,
            )
            prepared = [
                (
                    frame,
                    submission_body([avs_answer(frame, self.collection_for(frame))]),
                    f"AVS {frame.video_id} at {_clock(frame.time_ms)} ({frame.time_ms} ms)",
                )
                for frame in unique
            ]
            return prepared, skipped

        if request.task == "qa":
            from src.contracts import QACompetitionSpec

            text = clean_answer(request.answer or "")
            spec_id = self.settings.get("qa_answer_spec")
            if spec_id and self.profile != "vbs2027":
                text = QACompetitionSpec.for_spec_id(str(spec_id)).normalize_answer(text)
            frame = self.resolve(request.frame.model_dump()) if request.frame is not None else None
            answer = qa_answer(frame, text, self.formats)
            if frame is not None:
                summary = (
                    f"Q&A “{text}” at {frame.video_id} "
                    f"{_clock(frame.time_ms)} ({frame.time_ms} ms)"
                )
            else:
                summary = f"Q&A “{text}”"
            return [(frame, submission_body([answer]), summary)], []

        if request.frame is None:
            raise ValueError("choose a frame to submit")
        frame = self.resolve(request.frame.model_dump())
        answer = kis_answer(frame, self.formats, self.collection_for(frame))
        summary = f"KIS {frame.video_id} at {_clock(frame.time_ms)} ({frame.time_ms} ms)"
        return [(frame, submission_body([answer]), summary)], []

    def build(
        self,
        request: DresAnswerRequest,
        *,
        contestant: str | None = None,
    ) -> tuple[dict[str, Any], str]:
        """Return the first preview body and summary without consulting a live session."""
        preview = self.preview(request, contestant=contestant)
        return preview["body"], preview["summary"]

    def preview(
        self,
        request: DresAnswerRequest,
        *,
        contestant: str | None = None,
    ) -> dict[str, Any]:
        """Resolve once offline. Only confirmation can know the current AVS task."""
        normalize_contestant(contestant or request.contestant)
        prepared, skipped = self.build_submissions(request)
        _, body, summary = prepared[0]
        response = {"body": body, "summary": summary}
        if request.task == "avs":
            response["bodies"] = [item[1] for item in prepared]
            response["skipped_videos"] = skipped
            if len(prepared) > 1 or skipped:
                extra = f" ({len(skipped)} duplicate video(s) skipped)" if skipped else ""
                response["summary"] = f"AVS {len(prepared)} shot(s) ready{extra}: {summary}"
        return response

    def submit(
        self,
        request: DresAnswerRequest,
        *,
        contestant: str | None = None,
    ) -> dict[str, Any]:
        key = normalize_contestant(contestant or request.contestant)
        session = self._require(key)
        evaluation_id = request.evaluation_id or session.evaluation_id
        if not evaluation_id:
            raise ValueError("choose an evaluation first")

        # Validate request shape and canonical frames before polling or submitting.
        initial_prepared, skipped_videos = self.build_submissions(request)

        state_meta: dict[str, Any] = {}
        polled: dict[str, Any] | None = None
        if self.require_running_task:
            if evaluation_id not in session.state_forbidden:
                try:
                    # A concurrent login must not poll a different account for this submit.
                    raw = session.client.evaluation_state(session.session_id, evaluation_id)
                    polled = self._update_session_task_state(session, evaluation_id, raw)
                except DresError as error:
                    # The gate is a convenience: DRES itself answers 400 when no task runs.
                    # Never let an unavailable state endpoint block a competition submission.
                    if error.status == 401:
                        raise
                    if error.status == 403:
                        with self._lock:
                            session.state_forbidden.add(evaluation_id)
                    state_meta = {"gate": "unavailable", "gate_error": error.description}
            else:
                state_meta = {"gate": "unavailable"}
            if polled is not None:
                state_meta = {
                    "task_status": polled["taskStatus"],
                    "time_left": polled["timeLeft"],
                }
                if polled["running"] is False:
                    first_body = initial_prepared[0][1]
                    first_summary = initial_prepared[0][2]
                    blocked_response: dict[str, Any] = {
                        "status": "no_running_task",
                        "accepted": False,
                        "pending": False,
                        "filtered": False,
                        "relogin_required": False,
                        "should_resubmit": True,
                        "is_error": True,
                        "blocked": True,
                        "verdict": None,
                        "description": f"Task is not running (status: {polled['taskStatus']})",
                        "http_status": None,
                        "summary": first_summary,
                        "body": first_body,
                        **state_meta,
                    }
                    self._append_log(
                        {
                            "time": round(time.time(), 3),
                            "profile": self.profile,
                            "contestant": key,
                            "evaluation_id": evaluation_id,
                            "username": session.username,
                            "task": request.task,
                            "summary": first_summary,
                            "body": first_body,
                            "blocked": True,
                            "result": blocked_response,
                        }
                    )
                    return blocked_response

        def send_one(body: dict[str, Any], summary: str) -> dict[str, Any]:
            started = time.time()
            error: DresError | None = None
            try:
                raw_result = session.client.submit(session.session_id, evaluation_id, body)
                http_status = int(raw_result.get("http_status", 200))
            except DresError as caught:
                error = caught
                http_status = caught.status
                raw_result = {
                    "status": False,
                    "description": caught.description,
                    "http_status": caught.status,
                }
            classified = classify_submission(http_status, raw_result)
            record = {
                "time": round(started, 3),
                "profile": self.profile,
                "contestant": key,
                "evaluation_id": evaluation_id,
                "username": session.username,
                "task": request.task,
                "summary": summary,
                "body": body,
                "classification": classified["status"],
                "result": raw_result,
            }
            self._append_log(record)
            if error is not None and error.status in {401, 404} and not (
                request.task == "avs" and len(initial_prepared) > 1
            ):
                # Preserve the single-submit HTTP contract. A batch needs every shot's reply.
                raise error
            return {
                **classified,
                "blocked": False,
                "summary": summary,
                "body": body,
                **state_meta,
            }

        if request.task != "avs":
            _, body, summary = initial_prepared[0]
            return send_one(body, summary)

        task_key = self._avs_task_key(session, evaluation_id, polled)
        task_id = task_key[1] if task_key else None
        submissions: list[dict[str, Any]] = []
        unsent_videos: list[str] = []
        for index, (frame, body, summary) in enumerate(initial_prepared):
            assert frame is not None
            video_key = (self.collection_for(frame) or "", frame.video_id)
            shot_key = (*video_key, frame.time_ms)
            reservation = (evaluation_id, task_id, *video_key)
            # Reserve only this video. No lock is held across the network request.
            with self._lock:
                if reservation in session.avs_in_flight or (
                    task_key is not None
                    and (
                        video_key in session.avs_submitted_videos.get(task_key, ())
                        or shot_key in session.avs_rejected_shots.get(task_key, ())
                    )
                ):
                    skipped_videos.append(frame.video_id)
                    continue
                session.avs_in_flight.add(reservation)
            try:
                item = send_one(body, summary)
                if task_key is not None:
                    with self._lock:
                        if item["status"] in {"correct", "pending"}:
                            session.avs_submitted_videos.setdefault(task_key, set()).add(video_key)
                        elif item["status"] in {"wrong", "filtered"}:
                            session.avs_rejected_shots.setdefault(task_key, set()).add(shot_key)
            finally:
                with self._lock:
                    session.avs_in_flight.discard(reservation)
            submissions.append(item)
            if item["status"] in {"no_running_task", "relogin_required", "not_found"}:
                # The task, session or evaluation has ended. Do not invent replies for the tail.
                unsent_videos = [
                    f.video_id for f, _, _ in initial_prepared[index + 1 :] if f is not None
                ]
                break

        if not submissions:
            return {
                "status": "filtered",
                "accepted": False,
                "pending": False,
                "filtered": True,
                "relogin_required": False,
                "should_resubmit": False,
                "is_error": False,
                "blocked": False,
                "verdict": None,
                "description": (
                    f"AVS shot already attempted or video reserved: {', '.join(skipped_videos)}"
                ),
                "http_status": None,
                "summary": f"AVS skipped {len(skipped_videos)} duplicate shot(s)",
                "body": None,
                "submissions": [],
                "skipped_videos": skipped_videos,
                **state_meta,
            }

        if len(submissions) == 1 and not unsent_videos:
            return {
                **submissions[0],
                "submissions": submissions,
                "skipped_videos": skipped_videos,
            }

        batch_summary = _avs_batch_summary(submissions, len(skipped_videos), len(unsent_videos))
        unconfirmed = [item for item in submissions if item["is_error"]]
        if unconfirmed:
            # Never let another failure hide a lost reply and invite a blind resend.
            failure = next((s for s in unconfirmed if s["status"] == "unknown"), unconfirmed[0])
            return {
                **failure,
                "relogin_required": any(s["relogin_required"] for s in unconfirmed),
                "summary": batch_summary,
                "body": submissions[0]["body"],
                "submissions": submissions,
                "skipped_videos": skipped_videos,
                "unsent_videos": unsent_videos,
            }
        dominant = submissions[-1]
        for candidate_status in ("correct", "pending", "wrong", "undecidable"):
            found = next((s for s in submissions if s["status"] == candidate_status), None)
            if found is not None:
                dominant = found
                break
        return {
            **dominant,
            "accepted": any(s["accepted"] for s in submissions),
            "pending": any(s["pending"] for s in submissions),
            "filtered": all(s["filtered"] for s in submissions),
            "summary": batch_summary,
            "body": submissions[0]["body"],
            "submissions": submissions,
            "skipped_videos": skipped_videos,
        }

    # ---- asynchronous result & interaction logging ---------------------------
    def _enqueue_log(self, task_fn: Callable[[], None], *, wait_seconds: float = 0.0) -> None:
        with self._lock:
            if self._log_executor is None:
                self._log_executor = ThreadPoolExecutor(
                    max_workers=2,
                    thread_name_prefix="dres-log",
                )
            future = self._log_executor.submit(_safe_log_call, task_fn)
            self._pending_logs.add(future)
        future.add_done_callback(self._discard_pending_log)
        if wait_seconds > 0:
            try:
                future.result(timeout=wait_seconds)
            except TimeoutError:
                pass

    def _discard_pending_log(self, future: Future[None]) -> None:
        with self._lock:
            self._pending_logs.discard(future)

    def flush_logs(self, timeout: float = 2.0) -> None:
        """Wait up to ``timeout`` seconds for queued background DRES logs to finish."""
        deadline = time.monotonic() + max(0.0, timeout)
        with self._lock:
            pending = list(self._pending_logs)
        for future in pending:
            remaining = max(0.0, deadline - time.monotonic())
            try:
                future.result(timeout=remaining)
            except TimeoutError:
                break

    def log_results(
        self,
        query: str,
        frames: Sequence[Mapping[str, Any]],
        *,
        events: Sequence[Mapping[str, Any]] | None = None,
        sort_type: str = "score",
        result_set_availability: str = "top",
        evaluation_id: str | None = None,
        contestant: str | None = None,
        wait_seconds: float = 0.0,
    ) -> bool:
        """Queue a VBS ``QueryResultLog`` on a small background pool; never blocks submission."""
        if not self.log_results_enabled:
            return False
        session = self._require(contestant)
        target_id = evaluation_id or session.evaluation_id
        if not target_id:
            return False
        now = self._server_now_ms(session)
        resolved_results: list[tuple[ResolvedFrame, str | None]] = []
        for item in frames[:100]:
            try:
                frame = self.resolve(item)
            except (ValueError, KeyError, TypeError):
                continue
            resolved_results.append((frame, self.collection_for(frame)))
        raw_events: Sequence[Mapping[str, Any]] = (
            events
            if events
            else [{"timestamp": now, "category": "TEXT", "type": "query", "value": query[:1000]}]
        )
        payload = query_result_log(
            timestamp_ms=now,
            results=resolved_results,
            events=raw_events,
            sort_type=sort_type,
            result_set_availability=result_set_availability,
        )
        client = session.client
        session_token = session.session_id
        self._enqueue_log(
            lambda: client.log_results(session_token, target_id, payload),
            wait_seconds=wait_seconds,
        )
        return True

    def log_query(
        self,
        events: Sequence[Mapping[str, Any]],
        *,
        timestamp_ms: int | None = None,
        evaluation_id: str | None = None,
        contestant: str | None = None,
        wait_seconds: float = 0.0,
    ) -> bool:
        """Queue a VBS ``QueryEventLog`` asynchronously to ``POST /api/v2/log/query/{id}``."""
        if not self.log_queries_enabled:
            return False
        session = self._require(contestant)
        target_id = evaluation_id or session.evaluation_id
        if not target_id:
            return False
        now = self._server_now_ms(session) if timestamp_ms is None else int(timestamp_ms)
        payload = query_event_log(events, timestamp_ms=now)
        client = session.client
        session_token = session.session_id
        self._enqueue_log(
            lambda: client.log_query(session_token, target_id, payload),
            wait_seconds=wait_seconds,
        )
        return True

    def _append_log(self, record: Mapping[str, Any]) -> None:
        try:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.log_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        except OSError:
            pass  # Logging must never block a competition submission.


def _safe_log_call(task_fn: Callable[[], None]) -> None:
    try:
        task_fn()
    except (DresError, OSError):
        pass  # Telemetry logging must never interrupt retrieval or submission.


def _secret(env_name: Any) -> str:
    import os

    from dotenv import dotenv_values

    if not isinstance(env_name, str) or not env_name:
        return ""
    value = os.environ.get(env_name)
    if not value:
        path = PROJECT_ROOT / ".env"
        value = dotenv_values(path).get(env_name) if path.is_file() else None
    return str(value or "").strip()


def _clock(ms: int) -> str:
    seconds = ms // 1000
    return f"{seconds // 60}:{seconds % 60:02d}"


def _evaluation_summary(item: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "id": item.get("id"),
        "name": item.get("name"),
        "status": item.get("status"),
        "type": item.get("type"),
        "tasks": [
            t.get("name") for t in item.get("taskTemplates", []) if isinstance(t, dict)
        ][:200],
    }


class FrameReference(BaseModel):
    model_config = ConfigDict(extra="ignore")
    batch_id: str = Field(min_length=1, max_length=128)
    video_id: str = Field(min_length=1, max_length=128)
    source_frame_idx: int | None = Field(default=None, ge=0, strict=True)
    keyframe_ordinal: int | None = Field(default=None, ge=1, strict=True)

    @field_validator("batch_id", "video_id")
    @classmethod
    def identifier(cls, value: str) -> str:
        if not _VIDEO.fullmatch(value):
            raise ValueError("invalid identifier")
        return value


class DresAnswerRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    task: Task = "kis"
    frame: FrameReference | None = None
    frames: list[FrameReference] = Field(default_factory=list, max_length=100)
    answer: str | None = Field(default=None, max_length=1000)
    evaluation_id: str | None = Field(default=None, max_length=128)
    contestant: str | None = Field(default=None, max_length=64)


class DresLoginRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    server_url: str = Field(default="", max_length=512)
    username: str = Field(default="", max_length=256)
    password: str = Field(default="", max_length=1024)
    session_id: str = Field(default="", max_length=256)
    contestant: str | None = Field(default=None, max_length=64)


class DresSelectRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    evaluation_id: str = Field(min_length=1, max_length=128)
    contestant: str | None = Field(default=None, max_length=64)


class DresQueryEventModel(BaseModel):
    model_config = ConfigDict(extra="forbid")
    category: QueryEventCategory = "TEXT"
    type: str = Field(min_length=1, max_length=128)
    value: str = Field(default="", max_length=4096)
    timestamp: int | None = Field(default=None, ge=0, strict=True)


class DresLogRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    query: str = Field(min_length=1, max_length=8192)
    frames: list[FrameReference] = Field(default_factory=list, max_length=100)
    events: list[DresQueryEventModel] = Field(default_factory=list, max_length=100)
    sort_type: str = Field(default="score", min_length=1, max_length=128)
    result_set_availability: str = Field(default="top", min_length=1, max_length=128)
    evaluation_id: str | None = Field(default=None, max_length=128)
    contestant: str | None = Field(default=None, max_length=64)


class DresQueryLogRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    events: list[DresQueryEventModel] = Field(min_length=1, max_length=100)
    timestamp: int | None = Field(default=None, ge=0, strict=True)
    evaluation_id: str | None = Field(default=None, max_length=128)
    contestant: str | None = Field(default=None, max_length=64)


def _resolve_contestant(
    body_contestant: str | None = None,
    query_contestant: str | None = None,
    header_contestant: str | None = None,
) -> str:
    for candidate in (body_contestant, query_contestant, header_contestant):
        if candidate is not None and str(candidate).strip():
            return normalize_contestant(candidate)
    return "default"


def _http(error: Exception) -> HTTPException:
    if isinstance(error, PermissionError):
        return HTTPException(
            status_code=409,
            detail={"code": "dres_not_connected", "message": "Connect to DRES first."},
        )
    if isinstance(error, DresError):
        if error.status == 401:
            return HTTPException(
                status_code=401,
                detail={
                    "code": "dres_relogin_required",
                    "status": "relogin_required",
                    "relogin_required": True,
                    "message": error.description,
                    "dres_status": 401,
                },
            )
        return HTTPException(
            status_code=502,
            detail={
                "code": "dres_error",
                "message": error.description,
                "dres_status": error.status,
            },
        )
    return HTTPException(
        status_code=422,
        detail={"code": "dres_request_invalid", "message": str(error)},
    )


def install_dres_routes(
    app: Any,
    context: Any,
    *,
    transport: Transport | None = None,
) -> DresService:
    """Expose a same-origin DRES proxy so the browser never handles the session or CORS."""
    service = DresService(
        context.config,
        getattr(context, "artifact_repository", None),
        transport=transport,
    )
    app.state.dres_service = service
    router = APIRouter(prefix="/v1/dres")

    def guarded(action: Callable[[], Any]) -> Any:
        try:
            return action()
        except (PermissionError, DresError, ValueError, KeyError, TypeError) as error:
            raise _http(error) from None

    @router.get("/state")
    def state(
        contestant: str | None = Query(default=None, max_length=64),
        x_dres_contestant: str | None = Header(default=None, alias="X-DRES-Contestant"),
    ) -> dict[str, Any]:
        slot = guarded(lambda: _resolve_contestant(None, contestant, x_dres_contestant))
        return service.state(contestant=slot)

    @router.post("/login")
    def login(
        request: DresLoginRequest,
        contestant: str | None = Query(default=None, max_length=64),
        x_dres_contestant: str | None = Header(default=None, alias="X-DRES-Contestant"),
    ) -> dict[str, Any]:
        return guarded(
            lambda: service.login(
                request.server_url,
                request.username,
                request.password,
                request.session_id,
                contestant=_resolve_contestant(
                    request.contestant, contestant, x_dres_contestant
                ),
            )
        )

    @router.post("/logout")
    def logout(
        contestant: str | None = Query(default=None, max_length=64),
        x_dres_contestant: str | None = Header(default=None, alias="X-DRES-Contestant"),
    ) -> dict[str, Any]:
        slot = guarded(lambda: _resolve_contestant(None, contestant, x_dres_contestant))
        return service.logout(contestant=slot)

    @router.post("/refresh")
    def refresh(
        contestant: str | None = Query(default=None, max_length=64),
        x_dres_contestant: str | None = Header(default=None, alias="X-DRES-Contestant"),
    ) -> dict[str, Any]:
        return guarded(
            lambda: service.refresh(
                contestant=_resolve_contestant(None, contestant, x_dres_contestant)
            )
        )

    @router.post("/evaluation")
    def select(
        request: DresSelectRequest,
        contestant: str | None = Query(default=None, max_length=64),
        x_dres_contestant: str | None = Header(default=None, alias="X-DRES-Contestant"),
    ) -> dict[str, Any]:
        return guarded(
            lambda: service.select(
                request.evaluation_id,
                contestant=_resolve_contestant(
                    request.contestant, contestant, x_dres_contestant
                ),
            )
        )

    @router.get("/evaluation/state")
    def evaluation_state(
        evaluation_id: str | None = Query(default=None, max_length=128),
        contestant: str | None = Query(default=None, max_length=64),
        x_dres_contestant: str | None = Header(default=None, alias="X-DRES-Contestant"),
    ) -> dict[str, Any]:
        slot = guarded(lambda: _resolve_contestant(None, contestant, x_dres_contestant))
        return {"state": guarded(lambda: service.evaluation_state(evaluation_id, contestant=slot))}

    @router.get("/time")
    def server_time(
        contestant: str | None = Query(default=None, max_length=64),
        x_dres_contestant: str | None = Header(default=None, alias="X-DRES-Contestant"),
    ) -> dict[str, Any]:
        slot = guarded(lambda: _resolve_contestant(None, contestant, x_dres_contestant))
        return guarded(lambda: service.sync_clock(contestant=slot))

    @router.get("/task")
    def task(
        contestant: str | None = Query(default=None, max_length=64),
        x_dres_contestant: str | None = Header(default=None, alias="X-DRES-Contestant"),
    ) -> dict[str, Any]:
        slot = guarded(lambda: _resolve_contestant(None, contestant, x_dres_contestant))
        current = guarded(lambda: service.current_task(contestant=slot))
        eval_state: dict[str, Any] | None = None
        try:
            eval_state = service.evaluation_state(contestant=slot)
        except DresError as error:
            if error.status == 401:
                raise _http(error) from None
        return {
            "task": current,
            "state": eval_state,
            "time_left": eval_state.get("timeLeft") if eval_state else None,
        }

    @router.post("/preview")
    def preview(
        request: DresAnswerRequest,
        contestant: str | None = Query(default=None, max_length=64),
        x_dres_contestant: str | None = Header(default=None, alias="X-DRES-Contestant"),
    ) -> dict[str, Any]:
        slot = guarded(
            lambda: _resolve_contestant(request.contestant, contestant, x_dres_contestant)
        )
        return guarded(lambda: service.preview(request, contestant=slot))

    @router.post("/submit")
    def submit(
        request: DresAnswerRequest,
        contestant: str | None = Query(default=None, max_length=64),
        x_dres_contestant: str | None = Header(default=None, alias="X-DRES-Contestant"),
    ) -> dict[str, Any]:
        return guarded(
            lambda: service.submit(
                request,
                contestant=_resolve_contestant(
                    request.contestant, contestant, x_dres_contestant
                ),
            )
        )

    @router.post("/log")
    def log(
        request: DresLogRequest,
        contestant: str | None = Query(default=None, max_length=64),
        x_dres_contestant: str | None = Header(default=None, alias="X-DRES-Contestant"),
    ) -> dict[str, Any]:
        slot = guarded(
            lambda: _resolve_contestant(request.contestant, contestant, x_dres_contestant)
        )
        sent = guarded(
            lambda: service.log_results(
                request.query,
                [f.model_dump() for f in request.frames],
                events=[e.model_dump(exclude_none=True) for e in request.events] or None,
                sort_type=request.sort_type,
                result_set_availability=request.result_set_availability,
                evaluation_id=request.evaluation_id,
                contestant=slot,
                wait_seconds=0.02,
            )
        )
        return {"sent": sent}

    @router.post("/log/query")
    def log_query(
        request: DresQueryLogRequest,
        contestant: str | None = Query(default=None, max_length=64),
        x_dres_contestant: str | None = Header(default=None, alias="X-DRES-Contestant"),
    ) -> dict[str, Any]:
        slot = guarded(
            lambda: _resolve_contestant(request.contestant, contestant, x_dres_contestant)
        )
        sent = guarded(
            lambda: service.log_query(
                [e.model_dump(exclude_none=True) for e in request.events],
                timestamp_ms=request.timestamp,
                evaluation_id=request.evaluation_id,
                contestant=slot,
                wait_seconds=0.02,
            )
        )
        return {"sent": sent}

    app.include_router(router)
    return service
