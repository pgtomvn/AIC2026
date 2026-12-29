"""Local browser transport and inspectable, optional graph retrieval.

No model, artifact, or service is opened at import or construction time.
"""

from __future__ import annotations

import json
import re
import threading
import time
import unicodedata
from collections.abc import Callable, Iterable
from concurrent.futures import Future
from functools import partial
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

from fastapi import APIRouter, Header, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator

from src import PROJECT_ROOT
from src.frame_text_api import install_frame_text_route
from src.graph.vbs_timeline import BATCHES as VBS_BATCHES
from src.graph.vbs_timeline import NoDetections, TimelineGraph
from src.ingest.frame_identity import image_identity, resolve_image_frame
from src.search_timing import SearchTimingMiddleware, record_duration, timed

_IDENTIFIER = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}\Z")


def _fold(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", text.lower())
                   if unicodedata.category(c) != "Mn").replace("đ", "d")


class AssistantRequest(BaseModel):
    """One chat message; answering still uses the verified QA workflow."""

    model_config = ConfigDict(extra="forbid")
    message: str = Field(min_length=1, max_length=8192)
    graph_mode: bool = False
    context_query: str = Field(default="", max_length=8192)
    context_entities: list[str] = Field(default_factory=list, max_length=24)
    has_frame: bool = False

    @field_validator("message")
    @classmethod
    def nonblank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("message is empty")
        return value.strip()

    @field_validator("context_entities")
    @classmethod
    def short_entities(cls, values: list[str]) -> list[str]:
        return [" ".join(v.split())[:64] for v in values if v.strip()]


INTENTS = ("video_search", "question_answering", "search_assistance")
GRAPH_ROUTES = ("topic", "object", "conventional")

_ASSISTANCE_CUES = (
    "help me search", "how to search", "search tips", "suggest", "goi y", "huong dan tim",
    "cach tim", "giup toi tim", "tro giup", "nen tim", "viet lai truy van",
)
_QUESTION_CUES = (
    "bao nhieu", "may nguoi", "may con", "mau gi", "la gi", "la ai", "ten gi", "o dau",
    "khi nao", "how many", "what color", "what colour", "who is", "what is", "which ",
    "where is", "when ", "co phai", "hay khong", "khong?",
)
_TEMPORAL_CUES = (
    "sau do", "truoc khi", "sau khi", "tiep theo", "tiep den", "roi ", "then ", "before ",
    "after ", "narrat", "loi noi", "thuyet minh", "noi ve", "noi rang", "phat bieu",
    "ke ve", "gioi thieu", "transcript", "mc ", "phong vien", "ban tin", "said", "says",
)
_OBJECT_CUES = (
    "ben trai", "ben phai", "phia tren", "phia duoi", "ben canh", "ben trong", "dang sau",
    "phia truoc", "left of", "right of", "next to", "in front of", "behind", "above",
    "below", "under", "wearing", "holding", "mac ao", "cam ", "deo ", "doi mu",
    "bao nhieu", "how many", "mau gi", "what color", "what colour",
)
# Matched on accented text: folding merges words such as "nấu" (cook) and "nâu" (brown).
_COUNT_OR_COLOR = re.compile(
    r"(?<!\w)(?:\d+|một|hai|ba|bốn|năm|sáu|bảy|tám|chín|mười|two|three|four|five|six)\s+"
    r"(?:người|con|chiếc|cái|quả|trái|people|persons|men|women|cars|dogs|cats)(?!\w)"
    r"|(?<!\w)(?:đỏ|xanh|vàng|trắng|đen|hồng|tím|nâu|xám|red|blue|green|yellow|white|black|pink)(?!\w)"
)


def _has(folded: str, cues: tuple[str, ...]) -> bool:
    return any(cue in folded for cue in cues)


def graph_route(message: str) -> tuple[str, str]:
    """Pick the graph that can hold evidence for the message.

    Event order and narration live in the ASR topic graph; entities, counts, attributes,
    and spatial relations live in the frame object graph.  Descriptive scenes, even ones that
    name objects, default to the topic graph because detections cover a closed vocabulary.
    """
    folded = " " + _fold(message) + " "
    if _has(folded, _TEMPORAL_CUES):
        return "topic", "temporal_or_narrated"
    accented = " ".join(unicodedata.normalize("NFC", message).casefold().split())
    if _has(folded, _OBJECT_CUES) or _COUNT_OR_COLOR.search(accented):
        return "object", "entity_attribute_or_relation"
    return "topic", "descriptive_scene"


def _suggestions(message: str, entities: list[str]) -> list[str]:
    seen = {_fold(message)}
    picked = []
    for name in entities:
        if _fold(name) not in seen and len(picked) < 4:
            picked.append(name)
            seen.add(_fold(name))
    return picked


def route_message(message: str, graph_mode: bool = False,
                  entities: list[str] | None = None) -> dict[str, Any]:
    """Return a deterministic VI/EN intent and an editable graph route."""
    folded = " " + _fold(message) + " "
    assistance = _has(folded, _ASSISTANCE_CUES)
    question = message.rstrip().endswith("?") or _has(folded, _QUESTION_CUES)
    intent = "search_assistance" if assistance else "question_answering" if question else "video_search"
    mode, reason = graph_route(message) if graph_mode else ("conventional", "graph_mode_off")
    return {"intent": intent, "mode": mode, "query": message, "question": message,
            "suggestions": _suggestions(message, entities or []),
            "message": _ASSISTANT_REPLIES[intent], "router": "rules", "reason": reason}


_ASSISTANT_REPLIES = {
    "search_assistance": "Describe the main scene first, then add an object, a spoken phrase, or "
                         "what happens next as a Stage 2 refinement.",
    "question_answering": "Answering from the selected frame.",
    "video_search": "Searching for the described moment.",
}

_LLM_PROMPT = """You route messages for a Vietnamese news-video retrieval system.
Return only JSON: {"intent": "...", "route": "...", "search_query": "...", "question": "..."}
intent: "video_search" (find a moment), "question_answering" (a question about what a frame shows),
or "search_assistance" (the user asks how to search or wants query suggestions).
route: "topic" for event order, speech, narration, or what someone says; "object" for visible
objects, counts, colors, clothing, or spatial relations; "conventional" otherwise.
search_query: a short Vietnamese description of the scene to retrieve, without question words.
question: the question to answer about the frame, or "" if not a question."""


def _ollama_url(settings: dict[str, Any]) -> str | None:
    import os

    url = os.environ.get(settings.get("url_env", "OLLAMA_URL")) or settings.get("url", "http://127.0.0.1:11434")
    return url.rstrip("/") if url.startswith(("http://127.0.0.1", "http://localhost", "http://[::1]")) else None


def _ollama_options(settings: dict[str, Any], **extra: Any) -> dict[str, Any]:
    """Options matching the Visual Q&A reasoner, so Ollama never reloads the shared model."""
    options: dict[str, Any] = {"temperature": 0, "num_ctx": int(settings.get("num_ctx", 4096)), **extra}
    if settings.get("execution_mode") == "cpu":
        # Mirrors OllamaQwenReasoner's CPU profile.
        options.update(num_ctx=min(options["num_ctx"], 2048), num_gpu=0, num_batch=64)
    return options


def llm_route(message: str, settings: dict[str, Any]) -> dict[str, Any] | None:
    """Ask the local Ollama model for intent and a rewritten query; None on any failure."""
    import urllib.error
    import urllib.request

    url = _ollama_url(settings)
    if url is None:
        return None
    body = json.dumps({
        "model": settings["model"], "stream": False, "format": "json",
        "keep_alive": settings.get("keep_alive", "15m"),
        "options": _ollama_options(settings, num_predict=96),
        "messages": [{"role": "system", "content": _LLM_PROMPT}, {"role": "user", "content": message}],
    }).encode("utf-8")
    request = urllib.request.Request(url + "/api/chat", data=body,
                                     headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=float(settings.get("timeout_seconds", 8))) as response:
            content = json.loads(response.read().decode("utf-8"))["message"]["content"]
        value = json.loads(content)
    except (OSError, urllib.error.URLError, ValueError, KeyError, TypeError):
        return None
    if not isinstance(value, dict) or value.get("intent") not in INTENTS:
        return None
    route = value.get("route") if value.get("route") in GRAPH_ROUTES else None
    query = value.get("search_query")
    question = value.get("question")
    return {"intent": value["intent"], "route": route,
            "query": " ".join(query.split())[:512] if isinstance(query, str) and query.strip() else None,
            "question": " ".join(question.split())[:512] if isinstance(question, str) and question.strip() else None}


def assistant_reply(request: AssistantRequest, config: dict[str, Any]) -> dict[str, Any]:
    """Interpret one chat message; the LLM is optional and rules are the fallback."""
    result = route_message(request.message, request.graph_mode, request.context_entities)
    settings = config.get("assistant", {})
    if settings.get("router", "rules") not in {"auto", "llm"}:
        return result
    # Rules answer instantly. In "auto" the model is consulted only for a question with no
    # frame in view, where it must split the scene to search for from the question to ask.
    if settings.get("router") == "auto" and not (
            result["intent"] == "question_answering" and not request.has_frame):
        return result
    ollama = {**config.get("services", {}).get("ollama_vlm", {}), **settings}
    if not ollama.get("model"):
        return result
    decided = llm_route(request.message, ollama)
    if decided is None:
        return result
    result.update(intent=decided["intent"], router="llm", message=_ASSISTANT_REPLIES[decided["intent"]])
    if decided["query"]:
        result["query"] = decided["query"]
    if decided["question"]:
        result["question"] = decided["question"]
    if request.graph_mode and decided["route"] in {"topic", "object"}:
        result.update(mode=decided["route"], reason="llm_route")
    return result


class VlmPrewarm:
    """Load the local VLM in the background so the first question is answered quickly.

    The first Ollama request loads ~3 GB of weights and, on Vulkan, compiles shaders; that
    takes up to a minute on the laptop. Nothing runs until :meth:`trigger` is called.
    """

    def __init__(self, config: dict[str, Any]) -> None:
        self.settings = dict(config.get("services", {}).get("ollama_vlm", {}) or {})
        self.enabled = bool(config.get("assistant", {}).get("prewarm_vlm", True))
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._warmed_at = 0.0
        self.state = "idle"

    def trigger(self) -> str:
        with self._lock:
            if not self.enabled or not self.settings.get("model") or _ollama_url(self.settings) is None:
                self.state = "skipped"
            elif self._thread is not None and self._thread.is_alive():
                pass
            elif time.monotonic() - self._warmed_at > 600 or self.state != "warm":
                self.state = "warming"
                self._thread = threading.Thread(target=self._run, name="vlm-prewarm", daemon=True)
                self._thread.start()
            return self.state

    def _run(self) -> None:
        import base64
        import io
        import urllib.request

        try:
            from PIL import Image

            buffer = io.BytesIO()
            Image.new("RGB", (64, 64), "white").save(buffer, format="JPEG")
            body = json.dumps({
                "model": self.settings["model"], "stream": False,
                "keep_alive": self.settings.get("keep_alive", "15m"),
                "options": _ollama_options(self.settings, num_predict=1),
                "messages": [{"role": "user", "content": "OK",
                              "images": [base64.b64encode(buffer.getvalue()).decode("ascii")]}],
            }).encode("utf-8")
            request = urllib.request.Request(f"{_ollama_url(self.settings)}/api/chat", data=body,
                                             headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(request, timeout=180) as response:
                response.read()
            with self._lock:
                self.state, self._warmed_at = "warm", time.monotonic()
        except Exception:  # noqa: BLE001 - a failed warm-up only means a slower first answer
            with self._lock:
                self.state = "failed"


class GraphRequest(BaseModel):
    """Bounded two-stage retrieval with explicit dataset scope."""

    model_config = ConfigDict(extra="forbid")
    query: str = Field(min_length=1, max_length=8192)
    refinement: str = Field(default="", max_length=8192)
    mode: Literal["auto", "topic", "object"] = "auto"
    top_k: int = Field(default=30, ge=1, le=100, strict=True)
    batch_filters: list[str] = Field(default_factory=list, max_length=8)
    video_ids: list[str] = Field(default_factory=list, max_length=100)
    query_id: str = Field(default_factory=lambda: f"graph-{uuid4().hex}", max_length=128)

    @field_validator("query")
    @classmethod
    def nonblank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("query is empty")
        return value.strip()

    @field_validator("batch_filters", "video_ids")
    @classmethod
    def identifiers(cls, values: list[str]) -> list[str]:
        if any(not _IDENTIFIER.fullmatch(v) or v in {".", ".."} for v in values):
            raise ValueError("invalid dataset or video identifier")
        return list(dict.fromkeys(values))


class _FusionGraphRequest(GraphRequest):
    """Internal ranking pass. VBS excerpts are context, not ASR ranking votes."""


class GraphService:
    """Lazy per-runtime artifact cache; artifact replacement invalidates the cache."""

    def __init__(self, context: Any) -> None:
        self.context = context
        self.settings = context.config.get("graph", {})
        root = Path(self.settings.get("root", "data/graphs"))
        self.root = root if root.is_absolute() else PROJECT_ROOT / root
        self._cache: dict[tuple[str, str], tuple[int, Any]] = {}
        self._mvk = TimelineGraph(self.root, "vbs-mvk1")
        self._object_cache: tuple[tuple[int, int], Any] | None = None
        self._refreshing_objects: threading.Thread | None = None
        self._lock = threading.RLock()
        self._fallback_encoder: Any = None

    def _timeline(self, batch: str, mode: str) -> TimelineGraph | None:
        if batch not in VBS_BATCHES or (mode == "object" and batch != "vbs-mvk1"):
            return None
        graph = self._mvk if mode == "object" else TimelineGraph(self.root, batch)
        return graph if graph.path.is_file() else None

    def close(self) -> None:
        """Release the MVK reader and discard any in-flight refresh on shutdown."""
        with self._lock:
            self._refreshing_objects = None
            self._object_cache = None
            self._mvk.close()

    def timeline_context(self, hits: list[dict[str, Any]]) -> dict[str, Any]:
        """Provide browsing context for the first eight videos, independently of ranking."""
        nodes, edges = [], []
        failure = None
        anchors: dict[tuple[str, str], int] = {}
        if self.settings.get("enabled", True):
            for hit in hits:
                if hit.get("batch_id") in VBS_BATCHES and type(hit.get("timestamp_ms")) is int:
                    anchors.setdefault((hit["batch_id"], hit["video_id"]), hit["timestamp_ms"])
                if len(anchors) >= 8:
                    break
            for batch in dict.fromkeys(b for b, _ in anchors):
                try:
                    timeline = self._timeline(batch, "topic")
                    if timeline:
                        local = {v: ms for (b, v), ms in anchors.items() if b == batch}
                        parts, links = timeline.context(local)
                        nodes.extend(parts)
                        edges.extend(links)
                except BlockingIOError:
                    failure = "graph_busy"
                except (OSError, ValueError, TypeError, KeyError):
                    failure = "graph_artifact_incompatible"
        return {"nodes": nodes, "edges": edges, **({"context_only": True} if nodes else {}),
                **({"fallback_reason": failure} if failure else {})}

    def status(self, batches: tuple[str, ...]) -> dict[str, Any]:
        """Report artifact presence without loading models or opening services."""
        return {batch: {mode: {"state": "available" if self.settings.get("enabled", True)
                               and (self._timeline(batch, mode)
                                    or (self.root / batch / mode / "manifest.json").is_file())
                               else "not_provisioned"}
                        for mode in ("topic", "object")} for batch in batches}

    def _read_objects(self) -> Any:
        try:
            graph = self._mvk.objects()
        except NoDetections:
            return None
        if graph.batch_id != self._mvk.batch_id:
            raise ValueError("graph batch mismatch")
        return graph

    def _refresh_objects(self, generation: tuple[int, int]) -> None:
        """Rebuild off the request path and publish only a consistent MVK1 snapshot."""
        try:
            graph = self._read_objects()
            with self._lock:
                if (
                    self._refreshing_objects is threading.current_thread()
                    and self._mvk.object_generation() == generation
                ):
                    self._object_cache = (generation, graph)
        except (OSError, ValueError, KeyError, TypeError):
            # Retry on the next request if the builder temporarily held the database.
            pass

    def _load_objects(self) -> Any:
        with self._lock:
            cached = self._object_cache
            try:
                generation = self._mvk.object_generation()
            except BlockingIOError:
                if cached is None:
                    raise
                generation = cached[0]
            if cached is None:
                graph = self._read_objects()
                self._object_cache = (generation, graph)
            else:
                previous, graph = cached
                worker = self._refreshing_objects
                if previous != generation and (worker is None or not worker.is_alive()):
                    self._refreshing_objects = threading.Thread(
                        target=self._refresh_objects, args=(generation,),
                        name="mvk1-objects", daemon=True,
                    )
                    self._refreshing_objects.start()
            if graph is None:
                raise NoDetections("No indexed MVK1 detections")
            return graph

    def _load(self, batch: str, mode: str) -> Any:
        # The graphs are read-only snapshots. Once acquired, searches and inference
        # should not block unrelated queries, shutdown, or a background MVK refresh.
        with self._lock:
            return self._load_cached(batch, mode)

    def _load_cached(self, batch: str, mode: str) -> Any:
        path = self.root / batch / mode
        timeline = self._timeline(batch, mode)
        if timeline and mode == "object":
            return self._load_objects()
        stamp = (timeline.path if timeline else path / "manifest.json").stat().st_mtime_ns
        cached = self._cache.get((batch, mode))
        if cached and cached[0] == stamp:
            return cached[1]
        if timeline:
            graph = timeline
        elif mode == "topic":
            from src.graph.topic_graph import TopicGraph
            graph = TopicGraph.load(path)
        else:
            from src.graph.object_graph import ObjectGraphIndex
            graph = ObjectGraphIndex.load(path)
        if graph.batch_id != batch:
            raise ValueError("graph batch mismatch")
        self._cache[(batch, mode)] = (stamp, graph)
        return graph

    def _encoder(self) -> Any:
        for channel in getattr(self.context.pipeline, "dense_channels", ()):
            if channel.name == "semantic_text":
                return channel.encoder
        # The semantic text channel may be disabled; the topic graph still needs its encoder.
        model = self.context.config.get("models", {}).get("text")
        if not model:
            raise RuntimeError("topic encoder unavailable")
        with self._lock:
            if self._fallback_encoder is None:
                from src.embedding.text_encoder import VietnameseTextEncoder

                cache = Path(model.get("cache_dir", "models/huggingface"))
                self._fallback_encoder = VietnameseTextEncoder(
                    model["model_name"], revision=model.get("revision"),
                    device=model.get("device", "cpu"), batch_size=int(model.get("batch_size", 16)),
                    cache_dir=cache if cache.is_absolute() else PROJECT_ROOT / cache,
                    local_files_only=True)
            return self._fallback_encoder

    def auto_mode(self, query: str, batches: tuple[str, ...]) -> str:
        """Route by query cues, then prefer a graph that actually exists for these batches."""
        mode, _ = graph_route(query)
        if not self.settings.get("enabled", True):
            return mode
        available = {m for b in batches for m in ("topic", "object")
                     if self._timeline(b, m) or (self.root / b / m / "manifest.json").is_file()}
        if mode not in available and available:
            return next(iter(sorted(available)))
        return mode

    def object_hits(self, text: str, batches: tuple[str, ...], prior_hits: list[dict[str, Any]],
                    limit: int, max_candidates: int) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """Rank frames by satisfied object constraints, conventional candidates first."""
        if not self.settings.get("enabled", True):
            return [], {}
        hits: list[dict[str, Any]] = []
        query_graphs: dict[str, Any] = {}
        for batch in batches:
            try:
                graph = self._load(batch, "object")
            except (OSError, ValueError, KeyError, json.JSONDecodeError):
                continue
            query = graph.parse(text)
            if not query.nodes or len(query.nodes) > 8:
                continue
            if batch in VBS_BATCHES and (query.unverified or not query.edges):
                continue
            count = len(prior_hits)
            prior = {(h["video_id"], h["source_frame_idx"]): 1.0 - i / max(count, 1)
                     for i, h in enumerate(prior_hits) if h.get("batch_id") == batch
                     and isinstance(h.get("source_frame_idx"), int)}
            matches = graph.search(query, limit=limit, prior=prior, max_candidates=max_candidates)
            if batch in VBS_BATCHES:
                matches = [match for match in matches if match["score"] == 1.0]
            for hit in self._hits(batch, matches, "object"):
                hit["fraction"] = hit["fused_score"]
                hits.append(hit)
            query_graphs[batch] = query.to_dict(graph.classes)
        # Equal fractions alternate by per-batch rank, so one batch cannot fill the limit.
        hits.sort(key=lambda h: (-h["fraction"], h["channel_ranks"]["graph_object"]))
        return hits[:limit], query_graphs

    def warm(self, batches: tuple[str, ...]) -> None:
        """Warm the topic encoder only when a usable topic graph was loaded."""
        if not self.settings.get("enabled", True):
            return
        has_topic = False
        for batch in batches:
            for mode in ("topic", "object"):
                try:
                    graph = self._load(batch, mode)
                    has_topic |= mode == "topic" and not isinstance(graph, TimelineGraph)
                except (OSError, ValueError, KeyError, json.JSONDecodeError):
                    pass
        if not has_topic:
            return
        try:
            self._encoder().encode_text(["warm"])
        except Exception:  # noqa: BLE001 - warming is best effort
            pass

    def topic_chain(self, batch: str, topic_id: int, radius: int) -> list[dict[str, Any]]:
        """Return the NEXT chain around a topic for temporal browsing."""
        if not self.settings.get("enabled", True):
            raise FileNotFoundError("disabled")
        graph = self._load(batch, "topic")
        if isinstance(graph, TimelineGraph):
            return [{**t, "id": f"{batch}:{t['id']}"} for t in graph.chain(topic_id, radius)]
        if not 0 <= topic_id < len(graph):
            raise KeyError(topic_id)
        return [{**graph.topic_payload(t.topic_id), "id": f"{batch}:t{t.topic_id}"}
                for t in graph.chain(topic_id, radius, radius)]

    def _hits(
        self, batch: str, matches: Iterable[dict[str, Any]], mode: str
    ) -> list[dict[str, Any]]:
        """Resolve a VBS page in one read. Keep order and duplicate evidence per match."""
        resolve = self._hit
        if batch in VBS_BATCHES:
            matches = list(matches)
            # The bulk repository accepts at most 100 source coordinates. B02 stays ordinal keyed.
            if 2 <= len(matches) <= 100:
                get_frames = getattr(self.context.artifact_repository, "get_frames", None)
                if callable(get_frames):
                    keys = [image_identity({**match, "batch_id": batch})[1:] for match in matches]
                    resolve = partial(self._hit, frames=get_frames(batch, keys))
        return [hit for match in matches if (hit := resolve(batch, match, mode)) is not None]

    def _hit(
        self, batch: str, match: dict[str, Any], mode: str,
        *, frames: dict[tuple[str, int], Any] | None = None,
    ) -> dict[str, Any] | None:
        reference = {"batch_id": batch, "video_id": match["video_id"],
                     "source_frame_idx": match["source_frame_idx"],
                     "keyframe_ordinal": match.get("keyframe_ordinal")}
        if frames is None:
            frame = resolve_image_frame(self.context.artifact_repository, reference)
        else:
            frame = frames.get((match["video_id"], match["source_frame_idx"]))
        if frame is None:
            return None
        if batch in VBS_BATCHES and (match["keyframe_ordinal"] != frame.keyframe_ordinal
                or match.get("timestamp_ms", frame.timestamp_ms) != frame.timestamp_ms):
            return None
        evidence = dict(match.get("evidence", {})) if mode == "object" else {
            key: match.get(key) for key in ("topic_id", "text", "transcript", "start_ms", "end_ms",
                "shot_start", "shot_end", "path", "cosine", "graph_bonus", "entities")}
        evidence["source"] = "detections" if mode == "object" else match.get("evidence_source", "asr")
        return {**reference, "keyframe_ordinal": frame.keyframe_ordinal,
                "timestamp_ms": frame.timestamp_ms, "shot_id": frame.shot_id,
                "fused_score": float(match["score"]), "graph_evidence": evidence,
                "channel_ranks": {f"graph_{mode}": match["rank"]}, "evidence": {}}

    def search(self, request: GraphRequest, batches: tuple[str, ...], mode: str) -> dict[str, Any]:
        """Return graph evidence or a reason to run conventional retrieval."""
        hits: list[dict[str, Any]] = []
        display: dict[str, Any] = {"nodes": [], "edges": []}
        statuses: dict[str, Any] = {}
        for batch in batches:
            reason = note = None
            try:
                if not self.settings.get("enabled", True):
                    raise FileNotFoundError("disabled")
                graph = self._load(batch, mode)
                if isinstance(graph, TimelineGraph):
                    result = {} if isinstance(request, _FusionGraphRequest) else graph.search(
                        " ".join((request.query, request.refinement)),
                        request.top_k, request.video_ids or None)
                elif mode == "topic":
                    encoder = self._encoder()
                    if graph.encoder_fingerprint != encoder.fingerprint:
                        raise ValueError("encoder mismatch")
                    texts = [request.query] + ([request.refinement] if request.refinement.strip() else [])
                    vectors = encoder.encode_text(texts)
                    result = graph.search(vectors[0], vectors[1] if len(texts) > 1 else None,
                                          final_k=request.top_k, video_ids=request.video_ids or None)
                else:
                    result = graph.search_with_evidence(
                        " ".join((request.query, request.refinement)).strip(),
                        limit=request.top_k, video_ids=request.video_ids or None)
                # Partial evidence is still ranked evidence (fraction of constraints met);
                # the note stays visible in the batch status.
                note = result.get("fallback_reason")
                batch_hits = self._hits(batch, result.get("matches", []), mode)
                if not batch_hits:
                    reason = note or "graph_evidence_missing"
                hits.extend(batch_hits)
                display["subgraph_size"] = display.get("subgraph_size", 0) + int(result.get("subgraph_size", 0))
                for node in result.get("nodes", ()):
                    display["nodes"].append({**node, "id": f"{batch}:{node['id']}"})
                for edge in result.get("edges", ()):
                    display["edges"].append({**edge, "source": f"{batch}:{edge['source']}",
                                             "target": f"{batch}:{edge['target']}"})
                if mode == "object":
                    display.setdefault("query_graphs", {})[batch] = result.get("query_graph", {})
            except FileNotFoundError:
                reason = "graph_not_provisioned"
            except BlockingIOError:
                reason = "graph_busy"
            except TimeoutError:
                reason = "graph_timeout"
            except (OSError, ValueError, KeyError, IndexError, TypeError, json.JSONDecodeError):
                reason = "graph_artifact_incompatible"
            except (RuntimeError, ImportError):
                reason = "graph_encoder_unavailable"
            statuses[batch] = {"state": "fallback" if reason else "ready", "reason": reason}
            if not reason and mode == "object" and note:
                statuses[batch]["note"] = note
        # Conventional retrieval takes over only when no batch produced graph evidence;
        # batches without a graph stay listed in batch_statuses.
        reason = None if hits else next((v["reason"] for v in statuses.values() if v["reason"]),
                                        "graph_evidence_missing")
        if mode == "topic":
            # The score scales are local to each artifact. Stable ties follow requested batch order.
            hits.sort(key=lambda hit: hit["channel_ranks"]["graph_topic"])
        else:
            hits.sort(key=lambda hit: (-hit["fused_score"], hit["batch_id"], hit["video_id"], hit["source_frame_idx"]))
        for rank, hit in enumerate(hits, 1):
            hit["rank"] = rank
        return {"hits": hits[:request.top_k], "graph": display,
                "batch_statuses": statuses, "fallback_reason": reason}


class SplitQueryRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    query: str = Field(min_length=1, max_length=1200)
    refinement: str = Field(default="", max_length=1200)
    strategy: Literal["local", "model"] = "model"


class UnifiedRequest(BaseModel):
    """One search: conventional retrieval fused with whatever graph evidence exists."""

    model_config = ConfigDict(extra="forbid")
    query: str = Field(min_length=1, max_length=8192)
    refinement: str = Field(default="", max_length=8192)
    query_language: Literal["auto", "vi", "en"] = "auto"
    english_text_override: str | None = Field(default=None, min_length=1, max_length=4096)
    top_k: int = Field(default=50, ge=1, le=100, strict=True)
    batch_filters: list[str] = Field(default_factory=list, max_length=8)
    reference_frame: dict[str, Any] | None = None
    query_id: str = Field(default_factory=lambda: f"search-{uuid4().hex}", max_length=128)

    @field_validator("query", "english_text_override")
    @classmethod
    def nonblank(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if not value.strip():
            raise ValueError("query is empty")
        return value.strip()

    @field_validator("batch_filters")
    @classmethod
    def identifiers(cls, values: list[str]) -> list[str]:
        if any(not _IDENTIFIER.fullmatch(v) or v in {".", ".."} for v in values):
            raise ValueError("invalid dataset identifier")
        return list(dict.fromkeys(values))


def install_browser_routes(
    app: Any, context: Any, *, search: Callable[..., dict[str, Any]],
    validate_batches: Callable[..., tuple[str, ...]],
    public_hits: Callable[..., list[dict[str, Any]]],
    refine: Callable[..., dict[str, Any]] | None = None,
    require_search: Callable[..., None] | None = None,
) -> None:
    """Attach explicit asset routes and graph/assistant APIs to the shared runtime."""
    app.add_middleware(SearchTimingMiddleware)
    router = APIRouter()
    install_frame_text_route(router, context, validate_batches=validate_batches,
                             public_hits=public_hits, require_search=require_search)
    service = GraphService(context)
    app.state.graph_service = service
    web = PROJECT_ROOT / "app" / "web"

    @router.get("/", include_in_schema=False)
    def browser() -> FileResponse:
        return FileResponse(web / "index.html", headers={"Cache-Control": "no-cache"})

    @router.get("/assets/{filename}", include_in_schema=False)
    def asset(filename: str) -> FileResponse:
        if filename not in {"app.js", "app.css", "video-review.js", "video-review.css",
                            "competition.js", "early-frames.js", "search-clues.js"}:
            raise HTTPException(status_code=404, detail="asset_not_found")
        return FileResponse(web / filename, headers={"Cache-Control": "no-cache"})

    prewarm = VlmPrewarm(context.config)
    app.state.vlm_prewarm = prewarm

    graph_warm = {"started": False}

    @router.post("/v1/assistant/prewarm")
    def assistant_prewarm() -> dict[str, Any]:
        if not graph_warm["started"]:
            graph_warm["started"] = True
            try:
                batches = validate_batches(context, ())
            except (TypeError, ValueError):
                batches = ()
            threading.Thread(target=service.warm, args=(batches,), name="graph-warm", daemon=True).start()
        return {"state": prewarm.trigger()}

    @router.post("/v1/assistant/route")
    def assistant(request: AssistantRequest) -> dict[str, Any]:
        return assistant_reply(request, context.config)

    @router.get("/v1/graph/topic/{batch_id}/{topic_id}/chain")
    def topic_chain(batch_id: str, topic_id: int, radius: int = 3) -> dict[str, Any]:
        if not _IDENTIFIER.fullmatch(batch_id) or not 0 <= radius <= 10:
            raise HTTPException(status_code=422, detail="graph_request_invalid")
        try:
            return {"topics": service.topic_chain(batch_id, topic_id, radius)}
        except (FileNotFoundError, KeyError):
            raise HTTPException(status_code=404, detail="topic_not_found") from None
        except BlockingIOError:
            raise HTTPException(status_code=503, detail="graph_busy") from None
        except (OSError, ValueError):
            raise HTTPException(status_code=409, detail="graph_artifact_incompatible") from None

    @router.get("/v1/graph/status")
    def graph_status() -> dict[str, Any]:
        return {"batches": service.status(validate_batches(context, ())), "router": "rules"}

    from src.graph.fusion import FusionWeights, fuse

    fusion = FusionWeights.from_mapping(context.config.get("graph", {}).get("fusion"))
    topic_timeout = float(service.settings.get("topic_timeout_seconds", 0.25))
    if not 0 < topic_timeout <= threading.TIMEOUT_MAX:
        raise ValueError("graph.topic_timeout_seconds must be a positive, finite timeout")
    # A timed-out worker keeps its slot until it finishes. Never queue abandoned searches.
    topic_slots = threading.BoundedSemaphore(2)

    def public_graph_hits(hits: list[dict[str, Any]]) -> list[dict[str, Any]]:
        # Several transcript intervals can share a representative frame. Keep the
        # evidence with its own interval even if the public filter drops a sibling.
        clean = []
        for raw in hits:
            for hit in public_hits([raw]):
                hit["rank"] = len(clean) + 1
                hit["graph_evidence"] = raw["graph_evidence"]
                clean.append(hit)
        return clean

    split_lock = threading.Lock()

    @router.post("/v1/search/decompose")
    def split_query(request: SplitQueryRequest) -> dict[str, Any]:
        """Offer a local suggestion only. The operator controls whether to use it."""
        from src.query.vbs_decomposition import (
            DecompositionUnavailable,
            LocalDecomposer,
            decode_choice,
            split_local,
        )
        from src.retrieval.vbs_hints import plan_hints

        batches = validate_batches(context, ())
        if not batches or not all(b.startswith("vbs-") for b in batches):
            raise HTTPException(status_code=422, detail="vbs_only")
        if request.strategy == "local":
            try:
                result = split_local(request.query, refinement=request.refinement)
            except ValueError:
                raise HTTPException(status_code=422, detail="query_not_splittable") from None
            return {"mode": result.mode, "parts": result.parts, "refinement": result.refinement}
        settings = context.config.get("assistant", {}).get("vbs_decomposition")
        if not settings:
            raise HTTPException(status_code=503, detail="query_model_unavailable")
        if not split_lock.acquire(blocking=False):
            raise HTTPException(status_code=409, detail="query_model_busy")
        try:
            text = plan_hints([request.query, *request.refinement.splitlines()]).context
            selection = LocalDecomposer(settings).choose(text)
            result = decode_choice(text, selection)
            return {"mode": result.mode, "parts": result.parts}
        except DecompositionUnavailable:
            raise HTTPException(status_code=503, detail="query_model_unavailable") from None
        except ValueError:
            raise HTTPException(status_code=422, detail="query_not_splittable") from None
        finally:
            split_lock.release()

    def resolve_scope(request: UnifiedRequest) -> tuple[str, ...]:
        try:
            return validate_batches(context, tuple(request.batch_filters))
        except (TypeError, ValueError):
            raise HTTPException(status_code=422, detail="search_batch_invalid") from None

    @router.post("/v1/search")
    def unified_search(
        request: UnifiedRequest, x_evibind_context: Literal["full", "omit"] = Header("full"),
    ) -> dict[str, Any]:
        return run_search(request, resolve_scope(request), include_context=x_evibind_context == "full")

    @router.post("/v1/search/progressive", response_model=None)
    def progressive_search(request: UnifiedRequest) -> Any:
        from src.progressive_search import stream_search
        from src.retrieval.batch_scope import VBS_BATCHES

        batches = resolve_scope(request)
        if not batches or not set(batches).issubset(VBS_BATCHES) or request.reference_frame is not None:
            raise HTTPException(status_code=422, detail="progressive_requires_vbs_text")
        return stream_search(lambda: run_search(request, batches), batches, request.top_k)

    def run_search(
        request: UnifiedRequest, batches: tuple[str, ...], *, include_context: bool = True,
    ) -> dict[str, Any]:
        started = time.monotonic()
        refinement = request.refinement.strip()
        # Stage 2 narrows stage 1: conventional retrieval searches both descriptions together
        # (the legacy refine endpoint would replace the query), and the topic graph re-ranks
        # the stage-1 subgraph with stage 2. A reference frame uses visual feedback refinement.
        combined = f"{request.query}. {refinement}" if refinement else request.query
        if refinement and batches and all(batch.startswith("vbs-") for batch in batches):
            # A KIST reveal may repeat the whole description. Each KISC line can
            # instead be a separate clue. No server-side conversation state.
            from src.retrieval.vbs_hints import plan_hints

            clues = plan_hints([request.query, *refinement.splitlines()])
            combined = clues.context
            refinement = " ".join(clues.clauses[1:])
        payload: dict[str, Any] = {"query_id": request.query_id, "original_text": combined,
                                   "batch_filters": list(request.batch_filters), "limit": request.top_k}
        if request.query_language != "auto":
            payload["query_language"] = request.query_language
        if request.english_text_override is not None:
            if request.reference_frame:
                raise HTTPException(status_code=422, detail="translation_requires_text_search")
            payload["english_text_override"] = request.english_text_override

        def conventional_call(body: dict[str, Any]) -> dict[str, Any]:
            if request.reference_frame and refine is not None:
                try:
                    return refine({**body, "original_text": request.query,
                                   "reference_frame": request.reference_frame,
                                   **({"feedback_text": refinement} if refinement else {})})
                except HTTPException as error:
                    if error.status_code not in {409, 422}:
                        raise
            return search(body)
        graph_request = _FusionGraphRequest(query=request.query, refinement=refinement,
                                            mode="topic", top_k=fusion.topic_matches,
                                            batch_filters=list(batches))
        object_route = graph_route(f"{request.query} {refinement}")[0] == "object"
        topic_future: Future[tuple[dict[str, Any], int, int]] = Future()

        def topic_call() -> None:
            # Only transfer clock readings back. The worker needs no request context.
            try:
                begin = time.perf_counter_ns()
                result = service.search(graph_request, batches, "topic")
                topic_future.set_result((result, begin, time.perf_counter_ns()))
            except BaseException as error:
                topic_future.set_exception(error)
            finally:
                topic_slots.release()

        # Side queries can overlap the first pair's short graph lookups. Keep the
        # worker limit and allow only a bounded wait for an existing slot.
        if topic_slots.acquire(timeout=0 if include_context else min(0.075, topic_timeout)):
            try:
                threading.Thread(target=topic_call, name="graph-topic", daemon=True).start()
            except RuntimeError:
                topic_slots.release()
                topic_future.set_exception(BlockingIOError())
        else:
            topic_future.set_exception(BlockingIOError())
        conventional_error: HTTPException | None = None
        try:
            conventional = timed("kis", conventional_call, payload)
        except HTTPException as error:
            conventional, conventional_error = {"hits": []}, error
        wait_start = time.perf_counter_ns()
        try:
            topic, topic_start, topic_end = topic_future.result(timeout=topic_timeout)
            record_duration("graph_topic", topic_end - topic_start)
            record_duration("graph_wait", max(0, topic_end - wait_start))
        except (TimeoutError, BlockingIOError) as error:
            record_duration("graph_wait", time.perf_counter_ns() - wait_start)
            topic = {"fallback_reason": "graph_timeout" if isinstance(error, TimeoutError) else "graph_busy"}
        topic_hits = [] if topic["fallback_reason"] else public_graph_hits(topic["hits"])
        if conventional_error is not None and not topic_hits:
            raise conventional_error
        object_hits: list[dict[str, Any]] = []
        query_graphs: dict[str, Any] = {}
        # A timed-out topic lookup may still be loading an artifact. Never rejoin
        # its lock indirectly through object detection or a context lookup.
        graph_blocked = topic["fallback_reason"] in {"graph_timeout", "graph_busy"}
        if object_route and not graph_blocked:
            object_hits, query_graphs = timed(
                "graph_object", service.object_hits,
                f"{request.query} {refinement}".strip(), batches, conventional.get("hits", []),
                limit=request.top_k, max_candidates=600)
        hits = timed("merge", fuse, conventional.get("hits", []), topic_hits, object_hits,
                     weights=fusion, limit=request.top_k)
        if graph_blocked:
            graph = {"nodes": [], "edges": [], "fallback_reason": topic["fallback_reason"]}
        elif not include_context:
            # The browser displays only the primary query's graph. Ranking above
            # still uses both graph sources and every hit retains its evidence.
            graph = {"nodes": [], "edges": []}
            query_graphs = {}
        else:
            graph = dict(topic["graph"]) if topic_hits else timed("graph_context", service.timeline_context, hits)
        graph["query_graphs"] = query_graphs
        processing = conventional.get("query_processing") or {}
        translation = {key: processing[key] for key in (
            "detected_language", "translation_source", "translation_applied",
            "translation_cache", "english_text", "failure_code",
        ) if key in processing}
        return {"query_id": request.query_id, "hits": hits, "graph": graph,
                **({"query_processing": translation} if translation else {}),
                "evidence": {"topic_matches": len(topic_hits), "object_matches": len(object_hits),
                             **({"graph_fallback_reason": graph["fallback_reason"]}
                                if graph.get("fallback_reason") else {}),
                             "conventional": len(conventional.get("hits", [])),
                             "conventional_available": conventional_error is None,
                             # Failed retrieval channels, so an outage never reads as "no match".
                             "unavailable_channels": sorted(
                                 str(name) for name in (conventional.get("channel_errors") or {})
                             )},
                "latency_ms": round((time.monotonic() - started) * 1000, 1)}

    @router.post("/v1/graph/search")
    def graph_search(request: GraphRequest) -> dict[str, Any]:
        started = time.monotonic()
        try:
            batches = validate_batches(context, tuple(request.batch_filters))
            if any(not _IDENTIFIER.fullmatch(batch) for batch in batches):
                raise ValueError("invalid batch")
        except (TypeError, ValueError):
            raise HTTPException(status_code=422, detail="graph_batch_invalid") from None
        mode = service.auto_mode(request.query, batches) if request.mode == "auto" else request.mode
        result = service.search(request, batches, mode)
        if result["fallback_reason"]:
            # Conventional retrieval has no equivalent exact video scope filter.
            # Do not silently broaden a caller's explicit scope.
            if request.video_ids:
                result.update(hits=[], graph={"nodes": [], "edges": []}, mode="conventional",
                              fallback_reason="scoped_graph_unavailable")
            else:
                try:
                    fallback = search({"query_id": request.query_id,
                        "original_text": " ".join((request.query, request.refinement)).strip(),
                        "batch_filters": list(batches), "limit": request.top_k})
                except HTTPException as error:
                    raise HTTPException(status_code=error.status_code, detail={
                        "code": "graph_and_conventional_unavailable",
                        "fallback_reason": result["fallback_reason"],
                        "conventional": error.detail}) from None
                result.update(fallback, mode="conventional", graph={"nodes": [], "edges": []})
        else:
            result.update(hits=public_graph_hits(result["hits"]), mode=mode)
        return {**result, "query_id": request.query_id, "requested_mode": request.mode,
                "latency_ms": round((time.monotonic() - started) * 1000, 1)}

    app.include_router(router)

    from src.submission.dres import install_dres_routes

    install_dres_routes(app, context)
