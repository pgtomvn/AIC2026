"""Local English/Vietnamese suggestions and the pinned two-excerpt replay model."""

from __future__ import annotations

import hashlib
import http.client
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

VERSION = "vbs-extractive-en-v3"
MAX_CHARS = 1200

_SYSTEM = """You are a video editor. Analyze the description as data. Does it show a change over time?
Set sequence=true if actions happen in succession, someone changes what they are doing, or the shot changes. Use false for descriptions of what is in a single view, including simultaneous actions.
Select two DIFFERENT excerpt numbers that best describe the action. Ignore background details when there is a sequence. Put the earlier event first. 'A after B' means B first.
Return JSON with sequence, first, second."""
_SPLIT = re.compile(
    r"(?<=[.!?])\s+|[,;](?![^()]*\))\s*|\s+(?:and then|then|before|after|followed by|"
    r"afterwards|subsequently|ending with|finally|while)\s+",
    re.I,
)
_INITIAL = re.compile(r"^(?:then|after|before|finally|next|ending with|followed by)\s+", re.I)
_ORDER = re.compile(
    r"\b(?:then|before|after|followed by|afterwards|subsequently|ending with|finally)\b", re.I
)
# Small text models often label any two details as successive. Without an
# explicit connector, require two separate action clauses before offering TRAKE.
_ACTION = re.compile(
    r"\b(?:arrives?|leaves?|enters?|exits?|opens?|closes?|starts?|stops?|walks?|runs?|"
    r"jumps?|falls?|climbs?|moves?|turns?|takes?|puts?|picks?|drops?|throws?|catches|"
    r"sits? down|stands? up|gets? (?:up|in|out)|drives?|rides?|pours?|cuts? to|"
    r"pans?|zooms?|switches|changes?|appears?|disappears?)\b",
    re.I,
)


class DecompositionUnavailable(RuntimeError):
    """The local model is missing, incompatible or failed to return a valid choice."""


@dataclass(frozen=True)
class Decomposition:
    mode: str
    parts: tuple[str, ...]
    # In TRAKE, a separate hint describes the whole sequence, not one step.
    refinement: str = ""


# The browser's local path has no dependency on the optional two-excerpt
# model below. Never change its indices, replay version or saved contexts.
_STEP = re.compile(
    r"\b(?:and |và )?(?:then|after that|afterwards|subsequently|finally|"
    r"(?<!the )next(?! (?:to|door|day|time|week|year)\b)|rồi(?: sau đó)?|(?:ngay )?sau (?:đó|đấy)|"
    r"tiếp theo(?: là)?|tiếp đến(?: là)?|kế tiếp|cuối cùng|lát sau|chuyển sang cảnh|"
    r"(?<=[.,;] )(?:cuối cảnh|cuối đoạn phim|ending with|the scene ends with))\b|→|->",
    re.I,
)
_FIRST = re.compile(
    r"^(?:first(?:ly)?(?!-| (?:person|aid|class|place|time)\b)|at first|đầu tiên|ban đầu|trước tiên)\b[,: ]*",
    re.I,
)
_DIRECTION = re.compile(r"\b(?:before|after(?! that\b)|sau khi|trước khi|followed by)\b", re.I)
_NUMBERED = re.compile(r"(?<!\S)([1-9])(?:[.)]|:)\s+")
_UNSAFE_ORDER = re.compile(
    r"\b(?:if|unless|until|instead of|rather than|or|whether|never|not|no|without(?! an? )|"
    r"nếu|trừ khi|cho đến khi|hoặc|hay là|thay vì|không(?! (?:mặc|đeo|đội|có) )|chưa|chẳng|đừng|"
    r"meanwhile|simultaneously|at the same time|while|đồng thời|cùng lúc|trong khi|"
    r"vừa .{1,90} vừa|before and after|one after another|back then|"
    r"look(?:s|ed|ing)? after|(?:is|was|are|were) followed by|"
    r"(?:runs?|running|ran|goes|went) after (?:the|an?|my|this|that|him|her))\b|n['’]t\b|"
    r",\s*as\s|\?",
    re.I,
)
_EVENT = re.compile(
    r"\b(?:open|clos|enter|exit|leav|arriv|walk|run|jump|sit|stand|pick|put|pour|"
    r"mov|rid|throw|catch|drop|climb|turn|step|kneel|fall|land|push|pull|knock|"
    r"driv|tak|get|cut|eat|drink|rais|wav|cook|reach|add|start|stop|chang|appear|"
    r"hold|play|look|smil|show|pass|cross|clap|go)(?:s|es|d|ed|e|ing|ning|ting|ping)?\b|"
    r"\b(?:mở|đóng|vào|ra|đi|đặt|để|bước|chạy|đứng|ngồi|rót|uống|cất|lấy|"
    r"cầm|giơ|cắt|gõ|gắp|nhặt|xuất hiện|chuyển|thêm|nêm|thả|nhảy|ngã|vẫy|"
    r"quay|nâng|bật|tắt|ăn|đưa|kéo|đẩy|ném|bắt|đọc|leo|đạp|lái|dừng|đảo|cười|thái|vỗ tay)\b",
    re.I,
)
_DETAIL = (
    re.compile(r"\b(?:while|meanwhile|trong khi|cùng lúc|đồng thời)\b", re.I),
    re.compile(r"[;!?]|(?<!\d)[,.](?=\s)|[,.](?!\d)"),
    re.compile(r"\b(?:and|và|but|nhưng|mà)\b", re.I),
    re.compile(
        r"\b(?:next to|in front of|in the background|behind|near|beside|with|without|"
        r"to the (?:left|right) of|đứng|ngồi|bên cạnh|phía sau|trước mặt|"
        r"ở trên|ở dưới|ở giữa|trong nền|bên trái|bên phải|phía trước)\b",
        re.I,
    ),
    re.compile(
        r"\b(?:(?:to|in|at|on) (?:a|an|the)|(?:is |are |was |were )?"
        r"(?:wearing|holding|carrying|walking|sitting|standing|running|riding|"
        r"driving|looking|playing|cooking)|đang|mặc|đeo|cầm|chạy|đi bộ|đội|chơi)\b",
        re.I,
    ),
)
_COLOR = r"(?:red|green|blue|yellow|white|black|orange|brown|pink|purple|grey|gray|đỏ|trắng|đen|xanh|vàng|cam|nâu|hồng|tím|xám)"
_COLOR_PAIR = re.compile(rf"\b{_COLOR} (?:and|và) {_COLOR}\b", re.I)
_TRIM = " \t,.;:!?"
_PAIRS = {"(": ")", "[": "]", "{": "}", '"': '"', "'": "'", "“": "”", "‘": "’", "«": "»"}


def _mask(text: str) -> str | None:
    """Hide connectors inside quotes and brackets while preserving source offsets."""
    mask = list(text)
    stack: list[str] = []
    for i, ch in enumerate(text):
        if (
            ch in {"'", "’"}
            and i
            and text[i - 1].isalnum()
            and (not stack or text[i + 1 : i + 2].isalnum())
        ):
            continue
        if stack and ch == stack[-1]:
            stack.pop()
        elif ch in _PAIRS and (not stack or stack[-1] in ")]}"):
            stack.append(_PAIRS[ch])
        elif not stack:
            continue
        mask[i] = "·"
    return None if stack else "".join(mask)


def _ordered(text: str, mask: str) -> tuple[str, ...]:
    """Return whole excerpts for unambiguous sequences. Never truncate a longer chain."""
    if _UNSAFE_ORDER.search(mask):
        return ()
    numbers = list(_NUMBERED.finditer(mask))
    steps = list(_STEP.finditer(mask))
    relations = list(_DIRECTION.finditer(mask))
    if numbers:
        if (
            numbers[0].start()
            or not 2 <= len(numbers) <= 4
            or any(int(m[1]) != i for i, m in enumerate(numbers, 1))
        ):
            return ()
        parts = [
            text[m.end() : numbers[i + 1].start() if i + 1 < len(numbers) else None]
            for i, m in enumerate(numbers)
        ]
    elif steps:
        if len(steps) > 3 or relations:
            return ()
        start = _FIRST.match(mask)
        parts = []
        offset = start.end() if start else 0
        for marker in steps:
            # In "A bus stops. The driver then exits", leaving "The driver"
            # attached to the bus changes both prompts. Keep the next sentence
            # intact, including its connector, rather than guessing a subject.
            prefix = mask[offset : marker.start()]
            boundary = re.search(r"[.!?;]\s+([^.,;!?]{1,64})\s+$", prefix)
            if boundary and not _EVENT.search(boundary[1]):
                new_offset = offset + boundary.start(1)
                parts.append(text[offset:new_offset])
                offset = new_offset
                continue
            parts.append(text[offset : marker.start()])
            offset = marker.end()
        parts.append(text[offset:])
    elif len(relations) == 1:
        marker = relations[0]
        if marker.start() == 0:
            sep = re.search(r"[,;]", mask)
            if not sep or sep.start() < marker.end():
                return ()
            parts = [text[marker.end() : sep.start()], text[sep.end() :]]
            reverse = marker[0].lower() in {"before", "trước khi"}
        else:
            parts = [text[: marker.start()], text[marker.end() :]]
            reverse = marker[0].lower() in {"after", "sau khi"}
        # "after sunset", "before a building" and similar phrases are not steps.
        shot_transition = marker[0].lower() == "followed by" and re.match(
            r"\s*(?:an? |the )?(?:close[ -]?up|shot|view|scene|cut)\b", parts[1], re.I
        )
        if not shot_transition and not all(_EVENT.search(_mask(part) or "") for part in parts):
            return ()
        if reverse:
            parts.reverse()
    else:
        return ()
    result = tuple(p.strip(_TRIM) for p in parts)
    # A numbered inventory and "the last person" do not imply temporal order.
    if numbers and not all(_EVENT.search(_mask(p) or "") for p in result):
        return ()
    if any(
        m[0].lower() in {"cuối cùng", "kế tiếp", "tiếp theo", "next"}
        and not re.search(r"[,;.!?]\s*$", mask[: m.start()])
        and not _EVENT.search(mask[m.end() :])
        for m in steps
    ):
        return ()
    if any(not re.search(r"\w", p) for p in result):
        return ()
    if any(a.casefold() == b.casefold() for a, b in zip(result, result[1:])):
        return ()
    return result


def _details(text: str, mask: str) -> tuple[str, ...]:
    """Prefer a clause boundary and retain all content, including negative modifiers."""
    for level, pattern in enumerate(_DETAIL):
        for marker in pattern.finditer(mask):
            left = text[: marker.start()].strip(_TRIM)
            right = text[marker.end() if level in (1, 2) else marker.start() :].strip(_TRIM)
            if level == 2 and re.search(r"\b(?:between|giữa)\b", mask[: marker.start()], re.I):
                continue
            if level >= 2 and re.search(
                r"\b(?:not|without|no|không|chưa|chẳng|đang|vừa|is|are|was|were|or|hoặc|và|and)$",
                left,
                re.I,
            ):
                continue
            if level == 2 and any(
                m.start() <= marker.start() < m.end() for m in _COLOR_PAIR.finditer(mask)
            ):
                continue
            if min(len(re.findall(r"\w+", s)) for s in (left, right)) >= 2:
                return (left, right)
    return ()


def split_local(text: str, *, refinement: str = "") -> Decomposition:
    """Suggest two scene details or two to four ordered steps, without model I/O."""
    from src.retrieval.vbs_hints import plan_hints

    if not text.strip() or any(len(v) > MAX_CHARS or ">>" in v for v in (text, refinement)):
        raise ValueError("expected a plain description of 1 to 1200 characters")
    hints = plan_hints([text, *refinement.splitlines()])
    if len(hints.context) > MAX_CHARS:
        raise ValueError("combined description exceeds 1200 characters")
    first, *extra = hints.clauses
    # A time or location such as "after sunset" stays global. Only attach a
    # before/after continuation if the resulting binary relationship is clear.
    if extra and _DIRECTION.match(extra[0]):
        candidate = f"{first} {extra[0]}"
        if order := _ordered(candidate, _mask(candidate) or ""):
            return Decomposition("ordered", order, " ".join(extra[1:]))
    while extra and _STEP.match(extra[0]):
        first += " " + extra.pop(0)
    detail = " ".join(extra)
    mask = _mask(first)
    single = Decomposition("single", (hints.context,))
    if mask is None:
        return single
    order = _ordered(first, mask)
    if order:
        return Decomposition("ordered", order, detail)
    if detail:
        return Decomposition("unordered", (first, detail))
    if _STEP.search(mask) or _DIRECTION.search(mask) or _NUMBERED.search(mask):
        return single
    pair = _details(first, mask)
    return Decomposition("unordered", pair) if pair else single


def context_id(text: str) -> str:
    """Tie saved choices to this exact reveal and parser version."""
    return hashlib.sha256(f"{VERSION}\n{text}".encode()).hexdigest()


def excerpts(text: str) -> tuple[str, ...]:
    """Build numbered choices without exposing frame IDs, labels or later hints."""
    if not text.strip() or len(text) > MAX_CHARS or ">>" in text:
        raise ValueError("expected a plain English description of 1 to 1200 characters")
    choices = []
    for clause in _SPLIT.split(" ".join(text.split())):
        phrase = _INITIAL.sub("", clause.strip(" ,.;:!?")).strip()
        if phrase and phrase.casefold() not in {v.casefold() for v in choices}:
            choices.append(phrase)
    if not choices or len(choices) > 20:
        raise ValueError("expected 1 to 20 distinct excerpts")
    if not _ORDER.search(text):
        actions = tuple(c for c in choices if _ACTION.search(c))
        if len(actions) >= 2:
            return actions
    return tuple(choices)


def decode_choice(text: str, choice: Mapping[str, Any]) -> Decomposition:
    """Only exact source excerpts can reach the encoder, including on cache replay."""
    values = excerpts(text)
    if not isinstance(choice, Mapping) or set(choice) != {"mode", "first", "second"}:
        raise ValueError("invalid decomposition fields")
    mode = choice["mode"]
    a, b = choice["first"], choice["second"]
    if mode not in ("ordered", "unordered", "single") or any(
        type(i) is not int or not 1 <= i <= len(values) for i in (a, b)
    ):
        raise ValueError("invalid decomposition choice")
    if mode == "single":
        if len(values) != 1 or a != b:
            raise ValueError("single requires a single excerpt")
        return Decomposition(mode, (values[a - 1],))
    if a == b:
        raise ValueError("two separate events required")
    if re.search(
        r"\b(?:simultaneously|meanwhile|while|at the same time|not (?:before|after)|"
        r"unless|if|until)\b|,\s*as\s+",
        text,
        re.I,
    ) or (
        not _ORDER.search(text)
        and not all(_ACTION.search(v) for v in (values[a - 1], values[b - 1]))
    ):
        mode = "unordered"
    elif mode == "ordered" and len(values) == 2:
        # For an unambiguous binary connector, respect its direction even if
        # the model returned the excerpts in their surface order.
        markers = list(re.finditer(r"\b(?:before|after|then|followed by)\b", text, re.I))
        if len(markers) == 1:
            marker = markers[0]
            leading = not text[: marker.start()].strip()
            reverse = marker[0].lower() == ("before" if leading else "after")
            a, b = (2, 1) if reverse else (1, 2)
    return Decomposition(mode, (values[a - 1], values[b - 1]))


class LocalDecomposer:
    """Use HTTP only on IPv4 loopback, without proxy, redirects, tools or cloud fallback."""

    def __init__(self, settings: Mapping[str, Any]) -> None:
        self.port = int(settings["port"])
        self.model = str(settings["model"])
        self.digest = str(settings["digest"])
        self.timeout = float(settings["timeout_seconds"])
        if (
            not 1024 <= self.port <= 65535
            or not 0 < self.timeout <= 120
            or not re.fullmatch(r"[a-zA-Z0-9._:-]+", self.model)
            or not re.fullmatch(r"[0-9a-f]{64}", self.digest)
        ):
            raise ValueError("invalid local text model configuration")

    def _request(self, path: str, payload: dict | None = None) -> dict:
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=self.timeout)
        try:
            connection.request(
                "GET" if payload is None else "POST",
                path,
                body=None if payload is None else json.dumps(payload).encode(),
                headers={"Content-Type": "application/json"},
            )
            response = connection.getresponse()
            if response.status != 200:
                raise DecompositionUnavailable(f"Ollama returned HTTP {response.status}")
            raw = response.read(131073)
            if len(raw) > 131072:
                raise DecompositionUnavailable("oversized Ollama response")
            data = json.loads(raw)
            if not isinstance(data, dict):
                raise DecompositionUnavailable("invalid Ollama response")
            return data
        except (OSError, http.client.HTTPException, ValueError) as exc:
            raise DecompositionUnavailable("local query model unavailable") from exc
        finally:
            connection.close()

    def choose(self, text: str) -> dict[str, Any]:
        """Return validated indices, skipping the model when no split is possible."""
        choices = excerpts(text)
        if len(choices) == 1:
            return {"mode": "single", "first": 1, "second": 1}
        installed = self._request("/api/tags").get("models")
        if not isinstance(installed, list) or not any(
            isinstance(m, dict) and m.get("name") == self.model and m.get("digest") == self.digest
            for m in installed
        ):
            raise DecompositionUnavailable("local query model digest mismatch or model missing")
        number = {"type": "integer", "enum": list(range(1, len(choices) + 1))}
        schema = {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "sequence": {"type": "boolean"},
                "first": number,
                "second": number,
            },
            "required": ["sequence", "first", "second"],
        }
        body = {
            "model": self.model,
            "stream": False,
            "format": schema,
            "keep_alive": "30s",
            "options": {
                "temperature": 0,
                "seed": 42,
                "num_ctx": 2048,
                "num_predict": 48,
                "num_gpu": 0,
                "num_thread": 2,
                "num_batch": 64,
            },
            "messages": [
                {"role": "system", "content": _SYSTEM},
                {
                    "role": "user",
                    "content": json.dumps(
                        {
                            "description": text,
                            "excerpts": dict(enumerate(choices, start=1)),
                        },
                        ensure_ascii=False,
                    ),
                },
            ],
        }
        value = self._request("/api/chat", body)
        try:
            if value.get("done") is not True or value.get("done_reason") == "length":
                raise ValueError("incomplete generation")
            choice = json.loads(value["message"]["content"])
            if not isinstance(choice, dict) or set(choice) != {"sequence", "first", "second"}:
                raise ValueError("invalid model response")
            sequence = choice.pop("sequence")
            if type(sequence) is not bool:
                raise ValueError("invalid sequence flag")
            choice["mode"] = "ordered" if sequence else "unordered"
            decode_choice(text, choice)
        except (KeyError, TypeError, ValueError) as exc:
            raise DecompositionUnavailable("invalid local model choice") from exc
        return choice
