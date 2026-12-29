"""Read VBS-Archive filtered DRES exports locally. Never send labels to search."""

from __future__ import annotations

import json
import re
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class ReplayTask:
    year: int
    name: str
    kind: str
    played: bool
    hints: tuple[tuple[int, str], ...]  # elapsed ms, revealed text
    targets: frozenset[str]
    interval_ms: tuple[int, int] | None = None


def _video(item: dict[str, Any]) -> str:
    name = item["name"]
    if (
        not isinstance(name, str)
        or not re.fullmatch(r"[0-9]{5}", name)
        or not 1 <= int(name) <= 28450
    ):
        raise ValueError("invalid V3C item name")
    return name


def _interval(item: dict[str, Any]) -> tuple[int, int]:
    values = []
    for key in ("start", "end"):
        part = item["range"][key]
        if part["unit"] != "MILLISECONDS" or not re.fullmatch(r"[0-9]+", str(part["value"])):
            raise ValueError("expected a non-negative millisecond interval")
        values.append(int(part["value"]))
    if values[0] > values[1]:
        raise ValueError("reversed target interval")
    return values[0], values[1]


def _chat_2025(path: Path, runs: dict[str, dict]) -> dict[str, list[tuple[int, str]]]:
    """Match anonymized public chat to actual expert rounds, using the log's CET clock.

    Ignore Zoom separators (their times are not round starts), quoted questions
    and question-only messages. Chat is approximate evidence, not oracle labels.
    """
    chat: dict[str, list[tuple[int, str]]] = defaultdict(list)
    if not path.is_file():
        return chat
    cet = timezone(timedelta(hours=1))
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        time, speaker, text = line.split("\t", 2)
        if speaker == "---":
            continue
        text = text.replace(r"\n", "\n").strip()
        if text.startswith("Replying to "):
            text = text.partition("\n")[2].strip()
        if not text or text.endswith("?"):
            continue
        clock = datetime.strptime(time, "%H:%M:%S").time()
        for key, run in runs.items():
            start, end = run["started"], run["ended"]
            date = datetime.fromtimestamp(start / 1000, cet).date()
            stamp = int(datetime.combine(date, clock, cet).timestamp()) * 1000
            if start <= stamp and stamp + 999 < end:
                # A second-resolution log cannot prove earlier visibility.
                chat[key].append((stamp + 999 - start, text))
    return chat


def _correct_videos(run: dict) -> frozenset[str]:
    """Only observed CORRECT temporal answers count as pooled AVS positives."""
    return frozenset(
        _video(answer["item"])
        for submission in run.get("submissions", [])
        for group in submission["answers"]
        if group["status"] == "CORRECT"
        for answer in group["answers"]
        if answer["type"] == "TEMPORAL"
    )


def load_archive(root: Path, year: int) -> list[ReplayTask]:
    """Load all supported templates and distinguish played rounds from unused ones."""
    folder = root / str(year)
    payload = json.loads((folder / f"VBS{year}_run_filtered.json").read_text(encoding="utf-8-sig"))
    templates = payload["template"]["tasks"]
    runs = {run["templateId"]: run for run in payload["tasks"]}
    ids = {t["id"] for t in templates}
    if len(ids) != len(templates) or len(runs) != len(payload["tasks"]) or runs.keys() - ids:
        raise ValueError("ambiguous or orphaned VBS task ID")
    conversations = {
        t["id"]: runs[t["id"]] for t in templates if "KISC" in t["taskType"] and t["id"] in runs
    }
    chat = _chat_2025(folder / "vbs_zoom_logs.txt", conversations) if year == 2025 else {}
    result = []
    for task in templates:
        match = re.search(r"_(KIST|KISC|QA|AVS)_", task["taskType"])
        if not match:
            continue
        kind = match[1]
        key = task["id"]
        hints = []
        if kind == "KISC":
            # The DRES text only tells contestants to ask the panel for clues.
            hints = chat.get(key, [])
        else:
            for hint in task["hints"]:
                if hint["type"] != "TEXT":
                    continue
                if type(hint["start"]) is not int or hint["start"] < 0:
                    raise ValueError("invalid hint release time")
                if text := hint["description"].strip():
                    hints.append((1000 * hint["start"], text))
        interval = None
        if kind == "AVS":
            targets = _correct_videos(runs.get(key, {}))
        else:
            if kind == "QA":
                # This measures localization of the shown clip, never answer correctness.
                (item,) = [h for h in task["hints"] if h["type"] == "VIDEO"]
            else:
                (item,) = task["targets"]
                if item["type"] != "MEDIA_ITEM_TEMPORAL_RANGE":
                    raise ValueError("missing KIS target")
                if item["target"] != item["item"]["mediaItemId"]:
                    raise ValueError("inconsistent KIS target ID")
            interval = _interval(item)
            targets = frozenset({_video(item["item"])})
        result.append(
            ReplayTask(
                year,
                task["name"],
                kind,
                key in runs,
                tuple(sorted(hints, key=lambda h: h[0])),
                targets,
                interval,
            )
        )
    return result
