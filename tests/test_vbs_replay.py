"""Generated CPU-only fixtures for VBS replay and cumulative search."""

from __future__ import annotations

import json
import zipfile
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest

from scripts.replay_vbs import main
from src.evaluation.vbs_archive import ReplayTask, load_archive
from src.evaluation.vbs_replay import compare, evaluate, query_texts, reveals
from src.evaluation.vbs_search import Rankings, visual_rankings, whisper_rankings
from src.retrieval.vbs_hints import VideoMatch, fuse_videos, plan_hints


def _span(video="00042"):
    return {
        "type": "MEDIA_ITEM_TEMPORAL_RANGE",
        "target": "media",
        "item": {"name": video, "mediaItemId": "media"},
        "range": {
            "start": {"value": "10200", "unit": "MILLISECONDS"},
            "end": {"value": "10700", "unit": "MILLISECONDS"},
        },
    }


def _export(root: Path, year: int, *, bad_span=None):
    def task(kind, name, hints, target):
        return {
            "id": name,
            "name": name,
            "taskType": f"VBS_{kind}_TYPE (Imported)",
            "hints": hints,
            "targets": [target],
        }

    initial = {"type": "TEXT", "start": 0, "description": "A boat."}
    updated = {**initial, "start": 60, "description": "A boat.\tRed sails."}
    judgement = {"type": "JUDGEMENT"}
    tasks = [
        task("KIST", "text", [updated, initial], bad_span or _span()),
        task("KISC", "conversational", [{**initial, "description": "Ask the panel."}], _span()),
        task("QA", "question", [initial, {**_span("00012"), "type": "VIDEO"}], judgement),
        task("AVS", "pooled", [initial], judgement),
        task("AVS", "unused", [initial], judgement),
        task("KISV", "visual", [], _span()),
    ]
    start = int(datetime.fromisoformat("2025-01-08T06:00:00+00:00").timestamp()) * 1000
    runs = [
        {"templateId": t["id"], "started": start, "ended": start + 180_000, "submissions": []}
        for t in reversed(tasks)
        if t["id"] != "unused"
    ]
    pooled = next(r for r in runs if r["templateId"] == "pooled")
    pooled["submissions"] = [
        {
            "answers": [
                {"status": status, "answers": [{"type": "TEMPORAL", "item": {"name": video}}]}
                for status, video in (
                    ("CORRECT", "00003"),
                    ("WRONG", "00004"),
                    ("CORRECT", "00003"),
                )
            ]
        }
    ]
    folder = root / str(year)
    folder.mkdir()
    doc = {"template": {"tasks": tasks}, "tasks": runs}
    (folder / f"VBS{year}_run_filtered.json").write_text(json.dumps(doc), encoding="utf-8")
    if year == 2025:
        (folder / "vbs_zoom_logs.txt").write_text(
            "# CET\n06:59:59\tA\tBefore start\n07:00:01\t---\t---\n"
            "07:00:05\tB\tA boat.\n07:00:10\tA\tBlue?\n"
            '07:01:01\tB\tReplying to "Blue?"\\n\\nRed sails.\n'
            "07:03:00\tC\tFuture clue\n",
            encoding="utf-8",
        )


def _transcripts(root):
    for k, items in enumerate(
        (
            {"00003": b"boat boat", "00042": b"red sails", "00012": b"[Music]\nMusic"},
            {"07476": b"caf\xe9"},
            {"17236": b""},
        ),
        start=1,
    ):
        with zipfile.ZipFile(root / f"V3C{k}.zip", "w") as archive:
            for video, raw in items.items():
                archive.writestr(f"V3C{k}/{video}.txt", raw)
                archive.writestr(f"V3C{k}/{video}.srt", "unrelated")


def test_archive_clock_source_and_no_future_leakage(tmp_path):
    _export(tmp_path, 2025)
    text, chat, qa, avs, unused = load_archive(tmp_path, 2025)
    assert text.targets == {"00042"} and text.interval_ms == (10200, 10700)
    assert text.hints[1][0] == 60_000
    first, second = list(reveals(text))
    assert first[0] == 0 and first[1].queries == ("A boat.",)
    assert second[1].clauses == ("A boat.", "Red sails.")
    assert second[1].context == second[1].latest == "A boat. Red sails."
    assert chat.hints == ((5999, "A boat."), (61999, "Red sails."))
    assert list(reveals(chat))[-1][1].context == second[1].context
    assert qa.targets == {"00012"}
    assert avs.targets == {"00003"} and avs.interval_ms is None
    assert not unused.played and not unused.targets
    assert all("00042" not in q for q in query_texts([text, chat]))


@pytest.mark.parametrize("bad", ["unit", "reversed", "wrong_id", "coerced", "missing_zero"])
def test_archive_rejects_invalid_labels(tmp_path, bad):
    span = _span()
    if bad == "unit":
        span["range"]["start"]["unit"] = "FRAMES"
    elif bad == "reversed":
        span["range"]["start"]["value"] = 11000
    elif bad == "wrong_id":
        span["target"] = "unrelated"
    elif bad == "coerced":
        span["item"]["name"] = 42
    else:
        span["item"]["name"] = "42"
    _export(tmp_path, 2025, bad_span=span)
    with pytest.raises(ValueError):
        load_archive(tmp_path, 2025)


def test_hint_fusion_unique_votes_and_tie_order():
    plan = plan_hints([" Red boat ", "red boat", "Red boat by the sea", "by the sea"])
    assert plan.clauses == ("Red boat", "by the sea")
    assert plan.context == "Red boat by the sea"
    with pytest.raises(ValueError):
        plan_hints(["  "])
    a, b, c = map(VideoMatch, ("00001", "00002", "00003"))
    assert fuse_videos([[a, a, b], [b, c]], 2) == [b, a]
    assert fuse_videos([[a, b], [b, a]], 2) == [a, b]


def test_coverage_and_final_metrics_exclude_missing_labels_but_count_misses():
    def task(name, video, hints):
        return ReplayTask(2026, name, "KIST", True, hints, frozenset({video}), (100, 200))

    tasks = [
        task("out", "00003", ((0, "boat"),)),
        task("missing", "00002", ()),
        task("miss", "00002", ((0, "boat"),)),
        task("hit", "00001", ((0, "earlier"), (60_000, "boat"))),
    ]
    ranks = Rankings(
        {"00001", "00002"},
        {"boat": [VideoMatch("00001", (150,))], "earlier": [], "earlier boat": []},
    )
    report = evaluate(tasks, ranks, 100)
    group = report["summary"]["played_KIST"]
    assert group["status"] == {"outside_index": 1, "no_hints": 1, "scored": 2}
    assert group["final_reveal"]["latest"] == {"top1": 1, "top10": 1, "mrr@100": 0.5}
    assert group["final_reveal"]["cumulative"]["mrr@100"] == 0
    assert report["tasks"][-1]["stages"][-1]["results"]["latest"]["anchor_in_interval"]


@pytest.mark.parametrize("offset", [-5, -4, 1, 5])
def test_neighbor_inspection_does_not_turn_context_into_an_anchor_hit(offset):
    task = ReplayTask(
        2026,
        "scene",
        "KIST",
        True,
        ((0, "boat"),),
        frozenset({"00042"}),
        (1000 + 100 * offset, 1000 + 100 * offset),
    )
    match = VideoMatch("00042", (0,), (1000,))
    rankings = Rankings({"00042"}, {"boat": [match]}, timelines={"00042": np.arange(0, 1700, 100)})
    stage = evaluate([task], rankings, 100)["tasks"][0]["stages"][0]
    hit = stage["results"]["clue_rrf"]
    assert hit["rank"] == 1 and hit["anchor_in_interval"] is False
    assert hit["first_alternative_in_interval"] is None
    if abs(offset) <= 4:
        assert hit["neighbor_in_interval"] == {
            "match": 2,
            "offset": offset,
            "timestamp_ms": 1000 + 100 * offset,
        }
    else:
        assert hit["neighbor_in_interval"] is None


def test_replay_reports_direct_alternative_before_neighbors():
    task = ReplayTask(2026, "scene", "KIST", True, ((0, "boat"),), frozenset({"00042"}), (200, 300))
    match = VideoMatch("00042", (100,), (400, 300))
    ranks = Rankings({"00042"}, {"boat": [match]}, timelines={"00042": np.arange(100, 500, 100)})
    hit = evaluate([task], ranks, 100)["tasks"][0]["stages"][0]["results"]["latest"]
    assert hit["first_alternative_in_interval"] == 3
    assert hit["neighbor_in_interval"] is None


def test_whisper_in_memory_and_cli(tmp_path):
    _transcripts(tmp_path)
    ranks = whisper_rankings(tmp_path, ["boat", "cafe", "music", 'AND " OR *'], 10)
    assert ranks.empty_documents == 2
    assert ranks.by_text == {
        "boat": [VideoMatch("00003")],
        "cafe": [VideoMatch("07476")],
        "music": [],
        'AND " OR *': [],
    }
    for year in (2025, 2026):
        _export(tmp_path, year)
    out = tmp_path / "result.json"
    args = ["--whisper", str(tmp_path), "--out", str(out), "--archive", str(tmp_path)]
    assert main(args) == 0
    result = out.read_text(encoding="utf-8")
    assert "Ask the panel" not in result and "Red sails" not in result
    data = json.loads(result)
    assert len(data["tasks"]) == 8
    assert data["summary"]["played_KISC"]["status"] == {"scored": 1, "no_hints": 1}
    with pytest.raises(SystemExit):
        main(args)
    assert out.read_text(encoding="utf-8") == result


def test_manual_search_needs_no_archive_or_labels(tmp_path):
    _transcripts(tmp_path)
    out = tmp_path / "manual.json"
    assert (
        main(
            [
                "--whisper",
                str(tmp_path),
                "--hint",
                "boat",
                "--hint",
                "red sails",
                "--limit",
                "10",
                "--out",
                str(out),
            ]
        )
        == 0
    )
    result = json.loads(out.read_text(encoding="utf-8"))
    assert "tasks" not in result
    assert [m["video_id"] for m in result["results"]["latest"]] == ["00042"]
    assert {m["video_id"] for m in result["results"]["clue_rrf"]} == {"00042", "00003"}


class _Encoder:
    fingerprint = "fake"

    def encode_text_with_diagnostics(self, text):
        x = {"a man walks": [[1, 0]], "a woman sits": [[0, 1]]}
        return np.asarray(x.get(text.lower(), [[1, 0], [0, 1]]), dtype=np.float32), None


def _matrix(folder, video, matrix, times=(100, 200), fingerprint="fake"):
    np.save(folder / f"{video}.npy", np.asarray(matrix, dtype=np.float16))
    item = {"video_id": video, "batch_id": "vbs-v3c"}
    metadata = {
        **item,
        "vector_dimension": 2,
        "model_fingerprint": fingerprint,
        "frames": [{**item, "timestamp_ms": time} for time in times],
    }
    (folder / f"{video}.json").write_text(json.dumps(metadata), encoding="utf-8")


def test_visual_order_is_within_one_video_and_uses_real_timestamps(tmp_path):
    _matrix(tmp_path, "00001", [[0, 1], [1, 0]])
    _matrix(tmp_path, "00002", [[1, 0], [0, 1]])
    _matrix(tmp_path, "00003", [[1, 0]], times=(500,))
    q = "A man walks then a woman sits"
    ranks = visual_rankings([tmp_path], [q, "red boat"], 10, _Encoder())
    assert ranks.by_text[q][0].video_id == "00001"
    assert ranks.ordered[q] == [VideoMatch("00002", (100, 200)), VideoMatch("00001", (100, 200))]
    assert "red boat" not in ranks.ordered
    assert compare(plan_hints([q]), ranks, 10)["temporal_rrf"][0].times_ms == (100, 200)
    with pytest.raises(ValueError, match="duplicate"):
        visual_rankings([tmp_path, tmp_path], [q], 10, _Encoder())


@pytest.mark.parametrize("bad", ["nan", "zero", "times", "model", "shape"])
def test_visual_refuses_incompatible_matrices(tmp_path, bad):
    matrix = [[1, 0], [0, 1]]
    if bad == "nan":
        matrix[0][0] = np.nan
    elif bad == "zero":
        matrix[1][1] = 0
    elif bad == "shape":
        matrix.pop()
    _matrix(
        tmp_path,
        "00001",
        matrix,
        times=(100, 100) if bad == "times" else (100, 200),
        fingerprint="other" if bad == "model" else "fake",
    )
    with pytest.raises(ValueError):
        visual_rankings([tmp_path], ["a man walks"], 10, _Encoder())
