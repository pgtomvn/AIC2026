"""Synthetic worker records only. No process or service discovery in offline tests."""

import json
from pathlib import Path

import pytest

from scripts import check_vbs_workers as check


@pytest.mark.parametrize(
    ("process", "state"),
    [
        (None, "absent"),
        ((120, ["python", "scripts/index_vbs_corpus.py"]), "reused_pid"),
        ((90, ["python", "scripts/other_index_vbs_corpus.py"]), "different_command"),
        ((90, ["python", "other.py", "scripts/index_vbs_corpus.py"]), "different_command"),
        ((90, []), "unknown"),
        ((90, ["python", "-u", "scripts/index_vbs_corpus.py", "PRIVATE"]), "matched"),
        ((90, ["python", "-B", "-X", "utf8", "scripts/index_vbs_corpus.py"]), "matched"),
    ],
)
def test_stale_and_matching_ingest(tmp_path: Path, monkeypatch, process, state):
    monkeypatch.setattr(check, "_identity", lambda pid: process)
    path = tmp_path / "vbs-corpus/status.json"
    path.parent.mkdir()
    path.write_text(
        json.dumps(dict(pid=91, state="running", start=100, verified_source="previous_run"))
    )
    before = path.read_bytes()
    workers = check.snapshot(tmp_path)["workers"]
    assert workers["ingest"]["checkpoint"] == "running"
    assert workers["ingest"]["process"] == state
    assert workers["ingest"]["verified_source"] == "previous_run"
    assert "PRIVATE" not in json.dumps(workers)
    assert workers["ocr"] == {"checkpoint": "missing"}
    assert path.read_bytes() == before
    assert len(list(tmp_path.rglob("*"))) == 2


def test_caption_process_can_follow_after_a_finished_pass(tmp_path: Path, monkeypatch):
    root = tmp_path / "frame-text/captions"
    root.mkdir(parents=True)
    path = root / "v3c.json"
    path.write_text(json.dumps(dict(pid=31, state="complete", started=123)))
    (root / "lhe.json").write_text("{")
    (root / "mvk1.json").write_text("[]")
    (root / "pause").touch()
    monkeypatch.setattr(
        check, "_identity", lambda pid: (100, ["python", "build_frame_captions.py"])
    )
    workers = check.snapshot(tmp_path)["workers"]
    assert workers["caption_v3c"]["process"] == "matched"
    assert workers["caption_v3c"]["pause_requested"]
    assert workers["caption_lhe"]["error"] == "JSONDecodeError"
    assert workers["caption_mvk1"]["error"] == "InvalidCheckpoint"

    def denied(pid):
        raise PermissionError

    monkeypatch.setattr(check, "_identity", denied)
    assert check.snapshot(tmp_path)["workers"]["caption_v3c"]["process"] == "unknown"
