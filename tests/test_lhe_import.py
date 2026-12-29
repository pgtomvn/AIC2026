"""Offline LHE import tests using a fractional frame rate and fixture receipts."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
from PIL import Image

from scripts import import_vbs
from src.ingest.artifacts import ArtifactRepository
from src.ingest.ledger import JobLedger
from src.ingest.vbs_importer import VbsImporter
from src.submission.dres import DresAnswerRequest, DresService


def _fixture(root: Path, video: str = "LHE01") -> Path:
    folder = root / "lhe" / "keyframes" / video
    folder.mkdir(parents=True)
    receipt = root / "lhe" / "small" / "LHE" / "vbslhe-SHA256.txt"
    receipt.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(video.encode()).hexdigest()
    with receipt.open("a", encoding="utf8") as f:
        f.write(f"{video}.mp4 {digest}\n")
    frames = []
    for ordinal, (source, pts) in enumerate(((0, 0), (48, 48048), (70, 70070)), 1):
        image = folder / f"{ordinal:05d}.webp"
        Image.new("RGB", (20, 10), (ordinal * 50, 20, 40)).save(image)
        frames.append(dict(file=image.name, source_frame_idx=source, pts=pts,
                           sha256=hashlib.sha256(image.read_bytes()).hexdigest()))
    path = folder.with_suffix(".json")
    path.write_text(json.dumps(dict(
        video_id=video, source_sha256=digest, time_base="1/60000",
        fps_num=60000, fps_den=1001, frames=frames,
    )), encoding="utf8")
    return path


def _state(root: Path) -> tuple[ArtifactRepository, JobLedger]:
    repo = ArtifactRepository(root / "frames.sqlite3")
    ledger = JobLedger(root / "jobs.sqlite3")
    repo.initialize()
    ledger.initialize()
    return repo, ledger


def test_lhe_import_uses_presentation_clock_and_checks_receipts_on_resume(tmp_path: Path):
    path = _fixture(tmp_path)
    _fixture(tmp_path, "LHE75")
    repository, ledger = _state(tmp_path)
    importer = VbsImporter(data_root=tmp_path)
    options = dict(dataset="lhe", videos=["LHE01"], repository=repository, ledger=ledger)
    report = importer.import_keyframes(**options)
    assert report.ready_video_ids == ["LHE01"]
    assert report.imported_frames == 3 and report.metadata_documents == 1
    assert ledger.is_batch_registered("vbs-lhe")
    records = list(repository.iter_frames(batch_id="vbs-lhe"))
    assert [x.source_frame_idx for x in records] == [0, 48, 70]
    assert [x.pts for x in records] == [0, 48048, 70070]
    assert [x.timestamp_ms for x in records] == [0, 801, 1168]
    assert all((x.fps_num, x.fps_den, x.time_base) == (60000, 1001, "1/60000") for x in records)
    assert importer.import_keyframes(**options).skipped_videos == 1
    (path.with_suffix("") / "00002.webp").write_bytes(b"broken")
    retry = importer.import_keyframes(**options)
    assert not retry.ready_video_ids and "SHA-256" in retry.failed_videos[0].reason
    assert list(repository.iter_frames(batch_id="vbs-lhe")) == records


def test_lhe_preview_uses_canonical_pts_and_never_rounds_the_frame_rate(tmp_path: Path):
    _fixture(tmp_path)
    repository, ledger = _state(tmp_path)
    VbsImporter(data_root=tmp_path).import_keyframes(
        dataset="lhe", repository=repository, ledger=ledger
    )
    service = DresService({"services": {"dres": {
        "profile": "vbs2027", "collections": {"lhe": "LHE"},
    }}}, repository)
    request = DresAnswerRequest.model_validate({
        "task": "kis",
        "frame": {"batch_id": "vbs-lhe", "video_id": "LHE01", "source_frame_idx": 48},
    })
    submissions, _ = service.build_submissions(request)
    assert submissions[0][1]["answerSets"][0]["answers"] == [{
        "mediaItemName": "LHE01", "mediaItemCollectionName": "LHE", "start": 801, "end": 801,
    }]


@pytest.mark.parametrize("damage", [
    "id", "source", "time_base", "fps", "duplicate", "pts", "index", "timestamp",
    "negative", "traversal", "image", "frames", "missing", "invalid_image", "bad_grid",
    "nonmonotonic",
])
def test_lhe_bad_inputs_do_not_write_a_partial_timeline(tmp_path: Path, damage: str):
    path = _fixture(tmp_path)
    data = json.loads(path.read_bytes())
    row = data["frames"][1]
    if damage == "id":
        data["video_id"] = "LHE02"
    elif damage == "source":
        data["source_sha256"] = "b" * 64
    elif damage == "time_base":
        data["time_base"] = "1/0"
    elif damage == "fps":
        data["fps_den"] = 0
    elif damage == "duplicate":
        row.update(data["frames"][0], source_frame_idx=2, pts=2002)
    elif damage == "nonmonotonic":
        row.update(source_frame_idx=72, pts=72072)
    elif damage == "bad_grid":
        data["time_base"] = "1/1000"
    elif damage == "pts":
        row["pts"] = 0
    elif damage == "index":
        row["source_frame_idx"] = 71
    elif damage == "timestamp":
        row["timestamp_ms"] = 2000
    elif damage == "negative":
        row["source_frame_idx"] = -1
    elif damage == "traversal":
        row["file"] = "../00002.webp"
    elif damage == "image":
        row["sha256"] = "0" * 64
    elif damage == "frames":
        data["frames"] = []
    elif damage == "missing":
        row["file"] = "no_such_file.webp"
    elif damage == "invalid_image":
        (path.with_suffix("") / row["file"]).write_bytes(b"bad")
        row["sha256"] = hashlib.sha256(b"bad").hexdigest()
    path.write_text(json.dumps(data), encoding="utf8")
    repo, ledger = _state(tmp_path)
    report = VbsImporter(data_root=tmp_path).import_keyframes(
        dataset="lhe", repository=repo, ledger=ledger
    )
    assert len(report.failed_videos) == 1
    assert not report.ready_video_ids and not report.imported_frames
    assert list(repo.iter_frames(batch_id="vbs-lhe")) == []


def test_lhe_cli_validates_a_small_explicit_selection_offline(tmp_path: Path, capsys, monkeypatch):
    def no_database(*args, **kwargs):
        pytest.fail("source-only validation must not consult active SQLite state")

    monkeypatch.setattr(import_vbs, "vbs_state_config", no_database)
    _fixture(tmp_path)
    _fixture(tmp_path, "LHE75")
    args = ["--data-root", str(tmp_path), "--dataset", "lhe", "--dry-run"]
    assert import_vbs.main([*args, "--videos", "LHE75"]) == 0
    output = json.loads(capsys.readouterr().out)
    assert output["batch_id"] == "vbs-lhe"
    assert output["keyframes"]["imported_frames"] == 3
    for flag in (["--location", "LHE"], ["--part", "V3C2"], ["--import-asr"]):
        with pytest.raises(SystemExit):
            import_vbs.main([*args, *flag])
    with pytest.raises(ValueError, match="LHE01"):
        VbsImporter(data_root=tmp_path).import_keyframes(dataset="lhe", videos=["../LHE01"], dry_run=True)
