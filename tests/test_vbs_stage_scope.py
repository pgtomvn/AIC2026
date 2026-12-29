"""Offline coverage for scoped ingestion checkpoints."""

import hashlib
import json
import sqlite3
import zipfile
from pathlib import Path

import pytest
from PIL import Image

from scripts import import_vbs
from src.ingest.artifacts import ArtifactRepository
from src.ingest.ledger import JobLedger
from src.ingest.vbs_importer import VbsImporter


@pytest.fixture
def ledger(tmp_path: Path) -> JobLedger:
    db = JobLedger(tmp_path / "jobs.sqlite3")
    db.initialize()
    return db


def _complete(ledger: JobLedger, batch: str, video: str, stage: str, fingerprint: str) -> None:
    ledger.register_batch(batch, "vbs2027")
    ledger.register_video(batch, video, f"reference://{batch}/{video}")
    ledger.start_stage(batch, video, stage, fingerprint)
    ledger.complete_stage(batch, video, stage)


def test_stage_records_bind_limit_and_order(
    ledger: JobLedger, monkeypatch: pytest.MonkeyPatch
) -> None:
    for video in ["00002", "00001", "00003"]:
        _complete(ledger, "vbs-v3c", video, "s", video)
    _complete(ledger, "vbs-v3c", "00002", "other", "ignored")
    _complete(ledger, "vbs-mvk1", "00001", "s", "other-batch")
    full = ledger.stage_records("vbs-v3c", "s")
    assert [row["fingerprint"] for row in full] == ["00001", "00002", "00003"]
    sql = []
    connect = ledger._connection

    def limited():
        db = connect()
        db.setlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER, 4)
        db.set_trace_callback(sql.append)
        return db

    monkeypatch.setattr(ledger, "_connection", limited)
    assert ledger.stage_records("vbs-v3c", "s", video_ids=[]) == ()
    assert not sql
    with pytest.raises(ValueError):
        ledger.stage_records("vbs-v3c", "s", video_ids="00001")
    ids = ["00003", "00001", "00003"]
    assert ledger.stage_records("vbs-v3c", "s", video_ids=iter(ids)) == (full[0], full[2])
    assert "video_id IN (" in sql[-1]
    assert ledger.stage_records("vbs-v3c", "s", video_ids=["x') OR 1=1 --"]) == ()
    assert ledger.stage_records("vbs-v3c", "s", video_ids=ids + ["missing"]) == (full[0], full[2])
    assert "video_id IN (" not in sql[-1]


@pytest.fixture
def lookups(ledger: JobLedger, monkeypatch: pytest.MonkeyPatch) -> list:
    seen = []
    read = ledger.stage_records

    def tracked(batch, stage, *, video_ids=None):
        seen.append((batch, stage, set(video_ids) if video_ids is not None else None))
        return read(batch, stage, video_ids=video_ids)

    monkeypatch.setattr(ledger, "stage_records", tracked)
    return seen


@pytest.mark.parametrize(
    ("dataset", "folder", "location", "stem", "vid"),
    [
        ("v3c", "v3c/keyframes", None, "17732", "17732"),
        ("mvk2", "mvk/mvk2/City_Name", "City_Name", "0001", "City_Name_0001"),
        ("mvk1", "mvk/information/metadata/City Name", "City Name", "0002", "City Name_0002"),
    ],
)
def test_scoped_resume_uses_discovered_video_keys(
    ledger: JobLedger,
    tmp_path: Path,
    lookups: list,
    dataset: str,
    folder: str,
    location: str | None,
    stem: str,
    vid: str,
) -> None:
    batch = f"vbs-{dataset}"
    root = tmp_path / folder
    root.mkdir(parents=True)
    blob = b"{}"
    (root / (stem + ".json")).write_bytes(blob)
    fp = f"vbs-{dataset}-keyframes-v1:{hashlib.sha256(blob).hexdigest()[:24]}"
    stages = ["vbs_frames", "vbs_metadata", "vector"]
    for stage in stages:
        _complete(ledger, batch, vid, stage, fp)
    report = VbsImporter(data_root=tmp_path).import_keyframes(
        dataset=dataset,
        ledger=ledger,
        repository=object(),
        metadata_store=object(),
        videos=[stem, "missing"],
        location=location,
        limit=1,
        resume_stages=("vector",),
    )
    assert report.skipped_videos == 1 and not report.failed_videos and not report.ready_video_ids
    assert lookups == [(batch, name, {vid}) for name in stages]


def test_scoped_asr_rechecks_both_fingerprints(
    ledger: JobLedger,
    tmp_path: Path,
    lookups: list,
) -> None:
    path = tmp_path / "part.zip"
    with zipfile.ZipFile(path, "w") as archive:
        for video in ["17732", "17733"]:
            archive.writestr(video + ".srt", b"")
    stages = ["vbs_asr", "vbs_asr_meili"]
    for stage in stages:
        _complete(
            ledger,
            "vbs-v3c",
            "17732",
            stage,
            "vbs-whisper-srt-v1:" + hashlib.sha256(b"").hexdigest()[:24],
        )
    importer = VbsImporter(data_root=tmp_path)
    for wanted in ({"17732"}, set()):
        lookups.clear()
        report = importer.import_whisper_asr(
            ledger=ledger,
            repository=object(),
            asr_store=object(),
            archive_paths=[path],
            allowed_videos=wanted,
        )
        assert report.skipped_videos == len(wanted) and not report.failed_files
        assert lookups == [("vbs-v3c", name, wanted) for name in stages]


@pytest.mark.parametrize("limit", [None, 1])
def test_probe_selects_only_affected_receipted_video(ledger, tmp_path, limit):
    location = "Coral_Reef"
    folder = tmp_path / "mvk" / "mvk2" / location
    folder.mkdir(parents=True)
    batch = "vbs-mvk2"
    blob = b"{}"
    frame_fp = "vbs-mvk2-keyframes-v1:" + hashlib.sha256(blob).hexdigest()[:24]
    stems = ["0001", "0002", "0003"]
    vids = [f"{location}_{stem}" for stem in stems]
    for video, stem in zip(vids, stems, strict=True):
        (folder / (stem + ".json")).write_bytes(blob)
        _complete(ledger, batch, video, "vbs_frames", frame_fp)
        _complete(ledger, batch, video, "vector", "good:v1")
    before = ledger.stage_records(batch, "vbs_frames")
    seen = []

    def probe(video_id):
        seen.append(video_id)
        return video_id != vids[1]

    importer = VbsImporter(data_root=tmp_path)
    args = dict(
        dataset="mvk2",
        ledger=ledger,
        repository=object(),
        location=location,
        videos=stems if limit is None else None,
        limit=limit,
        resume_stages=("vector",),
        resume_prefixes={"vector": "good:"},
    )
    report = importer.import_keyframes(**args, resume_ready=probe)
    assert seen == (vids if limit is None else vids[:2])
    assert not report.failed_videos and report.imported_frames == 0
    assert report.ready_video_ids == [vids[1]]
    assert ledger.stage_records(batch, "vbs_frames") == before
    no_probe = importer.import_keyframes(**args)
    assert no_probe.ready_video_ids == (vids if limit is None else [])


def test_missing_receipt_still_retries_with_healthy_file(ledger, tmp_path):
    folder = tmp_path / "v3c/keyframes"
    folder.mkdir(parents=True)
    (folder / "17237.json").write_bytes(b"{}")
    fp = "vbs-v3c-keyframes-v1:" + hashlib.sha256(b"{}").hexdigest()[:24]
    _complete(ledger, "vbs-v3c", "17237", "vbs_frames", fp)
    report = VbsImporter(data_root=tmp_path).import_keyframes(
        dataset="v3c",
        ledger=ledger,
        repository=object(),
        videos=["17237"],
        resume_ready=lambda _: True,
        resume_stages=("qdrant_vectors",),
    )
    assert report.ready_video_ids == ["17237"] and report.imported_frames == 0


@pytest.fixture
def prepared(tmp_path):
    folder = tmp_path / "mvk/mvk2/Cove"
    folder.mkdir(parents=True)
    rows = []
    for n in (1, 2):
        image = folder / f"0001_small_{n:05d}.jpg"
        Image.new("RGB", (8, 6), (n * 90, 0, 0)).save(image)
        rows.append(
            dict(
                id=f"{n:05d}",
                file=image.name,
                frame_idx=(n - 1) * 30,
                pts=(n - 1) * 30000,
                time_ms=(n - 1) * 1000,
                sha256=hashlib.sha256(image.read_bytes()).hexdigest(),
            )
        )
    path = folder / "0001.json"
    data = dict(
        video_id="Cove_0001",
        source_file="Cove_0001.mp4",
        source_variant="small",
        source_sha256="b" * 64,
        fps=30,
        frames=rows,
    )
    path.write_text(json.dumps(data), encoding="utf8")
    return path


@pytest.mark.parametrize(
    "damage",
    [
        "different_jpeg",
        "copied_location",
        "mixed_location",
        "wrong_source",
        "missing_id",
        "bad_hash",
        "missing_hash",
        "removed_variant",
        "reordered",
    ],
)
def test_prepared_mvk2_validates_before_writing(prepared, ledger, tmp_path, damage):
    path = prepared
    data = json.loads(path.read_bytes())
    second = data["frames"][1]
    if damage == "different_jpeg":
        Image.new("RGB", (8, 6), "blue").save(path.parent / second["file"])
    elif damage == "copied_location":
        data["video_id"] = "Different_0001"
    elif damage == "mixed_location":
        second["file"] = "other/" + second["file"]
        image = path.parent / second["file"]
        image.parent.mkdir()
        image.write_bytes((path.parent / image.name).read_bytes())
    elif damage == "wrong_source":
        data["source_file"] = "Different_0001.mp4"
    elif damage == "missing_id":
        del data["video_id"]
    elif damage == "bad_hash":
        second["sha256"] = "0" * 64
    elif damage == "missing_hash":
        del second["sha256"]
    elif damage == "removed_variant":
        del data["source_variant"]
    elif damage == "reordered":
        second["id"] = "00001"
    path.write_text(json.dumps(data), encoding="utf8")
    repo = ArtifactRepository(tmp_path / "db.sqlite3")
    repo.initialize()
    report = VbsImporter(data_root=tmp_path).import_keyframes(
        dataset="mvk2",
        ledger=ledger,
        repository=repo,
        videos=["Cove_0001"],
    )
    assert [error.video_id for error in report.failed_videos] == ["Cove_0001"]
    assert not report.ready_video_ids and not report.metadata_documents
    assert not repo.video_frame_counts("vbs-mvk2")
    assert ledger.get_stage("vbs-mvk2", "Cove_0001", "vbs_frames") is None


@pytest.mark.parametrize("backfill", [False, True])
def test_prepared_mvk2_rechecks_bytes_before_reusing_receipt(prepared, ledger, tmp_path, backfill):
    repo = ArtifactRepository(tmp_path / "db.sqlite3")
    repo.initialize()
    importer = VbsImporter(data_root=tmp_path)
    kwargs = dict(dataset="mvk2", ledger=ledger, repository=repo, videos=["Cove_0001"])
    assert importer.import_keyframes(**kwargs).imported_frames == 2
    before = ledger.get_stage("vbs-mvk2", "Cove_0001", "vbs_frames")
    Image.new("RGB", (8, 6), "blue").save(prepared.parent / "0001_small_00002.jpg")
    result = importer.import_keyframes(
        **kwargs, metadata_store=object() if backfill else None, resume_ready=lambda _: False
    )
    assert not result.ready_video_ids and "SHA-256" in result.failed_videos[0].reason
    assert ledger.get_stage("vbs-mvk2", "Cove_0001", "vbs_frames") == before


def test_cli_dry_run_without_write_scope_does_not_open_stores(prepared, tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("dry-run opened a database")

    monkeypatch.setattr(import_vbs, "JobLedger", forbidden)
    monkeypatch.setattr(import_vbs, "ArtifactRepository", forbidden)
    result = import_vbs.run_import(
        ["--dataset", "mvk2", "--dry-run", "--data-root", str(tmp_path)], config={"data": {}}
    )
    assert result["dry_run"] and result["keyframes"]["imported_frames"] == 2
