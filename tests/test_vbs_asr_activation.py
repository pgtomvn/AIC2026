"""Whisper receipt lifecycles across visual activation. All sources are synthetic."""

import hashlib
import json
import zipfile
from pathlib import Path

import pytest
from PIL import Image

from src.ingest.artifacts import ArtifactRepository
from src.ingest.ledger import JobLedger, LedgerError
from src.ingest.vbs_importer import VbsImporter

A, B = "17236", "17237"
BATCH = "vbs-v3c-pilot"
CUE = b"1\n00:00:00,000 --> 00:00:01,000\nHello\n"


@pytest.fixture
def state(tmp_path: Path):
    ledger = JobLedger(tmp_path / "jobs.sqlite3")
    ledger.initialize()
    repo = ArtifactRepository(tmp_path / "artifacts.sqlite3")
    repo.initialize()
    frames = tmp_path / "v3c/keyframes"
    for video in (A, B):
        (frames / video).mkdir(parents=True)
        Image.new("RGB", (8, 6)).save(frames / video / "frame.webp")
        manifest = {
            "video_id": video,
            "shots": [{"file": "frame.webp", "start_ms": 0, "frame_ms": 40, "end_ms": 99}],
        }
        (frames / f"{video}.json").write_text(json.dumps(manifest), encoding="utf8")
    with zipfile.ZipFile(tmp_path / "V3C3.zip", "w") as archive:
        archive.writestr(A + ".srt", b"")
        archive.writestr(B + ".srt", CUE)
    importer = VbsImporter(data_root=tmp_path, whisper_dir=tmp_path, v3c_metadata_root=tmp_path)
    return importer, dict(repository=repo, ledger=ledger, batch_id=BATCH)


def _frames(state, video):
    importer, kwargs = state
    result = importer.import_keyframes(dataset="v3c", videos=[video], **kwargs)
    assert not result.failed_videos and result.imported_frames == 1


def _vectors(ledger, video):
    ledger.start_stage(BATCH, video, "qdrant_vectors", "vectors")
    ledger.complete_stage(BATCH, video, "qdrant_vectors")
    ledger.activate_video(BATCH, video, required_stages=["vbs_frames", "qdrant_vectors"])


def test_new_transcript_keeps_visual_qa_active_until_frame_import(state):
    importer, kwargs = state
    ledger = kwargs["ledger"]
    _frames(state, A)
    _vectors(ledger, A)
    assert ledger.activate_batch(BATCH)
    previous = ledger.get_stage(BATCH, A, "qdrant_vectors")
    generation = ledger.retrieval_generation(BATCH)

    report = importer.import_whisper_asr(parts=("V3C3",), **kwargs)
    assert report.imported_videos == 2 and report.total_segments == report.empty_srt_files == 1
    assert ledger.is_batch_active(BATCH)
    assert ledger.retrieval_generation(BATCH) == generation + 1
    assert ledger.get_stage(BATCH, A, "qdrant_vectors") == previous
    assert ledger.list_video_ids(BATCH) == (A,)
    status = ledger.status_summary(BATCH)
    assert status.total_videos == status.active_videos == 1
    assert status.stage_counts["vbs_asr"]["completed"] == 2
    old = ledger.get_stage(BATCH, B, "vbs_asr")
    assert old["state"] == "completed"
    with pytest.raises(LedgerError):
        ledger.activate_video(BATCH, B)

    _frames(state, B)
    assert not ledger.is_batch_active(BATCH)
    assert not ledger.activate_batch_if_ready(BATCH)
    with pytest.raises(LedgerError, match="qdrant_vectors"):
        ledger.activate_video(BATCH, B, required_stages=["vbs_frames", "qdrant_vectors"])
    _vectors(ledger, B)
    assert ledger.activate_batch_if_ready(BATCH)
    assert ledger.get_stage(BATCH, B, "vbs_asr") == old
    assert importer.import_whisper_asr(parts=("V3C3",), **kwargs).skipped_videos == 2
    assert ledger.is_batch_active(BATCH)


def test_transcript_alone_cannot_activate_or_block_later_visual_work(state):
    importer, kwargs = state
    ledger = kwargs["ledger"]
    importer.import_whisper_asr(parts=("V3C3",), **kwargs)
    assert not ledger.is_batch_active(BATCH)
    assert not ledger.activate_batch_if_ready(BATCH)
    with pytest.raises(LedgerError):
        ledger.activate_batch(BATCH)
    _frames(state, A)
    assert not ledger.activate_batch_if_ready(BATCH)
    _vectors(ledger, A)
    assert ledger.activate_batch(BATCH)
    assert ledger.list_video_ids(BATCH) == (A,)


@pytest.mark.parametrize("stage", ["vbs_asr", "vbs_asr_meili"])
def test_legacy_whisper_receipt_no_longer_blocks_activation(state, stage):
    importer, kwargs = state
    ledger = kwargs["ledger"]
    _frames(state, A)
    _vectors(ledger, A)
    assert ledger.activate_batch(BATCH)
    ledger.register_video(BATCH, B, f"reference://{BATCH}/{B}")
    assert not ledger.is_batch_active(BATCH)
    assert not ledger.activate_batch_if_ready(BATCH)  # plain visual reservation
    fp = "vbs-whisper-srt-v1:" + hashlib.sha256(CUE).hexdigest()[:24]
    ledger.start_stage(BATCH, B, stage, fp)
    ledger.complete_stage(BATCH, B, stage)
    old = ledger.get_stage(BATCH, B, stage)
    assert not ledger.is_batch_active(BATCH)
    generation = ledger.retrieval_generation(BATCH)
    result = importer.import_whisper_asr(parts=("V3C3",), allowed_videos={B}, **kwargs)
    assert result.skipped_videos == int(stage == "vbs_asr")
    assert ledger.is_batch_active(BATCH)
    assert ledger.retrieval_generation(BATCH) == generation + 1

    _frames(state, B)
    assert not ledger.is_batch_active(BATCH)
    assert not ledger.activate_batch_if_ready(BATCH)
    _vectors(ledger, B)
    assert ledger.activate_batch_if_ready(BATCH)
    assert ledger.get_stage(BATCH, B, stage) == old


@pytest.mark.parametrize("guard", ["digest", "other_stage", "other_batch", "unrelated_fp"])
def test_never_exempt_unready_visual_or_unrelated_jobs(state, guard):
    _, kwargs = state
    ledger = kwargs["ledger"]
    batch = "aic26-b2" if guard == "other_batch" else BATCH
    ledger.register_batch(batch, "example")
    ledger.register_video(batch, A, "source")
    ledger.activate_video(batch, A)
    assert ledger.activate_batch(batch)
    ledger.register_video(
        batch, B, f"reference://{batch}/{B}", source_sha256="1" * 64 if guard == "digest" else None
    )
    fp = "unrelated" if guard == "unrelated_fp" else "vbs-whisper-srt-v1:" + "1" * 24
    ledger.start_stage(batch, B, "vbs_asr", fp)
    ledger.complete_stage(batch, B, "vbs_asr")
    if guard == "other_stage":
        ledger.start_stage(batch, B, "vbs_frames", "frames")
    assert not ledger.activate_batch_if_ready(batch)
    assert ledger.list_video_ids(batch) == (A, B)
    assert ledger.status_summary(batch).readiness == 0.5


def test_adding_whisper_does_not_hide_preexisting_visual_reservation(state):
    importer, kwargs = state
    ledger = kwargs["ledger"]
    _frames(state, A)
    _vectors(ledger, A)
    assert ledger.activate_batch(BATCH)
    ledger.register_video(BATCH, B, f"reference://{BATCH}/{B}")
    assert not ledger.is_batch_active(BATCH)
    importer.import_whisper_asr(parts=("V3C3",), **kwargs)
    assert not ledger.is_batch_active(BATCH)
    assert not ledger.activate_batch_if_ready(BATCH)
    assert ledger.list_video_ids(BATCH) == (A, B)
    assert ledger.status_summary(BATCH).pending_videos == 1


def test_legacy_transcript_does_not_bypass_unfinished_visual_work(state):
    importer, kwargs = state
    ledger = kwargs["ledger"]
    _frames(state, A)
    ledger.register_video(BATCH, B, f"reference://{BATCH}/{B}")
    fp = "vbs-whisper-srt-v1:" + hashlib.sha256(CUE).hexdigest()[:24]
    ledger.start_stage(BATCH, B, "vbs_asr", fp)
    ledger.complete_stage(BATCH, B, "vbs_asr")
    importer.import_whisper_asr(parts=("V3C3",), **kwargs)
    assert not ledger.is_batch_active(BATCH)
    assert not ledger.activate_batch_if_ready(BATCH)
    _vectors(ledger, A)
    assert ledger.activate_batch_if_ready(BATCH)
