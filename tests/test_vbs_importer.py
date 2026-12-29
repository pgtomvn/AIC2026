"""Offline CPU unit tests for VBS 2027 keyframe/ASR ingestion and DRES vbs2027 preview."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image

from scripts import build_embeddings, import_vbs, index_vectors
from src.indexing.vector_store import (
    VectorStore,
    qdrant_collection_storage_options,
    qdrant_for_batch,
)
from src.ingest.artifacts import ArtifactRepository
from src.ingest.ledger import JobLedger
from src.ingest.vbs_importer import (
    VbsImporter,
    decode_bytes_with_fallback,
    mvk1_frame_timestamp_ms,
    parse_duration_seconds,
    parse_srt_segments,
    resolve_vbs_data_root,
)
from src.retrieval.batch_scope import B01, BATCHES, VBS_BATCHES, search_batches
from src.retrieval.frame_resolution import BatchedFrameResolver
from src.retrieval.qa_media import CanonicalImageResolver
from src.submission.dres import install_dres_routes
from src.utils.io_helpers import configured_media_roots


class _FakeTextStore:
    def __init__(self) -> None:
        self.created = False
        self.documents: list[dict[str, Any]] = []

    def create_index(self) -> None:
        self.created = True

    def add_documents(self, docs: list[dict[str, Any]], *, batch_size: int = 1000) -> None:
        assert batch_size > 0
        self.documents.extend(docs)


class _FakeQdrantClient:
    def __init__(self) -> None:
        self.create_calls: list[dict[str, Any]] = []

    def collection_exists(self, *, collection_name: str) -> bool:
        del collection_name
        return False

    def create_collection(self, **kwargs: Any) -> None:
        self.create_calls.append(kwargs)

    def create_payload_index(self, **kwargs: Any) -> None:
        del kwargs


def _write_tiny_image(path: Path, fmt: str = "WEBP", color: tuple[int, int, int] = (20, 90, 160)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", (24, 16), color=color)
    img.save(path, format=fmt)


def _create_vbs_fixture(root: Path) -> Path:
    data_root = root / "external_vbs_data"
    v3c_kf = data_root / "v3c" / "keyframes"
    v3c_meta = root / "v3c_meta"

    # V3C video 1: 17236 (2 shots, 2 WebP images, cp1252 info JSON, 25 fps msb TSV)
    _write_tiny_image(v3c_kf / "17236" / "17236_00001200.webp", "WEBP", (10, 40, 200))
    _write_tiny_image(v3c_kf / "17236" / "17236_00005600.webp", "WEBP", (30, 180, 90))
    (v3c_kf / "17236.json").write_text(
        json.dumps(
            {
                "video_id": "17236",
                "source": "/V3C/small/V3C3/17236.mp4",
                "n_msb": 2,
                "max_width": 384,
                "shots": [
                    {
                        "shot": 1,
                        "start_ms": 0,
                        "end_ms": 2400,
                        "frame_ms": 1200,
                        "inside": True,
                        "file": "17236_00001200.webp",
                    },
                    {
                        "shot": 2,
                        "start_ms": 2440,
                        "end_ms": 8880,
                        "frame_ms": 5600,
                        "inside": True,
                        "file": "17236_00005600.webp",
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    info_17236 = v3c_meta / "V3C3" / "info" / "17236.json"
    info_17236.parent.mkdir(parents=True, exist_ok=True)
    # Encode with cp1252 smart quote \x92 to exercise non-UTF-8 V3C info fallback.
    cp1252_json = (
        '{"v3cId":"17236","title":"Diver\u2019s Reef Walk","description":"Sea turtle swim",'
        '"duration":9,"tags":["diving","turtle"],"categories":["nature"]}'
    ).encode("cp1252")
    info_17236.write_bytes(cp1252_json)
    msb_17236 = v3c_meta / "V3C3" / "msb" / "17236.tsv"
    msb_17236.parent.mkdir(parents=True, exist_ok=True)
    msb_17236.write_text(
        "startframe\tstarttime\tendframe\tendtime\n"
        "0\t0.0\t60\t2.4\n"
        "61\t2.44\t221\t8.88\n",
        encoding="utf-8",
    )

    # V3C video 2: 17237 (1 shot, 1 WebP image -> 3 WebP images total across 2 valid V3C videos)
    _write_tiny_image(v3c_kf / "17237" / "17237_00003000.webp", "WEBP", (200, 50, 50))
    (v3c_kf / "17237.json").write_text(
        json.dumps(
            {
                "video_id": "17237",
                "source": "/V3C/small/V3C3/17237.mp4",
                "n_msb": 1,
                "max_width": 384,
                "shots": [
                    {
                        "shot": 1,
                        "start_ms": 1000,
                        "end_ms": 5000,
                        "frame_ms": 3000,
                        "inside": True,
                        "file": "17237_00003000.webp",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    # Incomplete V3C video 17238: image directory and .json.part exist, but final 17238.json is absent
    _write_tiny_image(v3c_kf / "17238" / "17238_00001000.webp", "WEBP")
    (v3c_kf / "17238.json.part").write_text("{partial", encoding="utf-8")

    # Corrupt V3C video 17239: has final JSON but referenced WebP file is missing
    (v3c_kf / "17239.json").write_text(
        json.dumps(
            {
                "video_id": "17239",
                "shots": [
                    {
                        "shot": 1,
                        "start_ms": 0,
                        "end_ms": 1000,
                        "frame_ms": 500,
                        "inside": True,
                        "file": "missing.webp",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    # MVK 2.0 video: Tulamben_Jun2024/0028.json + 2 JPEGs + incomplete 0029 without JSON
    mvk2_loc = data_root / "mvk" / "mvk2" / "Tulamben_Jun2024"
    _write_tiny_image(mvk2_loc / "0028_00001.jpg", "JPEG", (10, 120, 220))
    _write_tiny_image(mvk2_loc / "0028_00002.jpg", "JPEG", (20, 140, 210))
    _write_tiny_image(mvk2_loc / "0029_00001.jpg", "JPEG", (90, 90, 90))
    (mvk2_loc / "0028.json").write_text(
        json.dumps(
            {
                "duration_s": 2.5,
                "fps": 59.94,
                "width": 1280,
                "height": 720,
                "sample_fps": 1.0,
                "frames": [
                    {"id": "00001", "file": "0028_00001.jpg", "time_ms": 0, "frame_idx": 0},
                    {"id": "00002", "file": "0028_00002.jpg", "time_ms": 1002, "frame_idx": 60},
                ],
            }
        ),
        encoding="utf-8",
    )

    # MVK 1.0 video: Jeju_Jul2022/0039.json + 2 selected_frames JPEGs
    mvk1_meta = data_root / "mvk" / "information" / "metadata" / "Jeju_Jul2022" / "0039.json"
    mvk1_meta.parent.mkdir(parents=True, exist_ok=True)
    _write_tiny_image(
        data_root / "mvk" / "information" / "selected_frames" / "Jeju_Jul2022" / "0039_00001.jpg",
        "JPEG",
    )
    _write_tiny_image(
        data_root / "mvk" / "information" / "selected_frames" / "Jeju_Jul2022" / "0039_00002.jpg",
        "JPEG",
    )
    mvk1_meta.write_text(
        json.dumps(
            {
                "camera_model": "GoPro Hero 10",
                "duration": "0:00:02 s",
                "fps": "30",
                "selected_frames": [
                    {
                        "id": ["00001", "00002"],
                        "path": [
                            "information/selected_frames/Jeju_Jul2022/0039_00001.jpg",
                            "information/selected_frames/Jeju_Jul2022/0039_00002.jpg",
                        ],
                    }
                ],
                "captions": [
                    {
                        "ClipCapCaption": [
                            "a diver next to a sea turtle.",
                            "coral reef underwater.",
                        ],
                        "id": ["00001", "00002"],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    # Whisper .srt archive with cp1252, utf-8-sig, utf-8, latin-1, and an empty .srt
    whisper_dir = data_root / "whisper_transcripts"
    whisper_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(whisper_dir / "V3C3.zip", "w", compression=zipfile.ZIP_DEFLATED) as zf:
        cp1252_srt = (
            "1\r\n"
            "00:00:01,000 --> 00:00:03,500\r\n"
            "\u201cWelcome to the diver\u2019s café!\u201d\r\n\r\n"
            "2\r\n"
            "00:00:04,500 --> 00:00:07,000\r\n"
            "Look at the sea turtle swimming by.\r\n"
        ).encode("cp1252")
        zf.writestr("V3C3/17236.srt", cp1252_srt)
        zf.writestr("V3C3/17236.txt", "ignored plain txt")

        bom_srt = (
            "\ufeff1\n00:00:02,000 --> 00:00:04,000\nRed car on a mountain road.\n"
        ).encode("utf-8")
        zf.writestr("V3C3/17237.srt", bom_srt)

        # Video without keyframes yet + empty .srt + raw latin-1 byte 0x81
        zf.writestr(
            "V3C3/17240.srt",
            "1\n00:00:00,500 --> 00:00:02,000\nUnindexed keyframe speech.\n".encode("utf-8"),
        )
        zf.writestr(
            "V3C3/17241.srt",
            b"1\n00:00:01,000 --> 00:00:02,000\nLatin1 byte \x81 token\n",
        )
        zf.writestr("V3C3/17242.srt", b"   \r\n ")

    return data_root


def test_v3c_explicit_ids_do_not_scan_unrelated_manifests(tmp_path: Path, monkeypatch) -> None:
    root = _create_vbs_fixture(tmp_path)
    importer = VbsImporter(data_root=root, v3c_metadata_root=tmp_path / "v3c_meta")

    def unexpected_scan(*args, **kwargs):
        pytest.fail("a selected batch must not enumerate unrelated files")

    monkeypatch.setattr(Path, "glob", unexpected_scan)
    selected = [" 17237 ", "17236", "17237", "17238", "../17239", "17239.json", "99999"]
    files = importer._discover_v3c(part="V3C3", videos=selected)
    assert [v for v, _ in files] == ["17236", "17237"]
    assert importer._discover_v3c(part="V3C1", videos=selected) == []
    assert importer._discover_v3c(part=None, videos=["../17236", " "]) == []


@pytest.mark.parametrize(
    "case",
    ["zero", "positive", "mismatch", "bad_end", "missing", "nonzero", "outside", "later", "negative_frame", "bool"],
)
def test_v3c_verified_negative_first_boundary(tmp_path: Path, case: str) -> None:
    root = _create_vbs_fixture(tmp_path)
    meta = tmp_path / "v3c_meta"
    path = root / "v3c/keyframes/17236.json"
    manifest = json.loads(path.read_bytes())
    row = manifest["shots"][int(case == "later")]
    row.update(start_ms=False if case == "bool" else -67, inside=case != "outside")
    row["frame_ms"] = {"zero": 0, "negative_frame": -1}.get(case, row["frame_ms"])
    path.write_text(json.dumps(manifest), encoding="utf-8")
    tsv = meta / "V3C3/msb/17236.tsv"
    if case == "missing":
        tsv.unlink()
    elif case != "mismatch":
        start = "1" if case == "nonzero" else "0"
        end = "2.5" if case == "bad_end" else "2.4"
        tsv.write_text(
            f"startframe\tstarttime\tendframe\tendtime\n{start}\t-0.067\t60\t{end}\n"
            "61\t2.44\t221\t8.88\n", encoding="utf-8"
        )
    imp = VbsImporter(data_root=root, v3c_metadata_root=meta)
    report = imp.import_keyframes(dataset="v3c", videos=["17236"], dry_run=True)
    assert report.ready_video_ids == (["17236"] if case in ("zero", "positive") else [])
    assert bool(report.failed_videos) == (case not in ("zero", "positive"))


@pytest.mark.parametrize("case", ["verified", "too_far", "missing", "mismatch", "outside", "bad"])
def test_v3c_rounding_requires_a_matching_msb_row(tmp_path: Path, case: str) -> None:
    root = _create_vbs_fixture(tmp_path)
    meta = tmp_path / "v3c_meta"
    manifest = root / "v3c/keyframes/17236.json"
    record = json.loads(manifest.read_bytes())
    record["shots"][0].update(inside=case != "outside", end_ms=1198 if case == "too_far" else 1199)
    manifest.write_text(json.dumps(record), encoding="utf-8")
    tsv = meta / "V3C3/msb/17236.tsv"
    if case == "missing":
        tsv.unlink()
    elif case != "mismatch":
        value = {"too_far": "1.198", "bad": "0/0"}.get(case, "1.199")
        tsv.write_text(tsv.read_text().replace("2.4\n", value + "\n"), encoding="utf-8")
    imp = VbsImporter(data_root=root, v3c_metadata_root=meta)
    report = imp.import_keyframes(dataset="v3c", videos=["17236"], dry_run=True)
    assert report.ready_video_ids == (["17236"] if case == "verified" else [])
    assert len(report.failed_videos) == int(case != "verified")


def test_v3c_import_skips_incomplete_isolates_corrupt_and_is_idempotent(tmp_path: Path) -> None:
    data_root = _create_vbs_fixture(tmp_path)
    repo = ArtifactRepository(tmp_path / "artifacts.sqlite3")
    repo.initialize()
    ledger = JobLedger(tmp_path / "jobs.sqlite3")
    ledger.initialize()
    meta_store = _FakeTextStore()

    importer = VbsImporter(
        data_root=data_root,
        v3c_metadata_root=tmp_path / "v3c_meta",
        verify_workers=2,
    )
    report = importer.import_keyframes(
        dataset="v3c",
        part="V3C3",
        repository=repo,
        ledger=ledger,
        metadata_store=meta_store,
    )

    # 17238 (no .json) is ignored; 17239 (missing.webp) is isolated in failed_videos; 17236 + 17237 succeed.
    assert report.discovered_videos == 3
    assert report.imported_videos == 2
    assert report.imported_frames == 3
    assert len(report.failed_videos) == 1
    assert report.failed_videos[0].video_id == "17239"
    assert report.info_encodings == {"cp1252": 1}
    assert len(meta_store.documents) == 1
    assert "Diver’s Reef Walk" in meta_store.documents[0]["title"]

    frames_17236 = list(repo.iter_frames(batch_id="vbs-v3c", video_id="17236"))
    assert len(frames_17236) == 2
    assert [f.keyframe_ordinal for f in frames_17236] == [1, 2]
    assert [f.timestamp_ms for f in frames_17236] == [1200, 5600]
    # 25 fps derived from msb/17236.tsv -> 1.2s * 25 = 30, 5.6s * 25 = 140
    assert [f.source_frame_idx for f in frames_17236] == [30, 140]
    assert repo.has_refinable_frames("vbs-v3c") is False

    # External image path resolves cleanly when vbs_data_root is configured.
    cfg = {"data": {"vbs_data_root": str(data_root)}}
    resolver = CanonicalImageResolver(configured_media_roots(cfg, project_root=tmp_path))
    resolved_img = resolver.resolve(frames_17236[0])
    assert resolved_img.width == 24 and resolved_img.height == 16

    # Re-running is idempotent: 2 already-completed videos are skipped via JobLedger.
    second = importer.import_keyframes(
        dataset="v3c",
        part="V3C3",
        repository=repo,
        ledger=ledger,
    )
    assert second.imported_videos == 0
    assert second.skipped_videos == 2
    assert len(list(repo.iter_frames(batch_id="vbs-v3c"))) == 3


def test_mvk2_and_mvk1_import_canonical_location_stem_and_timestamps(tmp_path: Path) -> None:
    data_root = _create_vbs_fixture(tmp_path)
    repo = ArtifactRepository(tmp_path / "artifacts.sqlite3")
    repo.initialize()
    ledger = JobLedger(tmp_path / "jobs.sqlite3")
    ledger.initialize()
    meta_store = _FakeTextStore()
    importer = VbsImporter(data_root=data_root, verify_workers=1)

    mvk2_report = importer.import_keyframes(
        dataset="mvk2",
        repository=repo,
        ledger=ledger,
        metadata_store=meta_store,
    )
    assert mvk2_report.discovered_videos == 1  # incomplete 0029 without .json is ignored
    assert mvk2_report.imported_videos == 1
    mvk2_frames = list(repo.iter_frames(batch_id="vbs-mvk2"))
    assert [f.video_id for f in mvk2_frames] == [
        "Tulamben_Jun2024_0028",
        "Tulamben_Jun2024_0028",
    ]
    assert [f.keyframe_ordinal for f in mvk2_frames] == [1, 2]
    assert [f.timestamp_ms for f in mvk2_frames] == [0, 1002]
    assert [f.source_frame_idx for f in mvk2_frames] == [0, 60]

    mvk1_report = importer.import_keyframes(
        dataset="mvk1",
        repository=repo,
        ledger=ledger,
        metadata_store=meta_store,
    )
    assert mvk1_report.imported_videos == 1
    mvk1_frames = list(repo.iter_frames(batch_id="vbs-mvk1"))
    assert [f.video_id for f in mvk1_frames] == ["Jeju_Jul2022_0039", "Jeju_Jul2022_0039"]
    assert [f.keyframe_ordinal for f in mvk1_frames] == [1, 2]
    assert [f.timestamp_ms for f in mvk1_frames] == [500, 1500]
    assert any("sea turtle" in doc["text"] for doc in meta_store.documents)


def test_whisper_srt_zip_encodings_empty_file_and_frame_resolution(tmp_path: Path) -> None:
    data_root = _create_vbs_fixture(tmp_path)
    repo = ArtifactRepository(tmp_path / "artifacts.sqlite3")
    repo.initialize()
    ledger = JobLedger(tmp_path / "jobs.sqlite3")
    ledger.initialize()
    asr_store = _FakeTextStore()
    importer = VbsImporter(
        data_root=data_root,
        v3c_metadata_root=tmp_path / "v3c_meta",
    )
    importer.import_keyframes(dataset="v3c", repository=repo, ledger=ledger)

    asr_report = importer.import_whisper_asr(
        batch_id="vbs-v3c",
        repository=repo,
        ledger=ledger,
        asr_store=asr_store,
        parts=("V3C3",),
    )
    assert asr_report.total_srt_files == 5
    assert asr_report.empty_srt_files == 1
    assert asr_report.failed_files == []
    assert asr_report.encodings == {
        "cp1252": 1,
        "utf-8-sig": 1,
        "utf-8": 2,
        "latin-1": 1,
    }
    assert asr_report.total_segments == 5
    assert len(asr_store.documents) == 5
    assert any("diver’s café" in doc["text"] for doc in asr_store.documents)

    # Idempotent re-run skips all 5 videos.
    asr_second = importer.import_whisper_asr(
        batch_id="vbs-v3c",
        repository=repo,
        ledger=ledger,
        asr_store=asr_store,
        parts=("V3C3",),
    )
    assert asr_second.imported_videos == 0
    assert asr_second.skipped_videos == 5

    # BatchedFrameResolver maps ASR hit on 17236 (with keyframes) to nearest shot frame,
    # and safely returns None for 17240 (which has no keyframes yet).
    resolver = BatchedFrameResolver(repo)
    resolver.begin_request()
    hit_with_kf = next(d for d in asr_store.documents if d["video_id"] == "17236" and d["start_ms"] == 4500)
    resolved_hit = resolver({"id": hit_with_kf["id"], "score": 1.0, "payload": hit_with_kf})
    assert resolved_hit is not None
    assert resolved_hit["payload"]["timestamp_ms"] == 5600
    assert resolved_hit["payload"]["source_frame_idx"] == 140

    hit_without_kf = next(d for d in asr_store.documents if d["video_id"] == "17240")
    assert resolver({"id": hit_without_kf["id"], "score": 1.0, "payload": hit_without_kf}) is None


def test_dres_vbs2027_preview_for_imported_v3c_and_mvk2_frames(tmp_path: Path) -> None:
    data_root = _create_vbs_fixture(tmp_path)
    v3c = data_root / "v3c" / "keyframes"
    _write_tiny_image(v3c / "04318" / "frame.webp")
    (v3c / "04318.json").write_text(json.dumps({
        "video_id": "04318",
        "shots": [{"file": "frame.webp", "start_ms": 10, "end_ms": 75, "frame_ms": 33}],
    }), encoding="utf-8")
    repo = ArtifactRepository(tmp_path / "artifacts.sqlite3")
    repo.initialize()
    importer = VbsImporter(data_root=data_root, v3c_metadata_root=tmp_path / "v3c_meta")
    importer.import_keyframes(dataset="v3c", repository=repo)
    importer.import_keyframes(dataset="mvk2", repository=repo)
    importer.import_keyframes(dataset="mvk1", repository=repo)

    dres_cfg = {
        "profile": "vbs2027",
        "collections": {"v3c": "", "mvk": "", "lhe": ""},
        "profiles": {
            "vbs2027": {
                "qa_answer_spec": "",
                "trake_enabled": False,
                "require_running_task": True,
                "log_results": True,
                "log_queries": True,
                "formats": {"qa_text": "{answer}", "kis_end_offset_ms": 0},
            }
        },
        "submission_log": str(tmp_path / "dres.jsonl"),
    }
    app = FastAPI()
    install_dres_routes(
        app,
        SimpleNamespace(config={"services": {"dres": dres_cfg}}, artifact_repository=repo),
    )
    client = TestClient(app)

    for batch, video, ms in [("vbs-v3c", "04318", 33), ("vbs-mvk1", "Jeju_Jul2022_0039", 500)]:
        frame = next(repo.iter_frames(batch_id=batch, video_id=video))
        response = client.post("/v1/dres/preview", json={
            "task": "kis",
            "frame": {"batch_id": batch, "video_id": video, "source_frame_idx": frame.source_frame_idx},
        })
        assert response.status_code == 200
        assert response.json()["body"] == {"answerSets": [{"answers": [
            {"mediaItemName": video, "start": ms, "end": ms}
        ]}]}

    # 1. V3C frame preview -> 5-digit mediaItemName, start == end == 5600
    v3c_resp = client.post(
        "/v1/dres/preview",
        json={
            "task": "kis",
            "frame": {
                "batch_id": "vbs-v3c",
                "video_id": "17236",
                "source_frame_idx": 140,
            },
        },
    )
    assert v3c_resp.status_code == 200
    v3c_answer = v3c_resp.json()["body"]["answerSets"][0]["answers"][0]
    assert v3c_answer == {"mediaItemName": "17236", "start": 5600, "end": 5600}

    # 2. MVK 2.0 frame preview -> Location_stem mediaItemName, start == end == 1002
    mvk2_resp = client.post(
        "/v1/dres/preview",
        json={
            "task": "kis",
            "frame": {
                "batch_id": "vbs-mvk2",
                "video_id": "Tulamben_Jun2024_0028",
                "source_frame_idx": 60,
            },
        },
    )
    assert mvk2_resp.status_code == 200
    mvk2_answer = mvk2_resp.json()["body"]["answerSets"][0]["answers"][0]
    assert mvk2_answer == {
        "mediaItemName": "Tulamben_Jun2024_0028",
        "start": 1002,
        "end": 1002,
    }


def test_qdrant_quantization_options_and_vbs_batch_scope(tmp_path: Path) -> None:
    qdrant_cfg = {
        "batch_storage": {
            "vbs-*": {
                "on_disk": True,
                "hnsw_on_disk": True,
                "scalar_quantization": "int8",
                "quantization_always_ram": True,
                "quantization_quantile": 0.99,
            }
        }
    }
    assert qdrant_collection_storage_options(qdrant_cfg, B01) == {}
    opts = qdrant_collection_storage_options(qdrant_cfg, "vbs-v3c")
    assert opts == {
        "on_disk": True,
        "hnsw_on_disk": True,
        "scalar_quantization": "int8",
        "quantization_always_ram": True,
        "quantization_quantile": 0.99,
    }

    fake_client = _FakeQdrantClient()
    quant_store = VectorStore(
        url="http://127.0.0.1:6333",
        collection_name="aic_native_vbs-v3c_test",
        vector_size=768,
        **opts,
    )
    quant_store._client = fake_client
    quant_store.create_collection()
    assert len(fake_client.create_calls) == 1
    call = fake_client.create_calls[0]
    assert call["vectors_config"].on_disk is True
    assert call["hnsw_config"].on_disk is True
    assert call["quantization_config"].scalar.always_ram is True

    # Default VectorStore passes zero quantization/hnsw kwargs to preserve existing behavior.
    default_client = _FakeQdrantClient()
    plain_store = VectorStore(url="http://127.0.0.1:6333", collection_name="plain", vector_size=768)
    plain_store._client = default_client
    plain_store.create_collection()
    assert set(default_client.create_calls[0]) == {"collection_name", "vectors_config"}

    # Batch scope keeps AIC federation strictly scoped to B01/B02 while supporting VBS opt-in.
    cfg_default = {"retrieval": {"all_batches": {"enabled": True}}}
    assert search_batches(cfg_default, B01) == BATCHES
    assert search_batches(cfg_default, "vbs-v3c") == ("vbs-v3c",)
    cfg_vbs_all = {
        "retrieval": {
            "all_batches": {"enabled": True},
            "vbs_all_batches": {"enabled": True, "batches": list(VBS_BATCHES)},
        }
    }
    assert search_batches(cfg_vbs_all, "vbs-v3c") == VBS_BATCHES

    # CLI --dry-run smoke test
    data_root = _create_vbs_fixture(tmp_path)
    report_path = tmp_path / "dry_report.json"
    rc = import_vbs.main(
        [
            "--dataset",
            "v3c",
            "--part",
            "V3C3",
            "--limit",
            "1",
            "--dry-run",
            "--data-root",
            str(data_root),
            "--v3c-metadata-root",
            str(tmp_path / "v3c_meta"),
            "--import-asr",
            "--report-out",
            str(report_path),
        ]
    )
    assert rc == 0
    saved = json.loads(report_path.read_text(encoding="utf-8"))
    assert saved["dry_run"] is True
    assert saved["keyframes"]["imported_videos"] == 1
    assert saved["asr"]["total_srt_files"] == 1
    assert saved["asr"]["total_segments"] == 2


def test_helper_parsers_cover_durations_mvk1_clamping_and_srt_edge_cases() -> None:
    assert parse_duration_seconds("10.47 s") == 10.47
    assert parse_duration_seconds("0:01:05 s") == 65.0
    assert mvk1_frame_timestamp_ms(1, duration_s=10.47) == 500
    assert mvk1_frame_timestamp_ms(11, duration_s=10.47) == 10469
    decoded, enc = decode_bytes_with_fallback(b"\xef\xbb\xbfhello")
    assert decoded == "hello" and enc == "utf-8-sig"
    segs = parse_srt_segments(
        "1\n00:00:05.200 --> 00:00:04.000\n<i>Clamped</i> &amp; cleaned\n\n"
        "2\n00:00:06.000 --> 00:00:07.000\n...\n",
        batch_id="vbs-v3c",
        video_id="00001",
    )
    assert len(segs) == 2
    assert segs[0].start_ms == 5200 and segs[0].end_ms == 5200
    assert segs[0].text_nfc == "Clamped & cleaned"
    assert segs[1].text_accent_folded.strip() != ""


def _state(tmp_path: Path) -> tuple[ArtifactRepository, JobLedger]:
    repo = ArtifactRepository(tmp_path / "frames.sqlite3")
    ledger = JobLedger(tmp_path / "ledger.sqlite3")
    repo.initialize()
    ledger.initialize()
    return repo, ledger


@pytest.mark.parametrize("damage", ["empty", "bad_webp", "out_of_shot", "traversal", "wrong_id", "partial"])
def test_bad_manifest_or_pixels_only_reject_one_video(tmp_path: Path, damage: str) -> None:
    root = _create_vbs_fixture(tmp_path)
    folder = root / "v3c" / "keyframes"
    path = folder / "17236.json"
    data = json.loads(path.read_bytes())
    shot = data["shots"][0]
    if damage in {"empty", "bad_webp"}:
        image = folder / "17236" / shot["file"]
        image.write_bytes(b"" if damage == "empty" else image.read_bytes()[:22])
    elif damage == "out_of_shot":
        shot.update(start_ms=66, end_ms=66, frame_ms=67)
    elif damage == "traversal":
        shot["file"] = "../17237/17237_00003000.webp"
    elif damage == "wrong_id":
        data["video_id"] = "04318"
    else:
        data["n_msb"] += 1
    path.write_text(json.dumps(data), encoding="utf-8")
    repo, ledger = _state(tmp_path)
    result = VbsImporter(data_root=root, v3c_metadata_root=tmp_path / "v3c_meta").import_keyframes(
        dataset="v3c", videos=["17236", "17237"], repository=repo, ledger=ledger,
    )
    assert [err.video_id for err in result.failed_videos] == ["17236"]
    assert repo.video_frame_counts("vbs-v3c") == {"17237": 1}
    assert ledger.get_stage("vbs-v3c", "17236", "vbs_frames") is None


@pytest.mark.parametrize("damage", ["truncated", "missing_idx", "duplicate_idx", "negative_ms"])
def test_mvk2_never_invents_source_coordinates(tmp_path: Path, damage: str) -> None:
    root = _create_vbs_fixture(tmp_path)
    loc = root / "mvk" / "mvk2" / "Tulamben_Jun2024"
    manifest = json.loads((loc / "0028.json").read_bytes())
    frame = manifest["frames"][1]
    if damage == "truncated":
        image = loc / frame["file"]
        image.write_bytes(image.read_bytes()[:-6])
        with Image.open(image) as header:
            header.verify()  # Headers alone do not catch this damage.
    elif damage == "missing_idx":
        del frame["frame_idx"]
    elif damage == "duplicate_idx":
        frame["frame_idx"] = 0
    else:
        frame["time_ms"] = -1
    (loc / "0028.json").write_text(json.dumps(manifest), encoding="utf-8")
    (loc / "0028.tmp.json").write_text("{}", encoding="utf-8")
    report = VbsImporter(data_root=root).import_keyframes(dataset="mvk2", dry_run=True)
    assert report.discovered_videos == 1
    assert report.imported_frames == 0
    assert report.failed_videos[0].video_id == "Tulamben_Jun2024_0028"


def test_same_mvk_stem_in_two_locations_and_limit_resume(tmp_path: Path) -> None:
    root = _create_vbs_fixture(tmp_path)
    loc = root / "mvk" / "mvk2" / "Tulamben_Jun2024"
    other = loc.parent / "BigIsland_Jan2023"
    for i in (1, 2):
        _write_tiny_image(other / f"0028_{i:05d}.jpg", "JPEG")
    (other / "0028.json").write_bytes((loc / "0028.json").read_bytes())
    repo, ledger = _state(tmp_path)
    importer = VbsImporter(data_root=root)
    kwargs = dict(dataset="mvk2", repository=repo, ledger=ledger, limit=1)
    assert importer.import_keyframes(**kwargs).imported_video_ids == ["BigIsland_Jan2023_0028"]
    assert importer.import_keyframes(**kwargs).imported_video_ids == ["Tulamben_Jun2024_0028"]
    assert importer.import_keyframes(**kwargs).skipped_videos == 2
    assert repo.video_frame_counts("vbs-mvk2") == {
        "BigIsland_Jan2023_0028": 2, "Tulamben_Jun2024_0028": 2,
    }
    with pytest.raises(ValueError):
        importer.import_keyframes(**kwargs, batch_id=B01)
    with pytest.raises(ValueError):
        importer.import_keyframes(**kwargs, location="../mvk2")


def test_asr_meili_backfill_after_sqlite_only_and_failed_write(tmp_path: Path) -> None:
    importer = VbsImporter(data_root=_create_vbs_fixture(tmp_path))
    repo, ledger = _state(tmp_path)
    kwargs = dict(repository=repo, ledger=ledger, parts=("V3C3",))
    assert importer.import_whisper_asr(**kwargs).total_segments == 5

    class OfflineStore(_FakeTextStore):
        def add_documents(self, docs: list[dict], **kwargs: Any) -> None:
            raise ConnectionError("service offline")

    with pytest.raises(ConnectionError):
        importer.import_whisper_asr(**kwargs, asr_store=OfflineStore())
    assert ledger.get_stage("vbs-v3c", "17236", "vbs_asr_meili") is None
    store = _FakeTextStore()
    actual = importer.import_whisper_asr(**kwargs, asr_store=store, chunk_size=2)
    assert actual.meili_indexed_documents == 5
    assert importer.import_whisper_asr(**kwargs, asr_store=store).skipped_videos == 5
    assert len(store.documents) == len({d["id"] for d in store.documents}) == 5
    assert repo.count_text_segments("vbs-v3c", kind="asr") == 5


def test_whisper_reports_missing_archive_bad_ids_and_malformed_nonempty_cues(tmp_path: Path) -> None:
    archive = tmp_path / "whisper_transcripts" / "V3C3.zip"
    archive.parent.mkdir()
    with zipfile.ZipFile(archive, "w") as stream:
        stream.writestr("17236.srt", "not a cue")
        stream.writestr("12.srt", "wrong ID")
        stream.writestr("17237.srt", "1\n00:00:01,500 --> 00:00:02,500\nsource \ufffd\n")
    report = VbsImporter(data_root=tmp_path).import_whisper_asr(dry_run=True)
    assert len(report.failed_files) == 4
    assert report.files_with_replacement_chars == report.total_segments == 1
    assert not list(tmp_path.rglob("*.srt"))


def test_vbs_config_does_not_discover_external_drives_or_mix_aic(tmp_path: Path) -> None:
    assert resolve_vbs_data_root({}) == import_vbs.PROJECT_ROOT / "data"
    assert resolve_vbs_data_root({"data": {"vbs_data_root": str(tmp_path)}}) == tmp_path
    cfg = {"retrieval": {"vbs_all_batches": {"enabled": True, "batches": [B01]}}}
    with pytest.raises(ValueError):
        search_batches(cfg, "vbs-v3c")


@pytest.mark.parametrize("bad", ["vectors", "hnsw", "quant", "ram"])
def test_qdrant_rejects_unsafe_existing_collection(bad: str) -> None:
    store = VectorStore(collection_name="vbs-test", vector_size=768, on_disk=True,
                        hnsw_on_disk=True, scalar_quantization="int8")
    config = SimpleNamespace(
        params=SimpleNamespace(vectors=SimpleNamespace(
            on_disk=bad != "vectors", size=768, distance="Cosine",
        )),
        hnsw_config=SimpleNamespace(on_disk=bad != "hnsw"),
        quantization_config=None if bad == "quant" else SimpleNamespace(
            scalar=SimpleNamespace(type="int8", always_ram=bad != "ram")
        ),
    )
    store._client = SimpleNamespace(
        collection_exists=lambda **kwargs: True,
        get_collection=lambda **kwargs: SimpleNamespace(config=config),
    )
    with pytest.raises(ValueError, match="requires"):
        store.create_collection()


def test_embedding_resume_checks_payload_and_isolates_late_image_failure(tmp_path: Path) -> None:
    root = _create_vbs_fixture(tmp_path)
    repo, ledger = _state(tmp_path)
    VbsImporter(data_root=root, v3c_metadata_root=tmp_path / "v3c_meta").import_keyframes(
        dataset="v3c", repository=repo, ledger=ledger,
    )
    out = tmp_path / "embeddings"
    calls = []

    class Encoder:
        fingerprint = "offline"

        def encode_rgb_224_uint8(self, batch: np.ndarray) -> np.ndarray:
            assert batch.dtype == np.uint8 and batch.shape[1:] == (3, 224, 224)
            calls.append(len(batch))
            return np.ones((len(batch), 3), dtype=np.float32)

    config = {
        "data": {"artifact_db": str(repo.path), "vbs_data_root": str(root)},
        "models": {"visual": {"embedding_dim": 3, "batch_size": 1, "max_batch_size": 2}},
    }
    kwargs = dict(batch_id="vbs-v3c", config=config, encoder=Encoder(), output_dir=out, workers=2)
    assert build_embeddings.build_embeddings_for_batch(**kwargs)["encoded_frames"] == 3
    assert build_embeddings.build_embeddings_for_batch(**kwargs)["resumed_frames"] == 3
    assert np.load(out / "17236.npy").dtype == np.float16
    mapping = out / "17236.json"
    old = json.loads(mapping.read_bytes())
    old["frames"][0]["timestamp_ms"] += 1
    mapping.write_text(json.dumps(old), encoding="utf-8")
    assert build_embeddings.build_embeddings_for_batch(**kwargs)["encoded_frames"] == 2
    assert calls == [3, 2]
    (root / "v3c/keyframes/17236/17236_00001200.webp").write_bytes(b"damaged")
    result = build_embeddings.build_embeddings_for_batch(**kwargs, force=True)
    assert set(result["failed_videos"]) == {"17236"}
    assert result["encoded_frames"] == 1


@pytest.mark.parametrize("hnsw_on_disk", [True, False])
def test_vector_resume_tracks_matrix_middle_payload_and_empty_collection(
    tmp_path: Path, hnsw_on_disk: bool
) -> None:
    class Store:
        collection_name = "native_vbs-v3c"

        def __init__(self) -> None:
            self.points: dict[str, Any] = {}

        def create_collection(self, *, recreate: bool) -> None:
            assert not recreate

        def count(self) -> int:
            return len(self.points)

        def has_points(self, ids: list[str]) -> bool:
            return all(point_id in self.points for point_id in ids)

        def upsert(self, ids: list[str], matrix: np.ndarray, frames: list[dict]) -> None:
            self.points.update(zip(ids, zip(matrix, frames, strict=True), strict=True))

    repo, ledger = _state(tmp_path)
    importer = VbsImporter(data_root=_create_vbs_fixture(tmp_path), v3c_metadata_root=tmp_path / "v3c_meta")
    importer.import_keyframes(dataset="v3c", repository=repo, ledger=ledger, videos=["17236"])
    batch = "vbs-v3c"
    frames = [f.to_dict() for f in repo.iter_frames(batch_id=batch)]
    data = {"frames": frames, "batch_id": batch, "video_id": "17236", "model_fingerprint": "cpu"}
    matrix = np.ones((2, 3), dtype=np.float16)
    np.save(tmp_path / "17236.npy", matrix)
    (tmp_path / "17236.json").write_text(json.dumps(data), encoding="utf-8")
    store = Store()
    opts = {
        "data": {"catalog_db": str(ledger.path)},
        "models": {"visual": {"embedding_dim": 3}},
        "services": {"qdrant": {"collections": {"native_frames": "native_{batch}"},
            "batch_storage": {"vbs-*": {"on_disk": True, "hnsw_on_disk": hnsw_on_disk,
                                       "scalar_quantization": "int8"}}}},
    }
    kwargs = dict(embeddings_dir=tmp_path, batch_id=batch, skip_indexed=True, config=opts, store=store)
    assert index_vectors.index_embeddings_directory(**kwargs)["indexed"] == 2
    assert ledger.activate_batch_if_ready(batch)
    assert index_vectors.index_embeddings_directory(**kwargs)["skipped_videos"] == 1
    matrix[0, 0] = 0
    np.save(tmp_path / "17236.npy", matrix)
    assert index_vectors.index_embeddings_directory(**kwargs)["indexed"] == 2
    frames[0]["timestamp_ms"] += 1
    (tmp_path / "17236.json").write_text(json.dumps(data), encoding="utf-8")
    assert index_vectors.index_embeddings_directory(**kwargs)["indexed"] == 2
    assert store.count() == 2
    store.points.clear()
    assert index_vectors.index_embeddings_directory(**kwargs)["indexed"] == 2
    with pytest.raises(ValueError, match="int8"):
        index_vectors.index_embeddings_directory(**kwargs, scalar_quantization="none")


def test_cli_video_selection_scopes_all_stages(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = _create_vbs_fixture(tmp_path)
    repo, ledger = _state(tmp_path)
    config = {
        "data": {"artifact_db": str(repo.path), "catalog_db": str(ledger.path)},
        "models": {"visual": {"model_name": "stub", "device": "cpu", "cache_dir": str(tmp_path)}},
        "services": {"qdrant": {"collections": {"native_frames": "native_{batch}"}}},
    }
    monkeypatch.setattr(import_vbs, "load_config", lambda: config)
    calls = []

    def observe(**kwargs: Any) -> dict:
        calls.append(set(kwargs["video_ids"]))
        return {"failed_videos": {}}

    monkeypatch.setattr(build_embeddings, "build_embeddings_for_batch", observe)
    monkeypatch.setattr(index_vectors, "index_embeddings_directory", observe)
    args = ["--dataset", "v3c", "--data-root", str(root), "--v3c-metadata-root",
            str(tmp_path / "v3c_meta"), "--part", "V3C3", "--index-qdrant", "--embed", "--import-asr"]
    assert import_vbs.main([*args, "--limit", "1"]) == 0
    assert import_vbs.main([*args, "--videos", "17237"]) == 0
    assert import_vbs.main([*args, "--skip-keyframes", "--videos", "17236"]) == 0
    assert calls == [{"17236"}, {"17236"}, {"17237"}, {"17237"}, {"17236"}, {"17236"}]
    assert repo.count_text_segments("vbs-v3c", kind="asr") == 3


def test_limit_retries_interrupted_index_without_adding_another_video(tmp_path: Path) -> None:
    repo, ledger = _state(tmp_path)
    importer = VbsImporter(data_root=_create_vbs_fixture(tmp_path), v3c_metadata_root=tmp_path / "v3c_meta")
    kwargs = dict(dataset="v3c", repository=repo, ledger=ledger, limit=1)
    assert importer.import_keyframes(**kwargs).ready_video_ids == ["17236"]
    resumed = importer.import_keyframes(**kwargs, resume_stages=("qdrant_vectors",))
    assert resumed.ready_video_ids == ["17236"] and resumed.imported_frames == 0
    assert repo.video_frame_counts("vbs-v3c") == {"17236": 2}


def test_vbs_endpoint_applies_to_both_transports_without_changing_aic(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.runtime import build_pipeline
    from src.utils.io_helpers import load_config

    monkeypatch.setenv("AIC_VBS_QDRANT_PORT", "16443")
    monkeypatch.setenv("QDRANT_URL", "http://127.0.0.1:6333")
    monkeypatch.setenv("QDRANT_API_KEY", "test-only")
    config = load_config()
    base = config["services"]["qdrant"]
    for batch in (*VBS_BATCHES, "vbs-v3c-pilot", B01):
        config["runtime"]["default_batch_id"] = batch
        channel = build_pipeline(config).dense_channels[0].store
        store = channel.for_batch(batch)
        with pytest.raises(ValueError, match="other Qdrant"):
            channel.for_batch("vbs-mvk2" if batch == B01 else B01)
        port = 6333 if batch == B01 else 16443
        assert (store.url, store.grpc_port) == (f"http://127.0.0.1:{port}", port + 1)
        assert store._client_kwargs().get("timeout") == (None if batch == B01 else 8)
        if batch != B01:
            assert qdrant_for_batch(base, batch)["timeout_seconds"] == 60
        assert store.api_key == base.get("api_key")
    assert base["url"] == "http://127.0.0.1:6333"
    assert qdrant_for_batch({**base, "vbs_http_port": None}, "vbs-v3c")["url"] == base["url"]


def test_separate_qdrant_ignores_retained_pilot_in_discovery() -> None:
    from src.indexing.vector_store import BatchVectorStore

    store = BatchVectorStore(
        url="http://127.0.0.1:6333", collection_template="native_{batch}",
        vector_size=768, vbs_scope=False,
    )
    store._client = SimpleNamespace(get_collections=lambda: {
        "collections": [{"name": "native_vbs-v3c"}, {"name": "native_aic26-b2"}],
    })
    assert store._selected_collection_names(None) == ["native_aic26-b2"]
    with pytest.raises(ValueError, match="other Qdrant"):
        store._selected_collection_names({"batch_id": ["aic26-b2", "vbs-mvk1"]})


@pytest.mark.parametrize("port", [6332, 6333, 6334, 65535, 0, True, 1234.5])
def test_reject_colliding_or_invalid_vbs_ports(port: object) -> None:
    options = {"url": "http://127.0.0.1:6333", "grpc_port": 6334, "vbs_http_port": port}
    with pytest.raises(ValueError):
        qdrant_for_batch(options, "vbs-mvk1")
    assert qdrant_for_batch(options, B01) == options


def test_limited_pass_retries_receipts_for_a_different_qdrant(tmp_path: Path) -> None:
    repo, ledger = _state(tmp_path)
    importer = VbsImporter(data_root=_create_vbs_fixture(tmp_path), v3c_metadata_root=tmp_path / "v3c_meta")
    batch = "vbs-v3c"
    kwargs = dict(dataset="v3c", repository=repo, ledger=ledger, limit=1)
    assert importer.import_keyframes(**kwargs).ready_video_ids == ["17236"]
    service = {"collections": {"native_frames": "native_{batch}"}, "vbs_http_port": 6343}
    prefix = index_vectors.vector_receipt_prefix(service, batch)
    stage = "qdrant_vectors"
    ledger.start_stage(batch, "17236", stage, prefix + "matrix")
    ledger.complete_stage(batch, "17236", stage)
    assert importer.import_keyframes(
        **kwargs, resume_stages=(stage,), resume_prefixes={stage: prefix}
    ).ready_video_ids == ["17237"]
    service["vbs_http_port"] = 6353
    other = index_vectors.vector_receipt_prefix(service, batch)
    assert importer.import_keyframes(
        **kwargs, resume_stages=(stage,), resume_prefixes={stage: other}
    ).ready_video_ids == ["17236"]


def test_mvk1_rejects_cross_location_and_missing_ordinal(tmp_path: Path) -> None:
    root = _create_vbs_fixture(tmp_path)
    path = root / "mvk/information/metadata/Jeju_Jul2022/0039.json"
    doc = json.loads(path.read_bytes())
    selected = doc["selected_frames"][0]
    other = "information/selected_frames/Other/0039_00001.jpg"
    _write_tiny_image(root / "mvk" / other, "JPEG")
    selected["path"][0] = other
    path.write_text(json.dumps(doc), encoding="utf-8")
    importer = VbsImporter(data_root=root)
    result = importer.import_keyframes(dataset="mvk1", dry_run=True)
    assert "location" in result.failed_videos[0].reason
    selected["id"][0] = "00003"
    path.write_text(json.dumps(doc), encoding="utf-8")
    result = importer.import_keyframes(dataset="mvk1", dry_run=True)
    assert "consecutive" in result.failed_videos[0].reason
