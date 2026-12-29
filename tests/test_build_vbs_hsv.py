"""Offline coverage of the opt-in descriptor builder and queue boundary."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from scripts import build_vbs_hsv as builder
from scripts import index_vbs_corpus as queue
from src.contracts import FrameRecord
from src.ingest.artifacts import ArtifactRepository
from src.retrieval.hsv_config import configured_hsv_index
from src.runtime import build_runtime
from src.utils.io_helpers import load_config


def _source(tmp_path: Path, *, ready: bool = True) -> dict:
    path = tmp_path / "source.sqlite3"
    repo = ArtifactRepository(path)
    repo.initialize()
    image = tmp_path / "a.png"
    Image.new("RGB", (12, 14), color="blue").save(image)
    repo.upsert_frames(
        [
            FrameRecord(
                batch_id="vbs-v3c", video_id="00001", source_frame_idx=i, keyframe_ordinal=i + 1,
                timestamp_ms=i * 40, pts=i, time_base="1/25", fps_num=25, fps_den=1,
                shot_id="s1", sampling_reasons=("scene",), image_uri=str(image),
                video_uri="reference://00001", source_sha256="d" * 64, extractor_version="sample",
            )
            for i in range(33)
        ],
        index_ready=ready,
    )
    cfg = load_config()
    cfg["runtime"]["default_batch_id"] = "vbs-v3c"
    cfg["data"].update(artifact_db=str(path), allowed_media_roots=[str(tmp_path)])
    cfg["retrieval"]["advanced_kis"]["vbs_hsv_index"] = {
        "enabled": False, "path": str(tmp_path / "cache/descriptor.sqlite3")
    }
    return cfg


def test_build_uses_same_normalization_as_runtime_and_is_idempotent(tmp_path, monkeypatch):
    cfg = _source(tmp_path)
    monkeypatch.setattr(builder, "_disk_guard", lambda _: None)
    assert configured_hsv_index(cfg) is None
    index = configured_hsv_index(cfg, for_write=True)
    assert builder.build(cfg, "v3c", ["00001"])["frames"] == 33
    assert not index.path.parent.exists()
    assert builder.build(cfg, "v3c", ["00001"], write=True)["written"] == 33
    report = builder.build(cfg, "v3c", ["00001"], write=True)
    assert report["written"] == 0 and report["reused"] == 33 and index.count() == 33
    cfg["retrieval"]["advanced_kis"]["vbs_hsv_index"]["enabled"] = True
    verifier = build_runtime(cfg).pipeline.advanced_reranker.color_verifier
    repo = ArtifactRepository(cfg["data"]["artifact_db"])
    repo.initialize()
    frames = repo.list_frames("vbs-v3c", "00001")
    assert len(verifier.index.lookup(frames, verifier.resolver)) == 33
    cfg["runtime"]["default_batch_id"] = "aic25-b1-reference"
    assert build_runtime(cfg).pipeline.advanced_reranker.color_verifier.index is None


def test_build_rejects_partial_source_and_unsafe_cli(tmp_path, monkeypatch):
    cfg = _source(tmp_path, ready=False)
    for videos in [[], ["00001", "00001"], ["../test"], ["00001"], ["absent"]]:
        with pytest.raises(ValueError):
            builder.build(cfg, "v3c", videos, write=True)
    assert not (tmp_path / "cache").exists()
    with pytest.raises(SystemExit):
        queue.main(["--precompute-hsv"])
    monkeypatch.setattr(builder.shutil, "disk_usage", lambda _: SimpleNamespace(free=1024))
    with pytest.raises(OSError, match="Insufficient"):
        builder._disk_guard(tmp_path / "cache/test.db")


@pytest.mark.parametrize("mode", ["off", "success", "failure"])
def test_optional_index_preserves_verified_receipts(tmp_path, monkeypatch, mode):
    monkeypatch.setattr(queue, "STATE", tmp_path)
    monkeypatch.setattr(queue, "inventory", lambda _: {"v3c": {"00001"}})
    monkeypatch.setattr(queue, "_ensure_loopback_no_proxy", lambda: None)
    checkpoints = iter([{}, {"00001": (5, 1)}])
    monkeypatch.setattr(queue, "checkpoint", lambda *_: next(checkpoints))
    monkeypatch.setattr(queue, "_space", lambda _: {})
    monkeypatch.setattr(queue, "_commit_available", lambda: 5)
    monkeypatch.setattr(queue, "_encoder", lambda _: SimpleNamespace(unload=lambda: None))
    monkeypatch.setattr(queue, "Audit", lambda _: SimpleNamespace(
        totals=lambda *a, **kw: (), missing_vectors=lambda *a: set()
    ))
    monkeypatch.setattr(queue, "_append", lambda *a: ({"00001": (5, 1)}, {"videos": 1}))

    def fake(cfg, ds, videos, *, write):
        assert cfg["data"]["vbs_data_root"] == str(tmp_path)
        assert write and ds == "v3c" and videos == ["00001"] and mode != "off"
        if mode == "failure":
            raise OSError("disk full")
        return {"written": 5}

    monkeypatch.setattr(builder, "build", fake)
    assert queue._work({}, tmp_path, 8, None, True, precompute_hsv=mode != "off") == 0
    receipt = json.loads((tmp_path / "receipts.jsonl").read_text())
    assert receipt["verified"] == {"00001": [5, 1]}
    if mode == "off":
        assert "hsv" not in receipt
    elif mode == "failure":
        assert receipt["hsv"]["error"] == "OSError"
    else:
        assert receipt["hsv"]["written"] == 5
