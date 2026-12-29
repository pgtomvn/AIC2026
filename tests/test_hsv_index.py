"""Offline T‑38 regression tests for the optional HSV descriptor sidecar."""

from __future__ import annotations

import hashlib
import os
import sqlite3
import struct
from contextlib import closing
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from src.contracts import FrameRecord
from src.query.translator import QueryTextAdapter
from src.retrieval import color_filter, hsv_index
from src.retrieval.batch_scope import VBS_BATCHES
from src.retrieval.color_filter import AdvancedKISReranker, HSVColorVerifier
from src.retrieval.hsv_index import CENTER_BOX, HSVIndex
from src.retrieval.qa_media import CanonicalImageResolver
from src.retrieval.spatial_rerank import ObjectDetection, ObjectEvidence


def _frame(root: Path, idx: int = 0, batch: str = "vbs-v3c") -> FrameRecord:
    path = root / f"{batch}-{idx}.bmp"
    rng = np.random.default_rng(idx)
    pixels = rng.integers(0, 255, size=(47, 73, 3), dtype=np.uint8)
    pixels[9:34, 10:50] = (255, 0, 0)
    Image.fromarray(pixels).save(path)
    return FrameRecord(
        batch_id=batch,
        video_id="00006",
        source_frame_idx=idx,
        keyframe_ordinal=idx + 1,
        pts=idx,
        time_base="1/25",
        timestamp_ms=idx * 40,
        fps_num=25,
        fps_den=1,
        shot_id="shot",
        sampling_reasons=("reference",),
        image_uri=str(path),
        video_uri="unused",
        source_sha256="a" * 64,
        extractor_version="test:v1",
    )


def _components(root: Path):
    index = HSVIndex(root / "aux" / "color #1.db")
    resolver = CanonicalImageResolver((root,), max_dimension=224)
    return index, resolver, _frame(root)


def test_missing_sidecar_never_created_by_read_and_foreign_db_not_modified(tmp_path):
    index, resolver, frame = _components(tmp_path)
    verifier = HSVColorVerifier(resolver, index=index)
    assert not index.lookup([frame], resolver)
    assert (
        verifier.ratios(frame, box=None)[0] == HSVColorVerifier(resolver).ratios(frame, box=None)[0]
    )
    assert not index.path.parent.exists()
    index.path.parent.mkdir()
    with closing(sqlite3.connect(index.path)) as db:
        db.execute("CREATE TABLE unrelated (data TEXT)")
    previous = index.path.read_bytes()
    with pytest.raises(ValueError):
        index.initialize()
    assert index.lookup([frame], resolver) == {}
    assert index.path.read_bytes() == previous
    index.path.write_bytes(b"not a database")
    assert not index.lookup([frame], resolver)


def test_four_batches_exact_float_parity_and_custom_roi(tmp_path, monkeypatch):
    index, resolver, frame = _components(tmp_path)
    frames = [frame, *(_frame(tmp_path, batch=batch) for batch in VBS_BATCHES[1:])]
    index.initialize()
    assert index.write(frames, resolver) == len(VBS_BATCHES)
    index.initialize()
    assert index.write(frames, resolver) == 0
    assert not index.lookup([frame, replace(frame, extractor_version="conflict")], resolver)
    assert index.count() == 4
    direct = HSVColorVerifier(resolver)
    expected = [[direct.ratios(f, box=box)[0] for box in (None, CENTER_BOX)] for f in frames]
    reader = HSVColorVerifier(resolver, index=index)
    reader.begin_request()
    with monkeypatch.context() as patch:

        def no_decode(*args):
            pytest.fail("an indexed fallback must not read image contents")

        patch.setattr(CanonicalImageResolver, "_read_local", no_decode)
        patch.setattr(CanonicalImageResolver, "resolve", no_decode)
        reader.prefetch(frames, deadline=float("inf"))
        for f, pair in zip(frames, expected, strict=True):
            assert reader.ratios(f, box=None) == (pair[0], True)
            assert reader.ratios(f, box=CENTER_BOX) == (pair[1], True)
        assert reader.index_stats == {"index_hits": 4, "index_misses": 0}
    custom = (0.13, 0.16, 0.49, 0.95)
    assert reader.ratios(frame, box=custom) == direct.ratios(frame, box=custom)
    reader.begin_request()
    assert reader.index_stats == {}


def test_revision_binds_uri_producer_source_codec_and_access(tmp_path, monkeypatch):
    index, resolver, frame = _components(tmp_path)
    index.initialize()
    index.write([frame], resolver)
    for field, value in [
        ("source_sha256", "b" * 64),
        ("extractor_version", "next"),
        ("image_uri", _frame(tmp_path, 2).image_uri),
        ("keyframe_ordinal", 9),
        ("batch_id", "vbs-mvk2"),
        ("timestamp_ms", 4),
    ]:
        assert not index.lookup([replace(frame, **{field: value})], resolver)
    for denied in [
        CanonicalImageResolver((tmp_path / "elsewhere",), max_dimension=224),
        CanonicalImageResolver((tmp_path,), max_dimension=225),
        CanonicalImageResolver((tmp_path,), max_dimension=224, max_input_bytes=16),
    ]:
        assert not index.lookup([frame], denied)
    monkeypatch.setattr(hsv_index, "HSV_VERSION", "unknown")
    assert not index.lookup([frame], resolver)


def test_replaced_image_invalidates_index_and_fallback_cache(tmp_path):
    index, resolver, frame = _components(tmp_path)
    index.initialize()
    reader = HSVColorVerifier(resolver, index=index)
    reader.begin_request()
    original = reader.ratios(frame, box=None)[0]
    index.write([frame], resolver)
    assert reader.ratios(frame, box=None) == (original, True)
    path = Path(frame.image_uri)
    old = path.stat()
    replacement = tmp_path / "blue.bmp"
    Image.new("RGB", (73, 47), "blue").save(replacement)
    assert replacement.stat().st_size == old.st_size
    if old.st_ino and replacement.stat().st_ino != old.st_ino:
        os.utime(replacement, ns=(old.st_atime_ns, old.st_mtime_ns))
    replacement.replace(path)
    reader.begin_request()
    reader.prefetch([frame], deadline=float("inf"))
    assert reader.index_stats["index_misses"] == 1
    assert reader.ratios(frame, box=None)[0]["blue"] == 1.0
    assert index.write([frame], resolver) == 1
    assert index.count() == 1
    reader.begin_request()
    assert reader.ratio(frame, "blue", box=None) == (1.0, True)


def test_image_changed_mid_write_never_replaces_valid_rows(tmp_path, monkeypatch):
    index, resolver, first = _components(tmp_path)
    second = _frame(tmp_path, 1)
    index.initialize()
    original = CanonicalImageResolver.resolve

    def change_after_read(self, frame):
        image = original(self, frame)
        if frame == second:
            Image.new("RGB", (8, 8), "green").save(frame.image_uri)
        return image

    monkeypatch.setattr(CanonicalImageResolver, "resolve", change_after_read)
    with pytest.raises(ValueError, match="changed during normalization"):
        index.write([first, second], resolver)
    assert index.count() == 0


def test_partial_coverage_and_deletion_refresh_every_request(tmp_path):
    index, resolver, first = _components(tmp_path)
    second = _frame(tmp_path, 1)
    index.initialize()
    index.write([first], resolver)
    reader = HSVColorVerifier(resolver, index=index)
    reader.begin_request()
    reader.prefetch([first, second], deadline=float("inf"))
    assert reader.index_stats == {"index_hits": 1, "index_misses": 1}
    assert reader.ratios(first, box=CENTER_BOX)[1] is True
    assert reader.ratios(second, box=CENTER_BOX)[1] is False
    Path(first.image_uri).rename(tmp_path / "moved.bmp")
    reader.begin_request()
    reader.prefetch([first], deadline=float("inf"))
    assert reader.index_stats["index_hits"] == 0
    with pytest.raises(FileNotFoundError):
        reader.ratios(first, box=CENTER_BOX)


@pytest.mark.parametrize("damaged", ["bad digest", "short", "nan", "above_one"])
def test_corrupt_descriptor_never_becomes_color_evidence(tmp_path, damaged):
    index, resolver, frame = _components(tmp_path)
    index.initialize()
    index.write([frame], resolver)
    with closing(sqlite3.connect(index.path)) as db:
        key, rev, data, checksum = db.execute("SELECT * FROM hsv_v1").fetchone()
        if damaged == "bad digest":
            checksum = bytes(32)
        else:
            value = float("nan") if damaged == "nan" else 1.1
            data = data[:-1] if damaged == "short" else struct.pack("<d", value) + data[8:]
            checksum = hashlib.sha256(key + rev + data).digest()
        db.execute("UPDATE hsv_v1 SET descriptor=?, checksum=?", (data, checksum))
        db.commit()
    assert not index.lookup([frame], resolver)
    assert index.write([frame], resolver) == 1


def test_bounded_transaction_skip_lock_and_missing_media(tmp_path):
    index, resolver, frame = _components(tmp_path)
    with pytest.raises(ValueError):
        HSVIndex(index.path, max_bytes=12)
    index = HSVIndex(index.path, max_bytes=8192)
    index.initialize()
    for invalid in [[], [frame] * 101, [frame, frame], [replace(frame, batch_id="aic26-b2")]]:
        with pytest.raises(ValueError):
            index.write(invalid, resolver)
    large = [replace(frame, source_frame_idx=i) for i in range(40)]
    with pytest.raises(sqlite3.OperationalError, match="full"):
        index.write(large, resolver)
    assert index.path.stat().st_size <= 8192 and index.count() == 0
    missing = replace(frame, source_frame_idx=5, image_uri=str(tmp_path / "missing.jpg"))
    with pytest.raises(OSError):
        index.write([frame, missing], resolver)
    assert index.count() == 0
    index.write([frame], resolver)
    with closing(sqlite3.connect(index.path)) as db:
        db.execute("BEGIN EXCLUSIVE")
        assert not index.lookup([frame], resolver)
    assert index.lookup([frame], resolver)


@pytest.mark.parametrize("elapsed,expired", [(0.019999, False), (0.02, False), (0.020001, True)])
def test_batched_lookup_keeps_original_deadline_and_candidates(
    tmp_path, monkeypatch, elapsed, expired
):
    index, resolver, frame = _components(tmp_path)
    frames = [frame, *(_frame(tmp_path, i) for i in range(1, 5))]
    index.initialize()
    index.write(frames, resolver)
    clock = SimpleNamespace(now=0.0)
    timer = SimpleNamespace(perf_counter=lambda: clock.now)
    monkeypatch.setattr(color_filter, "time", timer)
    monkeypatch.setattr(hsv_index, "time", timer)
    calls = []
    original = index.lookup

    def delayed(batch, resolver, **kwargs):
        calls.append(batch)
        result = original(batch, resolver, **kwargs)
        clock.now = elapsed
        return result

    monkeypatch.setattr(index, "lookup", delayed)
    repo = SimpleNamespace(get_frames=lambda batch, keys: {key: frames[key[1]] for key in keys})
    # A background detection does not provide a box for the requested car.
    background = ObjectDetection("bottle", 0.95, (0.1, 0.1, 0.4, 0.5))
    objects = SimpleNamespace(
        get=lambda f: (ObjectEvidence("ready", (background,)) if f.source_frame_idx == 0
                       else ObjectEvidence("not_applicable")), diagnostics={}
    )
    rerank = AdvancedKISReranker(
        repo, objects, HSVColorVerifier(resolver, index=index), spatial_depth=4, color_depth=2
    )
    candidates = [
        dict(
            batch_id=f.batch_id,
            video_id=f.video_id,
            source_frame_idx=f.source_frame_idx,
            score=1 - i / 100,
            evidence=[{"channel": "text"}],
        )
        for i, f in enumerate(frames)
    ]
    before = deepcopy(candidates)
    for query in ["a white car", "a car on the left"]:
        rerank(QueryTextAdapter().prepare(query), candidates)
    assert calls == []
    hits = rerank(QueryTextAdapter().prepare("a red car on the left"), candidates)
    assert candidates == before
    assert calls == [tuple(frames[:2])]
    assert rerank.last_diagnostics["color_cache"]["index_hits"] == 2
    assert rerank.last_diagnostics["stage_timings_ms"]["color_index"] == pytest.approx(
        elapsed * 1000
    )
    if expired:
        assert hits == before
        assert rerank.last_diagnostics["deadline_phase"] == "color_index"
    else:
        assert hits[0]["color_rerank_state"] == "verified"
        assert rerank.last_diagnostics["state"] == "ready"
