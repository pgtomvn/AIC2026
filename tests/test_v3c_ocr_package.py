"""Offline tests for the Colab OCR package: filter, packing, runner resume and import."""

from __future__ import annotations

import io
import json
import os
import sys
import types
import zipfile
from contextlib import closing

import numpy as np
import pytest

from scripts import build_v3c_ocr as build
from scripts import colab_v3c_ocr as runner
from scripts import v3c_ocr_package as package
from src.retrieval import v3c_ocr


def _frame(root, video: str, i: int) -> package.Item:
    folder = root / video
    folder.mkdir(exist_ok=True)
    path = folder / f"{video}_{i}.webp"
    path.write_bytes(f"{video}-{i}".encode())
    return package.Item(build.Frame(video, i * 10, i, i * 400, str(path), f"fp{video}{i}"), "text", 1.5)


@pytest.fixture
def packed(tmp_path):
    models = tmp_path / "models"
    models.mkdir()
    (models / "det.onnx").write_bytes(b"model")
    items = [_frame(tmp_path, v, i) for v in ("00001", "00002") for i in (1, 2, 3)]
    out = tmp_path / "part.zip"
    package.write_package(out, items, tmp_path, [models / "det.onnx"], kind="full", info={"threshold": 0.2})
    return out, items


def _read(data: bytes) -> list[list]:
    return [["Bengal Lancer", 0.95], ["blurry", 0.55]] if data.endswith(b"-1") else []


def test_filter_separates_text_and_keeps_the_requested_share():
    rng = np.random.default_rng(0)
    y = rng.random(2000) < 0.25
    x = rng.normal(size=(2000, 8)).astype(np.float32)
    x[:, 0] += 3 * y
    model = package.fit(x[:1200], y[:1200])
    threshold = package.calibrate(package.score(model, x[1200:]), y[1200:], keep=0.95)
    chosen = package.score(model, x[1200:]) >= threshold
    assert (chosen & y[1200:]).sum() / y[1200:].sum() >= 0.95
    assert chosen.mean() < 0.5
    with pytest.raises(ValueError):
        package.fit(x, np.zeros(2000, bool))


def test_shards_keep_each_video_whole(tmp_path):
    items = [_frame(tmp_path, v, i) for v in ("00001", "00002", "00003") for i in (1, 2, 3)]
    shards = list(package.shards(items, limit=6))
    assert [len(s) for s in shards] == [6, 3]
    assert [{i.frame.video for i in s} for s in shards] == [{"00001", "00002"}, {"00003"}]


def test_pack_all_keeps_every_frame_without_the_filter(tmp_path):
    class Local:  # No vectors() and no saved filter: neither may be needed.
        def frames(self, video):
            return {(video, i): _frame(tmp_path, video, i).frame for i in (1, 2, 3)}

    items = list(package._selected(Local(), ["00001", "00002"], every=True))
    assert [(i.frame.video, i.frame.source) for i in items] == [
        (v, _frame(tmp_path, v, i).frame.source) for v in ("00001", "00002") for i in (1, 2, 3)]
    assert {i.group for i in items} == {"all"} and all(i.score == 0 for i in items)


def test_a_later_pack_skips_results_and_never_reuses_an_imported_number(tmp_path):
    for name in ("v3c-ocr-000.zip", "v3c-ocr-000-results.zip", "v3c-ocr-001-results.zip"):
        (tmp_path / name).write_bytes(b"")
    (tmp_path / "v3c-ocr-007.imported").touch()  # Its images were deleted to free the disk.

    assert [p.name for p in package.packages(tmp_path)] == ["v3c-ocr-000.zip"]
    assert package.next_number(tmp_path) == 8
    assert package.next_number(tmp_path / "new") == 0


def test_first_shard_does_not_wait_for_later_videos(tmp_path):
    def items():
        yield from (_frame(tmp_path, "00001", i) for i in (1, 2, 3))
        yield from (_frame(tmp_path, "00002", i) for i in (1, 2, 3))
        yield _frame(tmp_path, "00003", 1)
        raise AssertionError("read past the first shard")

    assert len(next(package.shards(items(), limit=3))) == 3


def test_package_is_self_contained_and_checks_every_image(packed):
    out, items = packed
    with zipfile.ZipFile(out) as z:
        assert z.testzip() is None
        assert {"manifest.json", "run_ocr.py", "models/det.onnx"} <= set(z.namelist())
        head, rows = runner.load_manifest(z)
    assert head["kind"] == "full" and len(rows) == len(items)
    assert not any("E:" in json.dumps(r) or "webp\\" in json.dumps(r) for r in rows)


def test_runner_resumes_and_rejects_another_engine(packed, tmp_path):
    out, _ = packed
    results, calls = tmp_path / "results", []

    def read(data):
        calls.append(data)
        if len(calls) == 4:
            raise KeyboardInterrupt
        return _read(data)

    with pytest.raises(KeyboardInterrupt):
        runner.run(out, results, [read], {"onnxruntime": "1"}, part_size=2)
    assert len(list(results.glob("part-*.jsonl"))) == 1
    calls.clear()
    runner.run(out, results, [_read, _read], {"onnxruntime": "1"}, part_size=2)
    assert len(list(results.glob("part-*.jsonl"))) == 3
    with pytest.raises(ValueError, match="engine"):
        runner.run(out, results, [_read], {"onnxruntime": "2"}, part_size=2)


def test_runner_retries_an_image_alone_after_a_gpu_error(packed, tmp_path):
    # Two threads on one GPU sometimes hit a cuDNN launch error on T4.
    failed = []

    def flaky(data):
        if data.endswith(b"-1") and data not in failed:
            failed.append(data)
            raise RuntimeError("CUDNN_FE failure 11")
        return _read(data)

    out = tmp_path / "flaky"
    runner.run(packed[0], out, [flaky, flaky], {"onnxruntime": "1"}, part_size=10)
    rows = [json.loads(x) for x in (out / "part-00000.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(failed) == 2 and not any("error" in row for row in rows)
    assert sum(bool(row["lines"]) for row in rows) == 2


def _load_fragile(text):
    """An engine that stays broken after one bad image, like a failed CUDA context."""
    broken = []

    def read(data):
        if data == b"bad":
            broken.append(1)
        if broken:
            raise RuntimeError("x" * 400 + "the real cause")
        return [[f"{text} {os.getpid()}", 1.0]]

    return read, {"engine": text}


def test_a_worker_process_restarts_after_an_error(monkeypatch):
    # Streamlit's AppTest leaves its script as __main__, which a spawned process would run again.
    monkeypatch.setitem(sys.modules, "__main__", types.ModuleType("__main__"))
    worker = runner.Worker(_load_fragile, "ok")
    try:
        assert worker.info == {"engine": "ok"}
        first = worker(b"good")[0][0]
        assert first.startswith("ok ") and first != f"ok {os.getpid()}"
        with pytest.raises(RuntimeError, match="the real cause"):
            worker(b"bad")
        assert worker(b"good")[0][0] not in ("", first)
    finally:
        worker.close()


def test_runner_stops_when_many_images_fail(packed, tmp_path):
    def broken(data):
        raise RuntimeError("CUDA failure")

    with pytest.raises(RuntimeError, match="images failed"):
        runner.run(packed[0], tmp_path / "r", [broken], {"onnxruntime": "1"}, part_size=2)


def test_import_is_searchable_beside_the_local_index_and_repeatable(packed, tmp_path):
    out, items = packed
    results = tmp_path / "results"
    runner.run(out, results, [_read], {"onnxruntime": "1"}, part_size=4)
    main = tmp_path / "v3c.sqlite3"
    with closing(build._index(main, "cpu")) as db, db:
        db.execute("INSERT INTO videos VALUES ('00009','d',1,1)")
        row = db.execute(
            "INSERT INTO frames(video_id,source_frame_idx,keyframe_ordinal,timestamp_ms,text,confidence)"
            " VALUES ('00009',5,1,200,'Lancer',0.9)"
        )
        db.execute("INSERT INTO terms(rowid,words) VALUES (?,'lancer')", (row.lastrowid,))
    extra = v3c_ocr.extra_index(main)
    known = {(i.frame.video, i.frame.source): i.frame for i in items}

    def lookup(keys):
        return {k: known[k] for k in keys}

    assert package.import_results(out, results, extra, lookup, skip={"00002"}) == {
        "videos": 1, "frames": 3, "frames_with_text": 1, "skipped_videos": 1, "failed_images": 0,
    }
    assert package.import_results(out, results, extra, lookup, skip={"00002"})["videos"] == 0
    assert v3c_ocr.coverage(main) == {"videos": 2, "frames": 4, "frames_with_text": 2}
    hits = v3c_ocr.search(main, "lancer")
    assert {(h["video_id"], h["source_frame_idx"]) for h in hits} == {("00001", 10), ("00009", 5)}
    assert next(h for h in hits if h["video_id"] == "00001")["text"] == "Bengal Lancer"
    assert len(v3c_ocr.search(main, "lancer", limit=1)) == 1


def test_import_rejects_changed_frames_incomplete_results_and_pilots(packed, tmp_path):
    out, items = packed
    results = tmp_path / "results"
    runner.run(out, results, [_read], {"onnxruntime": "1"}, part_size=2)
    known = {(i.frame.video, i.frame.source): i.frame for i in items}
    stale = {k: f._replace(fingerprint="new") for k, f in known.items()}
    extra = tmp_path / "v3c-filtered.sqlite3"
    with pytest.raises(ValueError, match="changed"):
        package.import_results(out, results, extra, lambda keys: {k: stale[k] for k in keys})
    sorted(results.glob("part-*.jsonl"))[-1].unlink()
    with pytest.raises(ValueError, match="incomplete"):
        package.import_results(out, results, extra, lambda keys: {k: known[k] for k in keys})
    pilot = tmp_path / "pilot.zip"
    package.write_package(pilot, items, tmp_path, [], kind="pilot", info={"threshold": 0.2})
    done = tmp_path / "pilot-results"
    runner.run(pilot, done, [_read], {"onnxruntime": "1"}, part_size=10)
    with pytest.raises(ValueError, match="pilot"):
        package.import_results(pilot, done, extra, lambda keys: {k: known[k] for k in keys})


def test_pilot_report_measures_agreement_and_filter_recall(tmp_path):
    items = [_frame(tmp_path, "00001", i)._replace(group="compare", score=1.0) for i in (1, 2)]
    items += [
        _frame(tmp_path, "00002", 1)._replace(group="random", score=0.9),
        _frame(tmp_path, "00002", 2)._replace(group="random", score=-3.0),
        _frame(tmp_path, "00003", 1)._replace(group="random", score=-2.0),
    ]
    out, results = tmp_path / "pilot.zip", tmp_path / "r"
    package.write_package(out, items, tmp_path, [], kind="pilot", info={"threshold": 0.0})
    runner.run(out, results, [_read], {"onnxruntime": "1"}, part_size=10)
    report = package.pilot_report(out, results, {("00001", 10): "Bengal Lancer", ("00001", 20): "gone"})
    assert report["compare"] == {"images": 2, "local_words": 3, "colab_words": 2, "shared_words": 2,
                                 "same_text_or_empty": 0.5}
    assert report["random"] == {"images": 3, "read_share": 0.333, "with_text": 2, "text_kept": 0.5}


def test_notebook_is_valid_and_has_no_account_or_output():
    book = json.loads(package.NOTEBOOK.read_text(encoding="utf-8"))
    source = "".join("".join(c["source"]) for c in book["cells"])
    assert "@gmail" not in source and "run_ocr.py" in source
    assert all(not c.get("outputs") for c in book["cells"])
    for cell in book["cells"]:
        if cell["cell_type"] == "code":
            code = "\n".join(x for x in "".join(cell["source"]).splitlines() if not x.lstrip().startswith(("!", "%")))
            compile(code, "cell", "exec")
    assert io.StringIO(source).readable()
