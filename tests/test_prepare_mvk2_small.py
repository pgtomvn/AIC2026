"""Check MVK supplementation with CPU-only, synthetic frames."""

import hashlib
import json
import sys
from contextlib import nullcontext
from fractions import Fraction
from types import SimpleNamespace

import pytest
from PIL import Image

from scripts import prepare_mvk2_small as mvk
from src.ingest.artifacts import ArtifactRepository
from src.ingest.ledger import JobLedger
from src.ingest.vbs_importer import VbsImporter

VIDEO = "Island_Jan2023_0002"


@pytest.fixture
def clip(tmp_path, monkeypatch):
    root = tmp_path / "mvk"
    folder = root / "small" / "MVK2"
    folder.mkdir(parents=True)
    source = folder / f"{VIDEO}.mp4"
    source.write_bytes(b"synthetic")
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    receipt = folder / "mvk2-SHA256.txt"
    receipt.write_text(f"{source.name} {digest}\n", encoding="utf-8")
    count = 65
    track = SimpleNamespace(
        average_rate=Fraction(30000, 1001),
        time_base=Fraction(1, 30000),
        start_time=0,
        duration=count * 1001,
        frames=count,
        width=12,
        height=10,
    )
    frames = [
        SimpleNamespace(
            pts=i * 1001,
            time_base=track.time_base,
            width=12,
            height=10,
            is_corrupt=False,
            to_image=lambda i=i: Image.new("RGB", (12, 10), (i, 0, 0)),
        )
        for i in range(count)
    ]
    media = SimpleNamespace(
        streams=SimpleNamespace(video=[track]), decode=lambda stream: iter(frames)
    )

    def open_input(data, *, format, options):
        assert format == "mp4" and options["enable_drefs"] == "0"
        assert data.read() == b"synthetic"
        return nullcontext(media)

    monkeypatch.setitem(sys.modules, "av", SimpleNamespace(open=open_input))
    return SimpleNamespace(
        root=root,
        source=source,
        receipt=receipt,
        track=track,
        frames=frames,
        output=root / "mvk2" / "Island_Jan2023",
        digest=digest,
    )


def test_dry_run_and_explicit_write_import_as_mvk2(clip):
    result = mvk.prepare(clip.root, VIDEO)
    assert result["status"] == "dry-run" and result["images"] == 3
    assert not clip.output.exists()
    clip.output.mkdir(parents=True)
    old = clip.output / "0002_00001.jpg"
    old.write_bytes(b"already here")
    assert mvk.prepare(clip.root, VIDEO, write=True)["status"] == "written"
    manifest = clip.output / "0002.json"
    data = json.loads(manifest.read_bytes())
    assert data["source_variant"] == "small"
    assert data["source_sha256"] == clip.digest
    assert data["time_base"] == "1/30000"
    assert [(f["frame_idx"], f["pts"], f["time_ms"]) for f in data["frames"]] == [
        (0, 0, 0),
        (30, 30030, 1001),
        (60, 60060, 2002),
    ]
    for row in data["frames"]:
        assert row["file"].startswith("0002_small_")
        assert hashlib.sha256((clip.output / row["file"]).read_bytes()).hexdigest() == row["sha256"]
    assert old.read_bytes() == b"already here"
    before = manifest.stat().st_mtime_ns
    assert mvk.prepare(clip.root, VIDEO, write=True)["status"] == "skipped"
    assert before == manifest.stat().st_mtime_ns
    report = VbsImporter(data_root=clip.root.parent, verify_workers=1).import_keyframes(
        dataset="mvk2", videos=[VIDEO], dry_run=True
    )
    assert not report.failed_videos
    assert report.imported_frames == 3 and report.metadata_documents == 1


@pytest.mark.parametrize(
    "failure",
    ["source", "catalog", "traversal", "corrupt", "clock", "start", "incomplete", "duration"],
)
def test_reject_invalid_source_before_write(clip, failure):
    if failure == "source":
        clip.source.write_bytes(b"wrong")
    elif failure == "catalog":
        clip.receipt.write_text(clip.receipt.read_text() * 2, encoding="utf8")
    elif failure == "traversal":
        clip.receipt.write_text("../" + clip.receipt.read_text(), encoding="utf8")
    elif failure == "corrupt":
        clip.frames[2].is_corrupt = True
    elif failure == "clock":
        clip.frames[4].pts += 1
    elif failure == "start":
        clip.track.start_time = 1
    elif failure == "incomplete":
        clip.frames.pop()
    elif failure == "duration":
        clip.track.duration -= 1
    with pytest.raises(ValueError):
        mvk.prepare(clip.root, VIDEO, write=True)
    assert not clip.output.exists()


def test_refuse_conflicting_image_even_when_manifest_absent(clip):
    clip.output.mkdir(parents=True)
    old = clip.output / "0002_small_00002.jpg"
    old.write_bytes(b"existing")
    with pytest.raises(ValueError, match="Conflicting image"):
        mvk.prepare(clip.root, VIDEO, write=True)
    assert old.read_bytes() == b"existing"
    assert list(clip.output.iterdir()) == [old]


def test_partial_publication_is_resumable(clip, monkeypatch):
    old = mvk._publish_new

    def interrupted(src, dst):
        if dst.suffix == ".json":
            raise OSError("interrupted")
        old(src, dst)

    with monkeypatch.context() as m:
        m.setattr(mvk, "_publish_new", interrupted)
        with pytest.raises(OSError, match="interrupted"):
            mvk.prepare(clip.root, VIDEO, write=True)
    assert not (clip.output / "0002.json").exists()
    first = clip.output / "0002_small_00001.jpg"
    before = first.stat().st_mtime_ns
    assert mvk.prepare(clip.root, VIDEO, write=True)["status"] == "written"
    assert before == first.stat().st_mtime_ns


def test_concurrent_writer_keeps_its_file(tmp_path):
    target = tmp_path / "existing.json"
    source = tmp_path / "new.json"
    target.write_bytes(b"other writer")
    source.write_bytes(b"mine")
    with pytest.raises(FileExistsError):
        mvk._publish_new(source, target)
    assert target.read_bytes() == b"other writer"


def test_existing_manifest_is_never_replaced(clip):
    clip.output.mkdir(parents=True)
    path = clip.output / "0002.json"
    path.write_bytes(b"old data")
    assert mvk.prepare(clip.root, VIDEO, write=True)["status"] == "skipped"
    assert path.read_bytes() == b"old data" and list(clip.output.iterdir()) == [path]


@pytest.fixture
def short(clip):
    clip.track.frames = 4
    clip.track.duration = 4004
    del clip.frames[4:]
    media = clip.root / "small" / "MVK1"
    media.mkdir()
    clip.mp4 = media / clip.source.name
    clip.mp4.write_bytes(clip.source.read_bytes())
    (media / "mvk1-SHA256.txt").write_bytes(clip.receipt.read_bytes())
    clip.original = clip.root / "information" / "metadata" / "Island_Jan2023" / "0002.json"
    clip.original.parent.mkdir(parents=True)
    clip.original.write_text(
        json.dumps(
            {
                "filename": "0002.mp4",
                "fps": "29.97",
                "duration": "0.13 s",
                "selected_frames": [{"id": [], "path": []}],
                "captions": [{"id": [], "ClipCapCaption": []}],
            }
        ),
        encoding="utf-8",
    )
    clip.folder = clip.root / "small-keyframes" / "MVK1"
    clip.sidecar = clip.folder / f"{VIDEO}.json"
    clip.importer = VbsImporter(data_root=clip.root.parent, verify_workers=1)
    return clip


def test_mvk1_short_requires_explicit_supplement_and_preserves_original(short, tmp_path):
    raw = short.original.read_bytes()
    dry = short.importer.import_keyframes(dataset="mvk1", videos=[VIDEO], dry_run=True)
    assert dry.failed_videos[0].reason == "empty selected_frames"
    assert mvk.prepare_mvk1_short(short.root, VIDEO)["status"] == "dry-run"
    assert not short.folder.exists()
    assert mvk.prepare_mvk1_short(short.root, VIDEO, write=True)["status"] == "written"
    before = short.sidecar.stat().st_mtime_ns
    assert mvk.prepare_mvk1_short(short.root, VIDEO, write=True)["status"] == "skipped"
    assert before == short.sidecar.stat().st_mtime_ns
    assert short.original.read_bytes() == raw
    assert json.loads(short.sidecar.read_bytes())["sampling"] == "midpoint"
    repo = ArtifactRepository(tmp_path / "artifacts.sqlite3")
    repo.initialize()
    ledger = JobLedger(tmp_path / "jobs.sqlite3")
    ledger.initialize()
    kwargs = dict(dataset="mvk1", repository=repo, ledger=ledger, videos=[VIDEO])
    report = short.importer.import_keyframes(**kwargs)
    assert not report.failed_videos and report.metadata_documents == report.imported_frames == 1
    (frame,) = repo.iter_frames(batch_id="vbs-mvk1")
    assert frame.video_id == VIDEO and frame.keyframe_ordinal == 1
    assert frame.source_sha256 == hashlib.sha256(raw).hexdigest()
    assert frame.extractor_version.startswith("vbs-mvk1-small-midpoint-v1-")
    assert frame.sampling_reasons == ("mvk1_small_midpoint",)
    assert (frame.source_frame_idx, frame.pts, frame.timestamp_ms) == (2, 2002, 67)
    assert frame.time_base == "1/30000"
    assert short.importer.import_keyframes(**kwargs).skipped_videos == 1
    short.sidecar.write_bytes(short.sidecar.read_bytes() + b"\n")
    result = short.importer.import_keyframes(**kwargs)
    assert "manifest changed" in result.failed_videos[0].reason


@pytest.mark.parametrize("bad", ["selected", "duration", "fps", "nonfinite", "source"])
def test_refuse_unverified_mvk1_midpoint(short, bad):
    data = json.loads(short.original.read_bytes())
    if bad == "selected":
        data["selected_frames"] = [{"id": ["00001"], "path": ["official.jpg"]}]
    elif bad == "duration":
        data["duration"] = "1.00 s"
    elif bad == "fps":
        data["fps"] = "24"
    elif bad == "nonfinite":
        data["fps"] = "NaN"
    elif bad == "source":
        short.mp4.write_bytes(b"changed")
    short.original.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError):
        mvk.prepare_mvk1_short(short.root, VIDEO, write=True)
    assert not short.folder.exists()


@pytest.mark.parametrize("bad", ["jpeg", "metadata", "source", "time", "path", "empty", "clock"])
def test_import_rejects_damaged_mvk1_midpoint(short, bad):
    mvk.prepare_mvk1_short(short.root, VIDEO, write=True)
    data = json.loads(short.sidecar.read_bytes())
    if bad == "jpeg":
        (short.folder / f"{VIDEO}.jpg").write_bytes(b"corrupt")
    elif bad == "metadata":
        short.original.write_bytes(short.original.read_bytes() + b"\n")
    elif bad == "source":
        short.mp4.write_bytes(b"changed")
    elif bad == "time":
        data["frames"][0]["pts"] = 0
    elif bad == "path":
        data["frames"][0]["file"] = "../bad.jpg"
    elif bad == "empty":
        data["frames"] = []
    elif bad == "clock":
        data["time_base"] = "1/0"
    short.sidecar.write_text(json.dumps(data), encoding="utf-8")
    result = short.importer.import_keyframes(dataset="mvk1", videos=[VIDEO], dry_run=True)
    assert result.imported_frames == 0 and len(result.failed_videos) == 1
