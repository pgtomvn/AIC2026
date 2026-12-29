"""CPU-only checks for scene sampling with a synthetic CFR container."""

import hashlib
import json
import sys
from contextlib import nullcontext
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from scripts.prepare_lhe_keyframes import sample_indices
from scripts.sample_lhe_scenes import sample, verified_source


@pytest.fixture
def clip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    root = tmp_path / "lhe"
    video = "LHE41"
    source = root / "small" / "LHE" / f"{video}.mp4"
    source.parent.mkdir(parents=True)
    source.write_bytes(b"fake video")
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    source.with_name("vbslhe-SHA256.txt").write_text(f"{video}.mp4 {digest}\n")
    anchor = root / "keyframes" / video
    anchor.mkdir(parents=True)
    frames = []
    for n, idx in enumerate(sample_indices(2400, 24), 1):
        file = anchor / f"{n:05d}.webp"
        file.write_bytes(str(idx).encode())
        frames.append(
            dict(
                file=file.name,
                pts=idx * 1001,
                source_frame_idx=idx,
                sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
            )
        )
    manifest = dict(
        video_id=video,
        source_sha256=digest,
        time_base="1/30000",
        fps_num=30000,
        fps_den=1001,
        frames=frames,
    )
    anchor.with_suffix(".json").write_text(json.dumps(manifest))
    track = SimpleNamespace(
        start_time=0,
        time_base=Fraction(1, 30000),
        average_rate=Fraction(30000, 1001),
        frames=2400,
        codec_context=SimpleNamespace(),
    )
    fake = SimpleNamespace(
        root=root,
        video=video,
        source=source,
        anchor=anchor,
        track=track,
        out=tmp_path / "private",
        contrast=180,
        offset=0,
        reset=False,
    )

    def frame(i):
        switched = i % 100 >= 60
        if not fake.reset and i // 100 % 2:
            switched = not switched
        color = fake.contrast if switched else 0
        return SimpleNamespace(
            pts=i * 1001,
            time_base=track.time_base,
            width=32,
            height=18,
            is_corrupt=False,
            reformat=lambda **kwargs: SimpleNamespace(
                to_ndarray=lambda: np.array([color], dtype="uint8")
            ),
            to_image=lambda: Image.new("RGB", (32, 18), (color, 0, 0)),
        )

    fake.packets = [
        SimpleNamespace(size=1, pts=i * 1001, decode=lambda i=i: [frame(i)] if i % 10 == 0 else [])
        for i in range(track.frames)
    ]

    def seek(pts, **kwargs):
        fake.pos = pts // 1001 + fake.offset

    media = SimpleNamespace(
        streams=SimpleNamespace(video=[track]),
        seek=seek,
        decode=lambda s: (frame(i) for i in range(fake.pos, track.frames)),
        demux=lambda s: iter(fake.packets),
    )

    def open_media(data, **kwargs):
        assert data.read() == b"fake video"
        assert kwargs["options"]["enable_drefs"] == "0"
        return nullcontext(media)

    monkeypatch.setitem(sys.modules, "av", SimpleNamespace(open=open_media))
    fake.run = lambda: sample(root, fake.out, video)
    return fake


def test_equal_budget_fine_pair_and_idempotency(clip):
    result = clip.run()
    assert result["adapted_cells"] == 24
    rows = result["frames"]

    def ids(policy):
        return [r["source_frame_idx"] for r in rows if policy in r["strategies"]]

    assert ids("scene") == [100 * n + j for n in range(24) for j in (10, 53, 60, 90)]
    assert sorted(ids("uniform") + sample_indices(2400, 24)) == sample_indices(2400, 120)
    assert len(rows) == 144
    for row in rows:
        assert row["pts"] == 1001 * row["source_frame_idx"]
        assert row["timestamp_ms"] == round(Fraction(row["pts"], 30))
        image = clip.out / clip.video / row["file"]
        assert hashlib.sha256(image.read_bytes()).hexdigest() == row["sha256"]
    image.write_bytes(b"conflict")
    with pytest.raises(ValueError, match="conflicting output"):
        clip.run()
    assert image.read_bytes() == b"conflict"
    image.unlink()
    assert clip.run() == result
    assert hashlib.sha256(image.read_bytes()).hexdigest() == rows[-1]["sha256"]


def test_peak_exactly_at_cell_boundary_does_not_move_the_neighboring_cell(clip):
    # Ties select the earlier transition. Its fine pair would straddle two cells.
    clip.reset = True
    result = clip.run()
    assert result["adapted_cells"] == 1
    for row in result["frames"]:
        if row["source_frame_idx"] >= 100:
            assert row["strategies"] == ["scene", "uniform"]


@pytest.mark.parametrize("delta", [0, 7])
def test_no_change_preserves_uniform_grid(clip, delta):
    clip.contrast = delta
    result = clip.run()
    assert result["adapted_cells"] == 0
    assert len(result["frames"]) == 96
    assert all(row["strategies"] == ["scene", "uniform"] for row in result["frames"])


@pytest.mark.parametrize(
    "bad", ["source", "anchor", "anchor_pts", "time_base", "start", "packet", "absent", "seek"]
)
def test_fail_closed(clip, bad):
    if bad == "source":
        clip.source.write_bytes(b"changed")
    elif bad == "anchor":
        (clip.anchor / "00012.webp").write_bytes(b"changed")
    elif bad == "anchor_pts":
        path = clip.anchor.with_suffix(".json")
        record = json.loads(path.read_bytes())
        record["frames"][0]["pts"] = float(record["frames"][0]["pts"])
        path.write_text(json.dumps(record))
    elif bad == "time_base":
        clip.track.time_base = Fraction(1, 15000)
    elif bad == "start":
        clip.track.start_time = 1
    elif bad == "packet":
        clip.packets[2].pts = 1001
    elif bad == "absent":
        clip.packets.pop()
    else:
        clip.offset = 1
    with pytest.raises(ValueError):
        clip.run()
    assert not clip.out.exists()


def test_refuses_source_or_path_traversal(clip):
    with pytest.raises(ValueError, match="outside"):
        sample(clip.root, clip.root / "keyframes", clip.video)
    with pytest.raises(ValueError, match="bare"):
        sample(clip.root, clip.out, "../LHE41")
    assert not clip.out.exists()


def test_scratch_is_temporary_and_checked_before_use(clip, tmp_path):
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    with verified_source(clip.source, scratch) as (data, digest):
        assert data.read() == b"fake video"
        assert digest == hashlib.sha256(b"fake video").hexdigest()
    assert not any(scratch.iterdir())
    with pytest.raises(ValueError, match="Source changed"):
        with verified_source(clip.source, scratch) as (data, _):
            clip.source.write_bytes(b"different")
            assert data.read() == b"fake video"
    with pytest.raises(ValueError, match="SHA-256"):
        with verified_source(clip.source, scratch):
            pytest.fail("Unverified content")
    assert not any(scratch.iterdir())
    with pytest.raises(ValueError, match="outside"):
        sample(clip.root, clip.out, clip.video, scratch=clip.root)
