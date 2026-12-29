"""CPU-only LHE scan tests, with no decoders, weights or services required."""

import hashlib
import sys
from contextlib import nullcontext
from fractions import Fraction
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from scripts import search_lhe_dense as cli
from scripts.prepare_lhe_keyframes import sample_indices
from src.retrieval.lhe_dense import SAMPLE_COUNTS, DenseOptions, local_grid, scan, sparse_grid


@pytest.mark.parametrize("total", [1080, 217031, 2_000_000])
def test_dense_grids_include_legacy_grid_and_anchors(total):
    old = sample_indices(total, 120)
    for count in SAMPLE_COUNTS:
        grid = sparse_grid(total, count)
        assert grid == sorted(set(grid)) and len(grid) == count
        assert set(sample_indices(total, 24)) <= set(old) <= set(grid)
        assert 0 <= grid[0] <= total // (2 * count)
        assert total - grid[-1] <= total // (2 * count) + 1


@pytest.mark.parametrize("samples,regions", [(240, 1), (120, 6), (120, 0), (120, True), (360.0, 1)])
def test_options_validate_budget(samples, regions):
    with pytest.raises(ValueError):
        DenseOptions(samples, regions)


@pytest.mark.parametrize("total,rate", [(359, Fraction(25)), (1000, Fraction(61)), (1000, 1.0)])
def test_reject_unusable_clock_before_scoring(total, rate):
    with pytest.raises(ValueError):
        scan(total, rate, lambda _: pytest.fail("should not score"))


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), 1.1, -1.1, None])
def test_reject_bad_or_incomplete_scores(bad):
    def score(ids):
        return {} if bad is None else dict.fromkeys(ids, bad)

    with pytest.raises(ValueError, match="Invalid or incomplete"):
        scan(1000, Fraction(25), score)


def test_freeze_three_regions_before_local_peaks_and_keep_best_per_region():
    total = 217031
    rate = Fraction(30000, 1001)
    grid = sparse_grid(total, 360)
    a, b, c = grid[31], grid[108], grid[210]
    calls = []
    values = {a: 0.8, b: 0.7, c: 0.6, a + 15: 0.9, a + 12: 0.95, c - 15: 1.0}

    def score(ids):
        calls.append(ids.copy())
        return {i: values.get(i, 0.0) for i in reversed(ids)}

    out = scan(total, rate, score)
    assert calls[0] == grid
    assert list(out.windows) == [a, b, c]
    assert out.hits[:3] == [c - 15, a + 12, b]
    assert len(out.hits) == len(set(out.hits)) == 10
    assert local_grid(a + 15, rate, total, 5, 10) <= out.windows[a]
    assert local_grid(b, rate, total, 5, 10) <= out.windows[b]
    assert local_grid(c - 15, rate, total, 5, 10) <= out.windows[c]
    assert sum(map(len, calls)) == len(out.scores) <= DenseOptions().image_limit == 510


def test_clips_boundaries_and_breaks_ties_by_time_when_too_few_regions():
    out = scan(360, Fraction(30), lambda ids: dict.fromkeys(reversed(ids), 0.5))
    assert list(out.windows) == [0]
    assert out.hits[0] == 0 and len(out.hits) == len(set(out.hits)) == 10
    assert min(out.scores) == 0 and max(out.scores) == 359
    last = scan(360, Fraction(30), lambda ids: {i: i / 360 for i in ids})
    assert last.hits[0] == 359 and len(last.scores) == 360


def test_seeks_only_between_distant_ranges_and_requires_exact_pts(monkeypatch):
    requests = []

    def decode(media, track, step, first, last):
        requests.append((first, last))
        yield from ((i, i) for i in range(first, last + 1))

    track = SimpleNamespace(average_rate=Fraction(25))
    monkeypatch.setattr(cli, "_decode", decode)
    assert list(cli._frames(None, track, 1, [500, 10, 5])) == [(5, 5), (10, 10), (500, 500)]
    assert requests == [(5, 10), (500, 500)]
    monkeypatch.setattr(cli, "_decode", lambda *_: ())
    with pytest.raises(ValueError, match="Missing requested"):
        list(cli._frames(None, track, 1, [10]))


def test_cli_rejects_transfer_unverified_media_and_destructive_output(tmp_path, monkeypatch):
    root = tmp_path / "source"
    root.mkdir()
    present = tmp_path / "old.jpg"
    present.write_bytes(b"old")
    encoder = SimpleNamespace(local_files_only=True)
    for dst in (present, root / "no.jpg", tmp_path / "no.txt"):
        with pytest.raises(ValueError, match="JPEG"):
            cli.search(root, "LHE01", "query", encoder, sheet=dst)
    assert present.read_bytes() == b"old"
    with pytest.raises(ValueError):
        cli.search(root, "../LHE01", "query", encoder)
    with pytest.raises(ValueError):
        cli.search(root, "LHE01", " ", encoder)
    with pytest.raises(ValueError):
        cli.search(root, "LHE01", "query", SimpleNamespace(local_files_only=False))
    folder = root / "small" / "LHE"
    folder.mkdir(parents=True)
    (folder / "LHE01.mp4").write_bytes(b"fixed")
    (folder / "vbslhe-SHA256.txt").write_text("LHE01.mp4 " + "0" * 64)
    monkeypatch.setitem(sys.modules, "av", SimpleNamespace())
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        cli.search(root, "LHE01", "query", encoder)


def test_cli_uses_verified_pts_decodes_sheet_and_scores_each_frame_once(tmp_path, monkeypatch):
    root = tmp_path / "source"
    folder = root / "small" / "LHE"
    folder.mkdir(parents=True)
    (folder / "LHE01.mp4").write_bytes(b"fixed")
    digest = hashlib.sha256(b"fixed").hexdigest()
    (folder / "vbslhe-SHA256.txt").write_text("LHE01.mp4 " + digest)
    track = SimpleNamespace(
        average_rate=Fraction(30000, 1001), time_base=Fraction(1, 30000), start_time=0, frames=360
    )
    media = SimpleNamespace(streams=SimpleNamespace(video=[track]))
    monkeypatch.setitem(
        sys.modules, "av", SimpleNamespace(open=lambda *a, **kw: nullcontext(media))
    )

    def decode(media, track, step, first, last):
        assert step == 1001
        for i in range(first, last + 1):
            yield i, SimpleNamespace(pts=i * step, to_image=lambda: Image.new("RGB", (8, 8)))

    monkeypatch.setattr(cli, "_decode", decode)
    batches = []

    def encode(images):
        batches.append(len(images))
        return np.ones((len(images), 768))

    encoder = SimpleNamespace(
        local_files_only=True,
        fingerprint="mock",
        encode_images=encode,
        encode_text_with_diagnostics=lambda text: (
            np.ones((1, 768)),
            SimpleNamespace(dropped_tokens=0),
        ),
    )
    sheet = tmp_path / "review.jpg"
    result = cli.search(root, "LHE01", "example", encoder, sheet=sheet)
    assert result["source_sha256"] == digest
    assert result["insufficient_regions"] and result["actual_regions"] == 1
    assert max(batches) == 2 and sum(batches) == result["count"] == 360
    for row in result["hits"]:
        assert row["pts"] == 1001 * row["source_frame_idx"]
        assert row["timestamp_ms"] == round(Fraction(row["pts"], 30))
    with Image.open(sheet) as page:
        assert page.format == "JPEG" and page.size == (800, 1360)
    track.start_time = 1001
    with pytest.raises(ValueError, match="CFR"):
        cli.search(root, "LHE01", "example", encoder)
