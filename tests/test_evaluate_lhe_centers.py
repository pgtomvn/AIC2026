"""Offline checks for three-center selection and the optional LHE offset scans."""

from fractions import Fraction
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import evaluate_lhe_centers as evaluate
from scripts import search_lhe_scenes as ls


def test_choice_freezes_primary_and_excludes_exact_boundary():
    scores = {0: 1, 400: 0.99, 500: 0.8, 1200: 0.7, 4900: 0.5}
    assert evaluate.center_choices(scores, {400: 0.99, 2000: 0.4}, Fraction(10)) == {
        "baseline": [0, 500, 1200],
        "anchor_2": [0, 2000, 1200],
        "anchor_3": [0, 500, 2000],
        "spread_3": [0, 500, 4900],
    }
    with pytest.raises(ValueError):
        evaluate.center_choices({0: 1, 40: 0.5}, {}, Fraction(1))


def test_held_out_rows_never_enter_rank_and_rotation_has_fixed_budget():
    x = np.eye(24, dtype=np.float16)
    x[3] = x[2]
    rows = evaluate._folds(list(range(0, 2400, 100)), list(map(str, range(24))), Fraction(1), x)
    assert len(rows) == 22
    assert sum(r["repeated"] for r in rows) == 2
    for r in rows:
        assert r["query"] % 2 != r["parity"]
        for centers in r["choices"].values():
            assert len(set(centers)) == 3 and all(c % 2 == r["parity"] for c in centers)
        assert r["choices"]["baseline"][0] == (5 - r["query"] if r["repeated"] else r["parity"])
    assert evaluate._metrics(rows, unique=True)["queries"] == 20
    metrics = evaluate._metrics(rows, unique=False)
    assert all(0 <= v["null"] <= 22 for v in metrics["policies"].values())
    assert evaluate._summary([metrics])["policies"]["baseline"]["delta_ci95"] == [0, 0]


def test_offset_windows_protect_budget_and_fractional_clock():
    grid = list(range(500, 14500, 1000))
    fps = Fraction(30000, 1001)
    peaks = [1500, 5500, 9500]
    blocks = ls.split_windows(peaks, grid, set(), fps)
    assert blocks[0][0] == {round(5000 + j * fps / 2) for j in range(-9, 10, 2)}
    assert len(set().union(*[b for pair in blocks for b in pair])) == 40
    assert ls.split_windows(peaks, grid, {min(blocks[0][0])}, fps) is None
    assert ls.split_windows([1500, 5500, 6500], grid, set(), fps) is None
    assert ls.split_windows([1500, 500, 9500], grid, set(), fps) is None
    assert ls.split_windows([1500, 5500, 13500], grid, set(), fps) is None


@pytest.mark.parametrize("edge", [False, True])
def test_offset_pass_decodes_only_four_short_blocks_or_falls_back(monkeypatch, edge):
    from PIL import Image

    track = SimpleNamespace(time_base=Fraction(1, 10), average_rate=Fraction(10), frames=48000)
    media = SimpleNamespace(streams=SimpleNamespace(video=[track]))
    grid = list(range(200, 48000, 400))
    pool = {i: (["base", "uniform"], i) for i in grid}
    peaks = [grid[3], grid[0 if edge else 7], grid[13]]
    requests = []

    def decode(media, track, step, first, last):
        requests.append((first, last))
        for i in range(first, last + 1):
            yield i, SimpleNamespace(to_image=lambda i=i: Image.new("I", (1, 1), i))

    def embed(images):
        result = np.zeros((len(images), 768))
        result[:, 1] = 1
        for j, x in enumerate(images):
            i = x if isinstance(x, int) else x.getpixel((0, 0))
            result[j, 0] = 4 - peaks.index(i) if i in peaks else 0
        return result

    monkeypatch.setattr(ls, "_decode", decode)
    args = media, SimpleNamespace(encode_images=embed), np.eye(1, 768), pool, 1, ("uniform",), True
    default = ls._search(*args, expand_regions=3)["uniform"]
    standard = default.pop("expanded")
    original = list(requests)
    requests.clear()
    output = ls._search(*args, expand_regions=3, offset_windows=True)["uniform"]
    extra = output.pop("expanded")
    receipt = extra.pop("offset_windows")
    assert output == default and extra["centers"] == peaks
    assert extra["count"] == standard["count"] == 210
    assert extra["windows"][0] == standard["windows"][0]
    if edge:
        assert extra == standard and requests == original
        assert receipt == dict(applied=False, blocks=[])
    else:
        assert receipt["applied"] and len(requests) == 6
        blocks = [b for pair in receipt["blocks"] for b in pair]
        assert requests[2:] == [(min(b), max(b)) for b in blocks]
        assert all(last - first == 90 for first, last in requests[2:])
        assert [w["count"] for w in extra["windows"]] == [51, 21, 21]


@pytest.mark.parametrize(("strategy", "regions"), [("scene", 3), ("base", 3), ("uniform", 2)])
def test_offset_incompatible_arguments_fail_before_io(tmp_path, strategy, regions):
    with pytest.raises(ValueError, match="Offset windows"):
        ls.search(
            tmp_path,
            tmp_path,
            "LHE01",
            SimpleNamespace(local_files_only=True),
            strategy=strategy,
            query="test",
            refine=True,
            expand_regions=regions,
            offset_windows=True,
        )
