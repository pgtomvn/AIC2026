"""Offline LHE search checks without PyAV, models or storage services."""

import hashlib
import json
from fractions import Fraction
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import search_lhe_scenes as ls


def test_grid_rounds_each_offset_and_clips_both_boundaries():
    rate = Fraction(30000, 1001)
    grid = ls._grid(1000, rate, 3000, 20, 1)
    assert len(grid) == 41
    assert min(grid) == 401 and max(grid) == 1599
    assert ls._grid(0, Fraction(25), 6, 5, 10) == {0, 2, 5}
    assert ls._grid(5, Fraction(25), 6, 5, 10) == {0, 3, 5}


def test_rank_ties_use_time_and_keep_exact_pts():
    r = ls._rank({8: 0.9, 3: 0.9, 1: 0.8}, 1001, Fraction(1, 30000))
    assert [x["source_frame_idx"] for x in r["hits"]] == [3, 8, 1]
    assert r["hits"][0]["pts"] == 3003
    assert r["hits"][0]["timestamp_ms"] == 100


def test_reject_transfer_and_invalid_queries(tmp_path):
    for options in (
        dict(query=" "),
        dict(query="x", reference=b"a"),
        dict(reference=b""),
        dict(query="x", strategy="none"),
        {},
    ):
        with pytest.raises(ValueError):
            ls.search(
                tmp_path, tmp_path, "LHE01", SimpleNamespace(local_files_only=True), **options
            )
    with pytest.raises(ValueError):
        ls.search(tmp_path, tmp_path, "LHE01", SimpleNamespace(local_files_only=False), query="x")
    with pytest.raises(ValueError):
        ls.search(tmp_path, tmp_path, "../LHE01", SimpleNamespace(local_files_only=True), query="x")


def test_refine_keeps_peak_and_retargets_fine_window(monkeypatch):
    from PIL import Image

    track = SimpleNamespace(time_base=Fraction(1, 10), average_rate=Fraction(10), frames=1000)
    media = SimpleNamespace(streams=SimpleNamespace(video=[track]))
    pool = {100: (["base", "scene", "uniform"], 100), 800: (["uniform"], 800)}

    def decode(media, track, step, first, last):
        for i in range(first, last + 1):
            yield i, SimpleNamespace(to_image=lambda i=i: Image.new("I", (1, 1), i))

    monkeypatch.setattr(ls, "_decode", decode)

    def vectors(images):
        x = np.zeros((len(images), 768))
        for j, im in enumerate(images):
            i = im if isinstance(im, int) else im.getpixel((0, 0))
            x[j, 0] = 1
            x[j, 1] = abs(154 - i)
        return x

    encoder = SimpleNamespace(encode_images=vectors)
    out = ls._search(media, encoder, vectors([154]), pool, 1, ("scene", "uniform"), True)
    for stages in out.values():
        assert [
            stages[k]["hits"][0]["source_frame_idx"] for k in ("sample", "second", "tenth")
        ] == [100, 150, 154]
        assert stages["anchors"]["count"] == 1
        assert stages["anchors"]["hits"][0]["source_frame_idx"] == 100
        assert stages["tenth"]["hits"][0]["cosine"] == 1
    assert out["scene"]["tenth"]["count"] == 41
    assert out["uniform"]["sample"]["count"] == 2
    split = ls._search(media, encoder, vectors([154]), pool, 1, ("scene", "uniform"), True, 2)
    assert split["uniform"]["second"]["centers"] == [100, 800]
    assert split["uniform"]["tenth"]["centers"] == [150]
    assert split["uniform"]["tenth"]["count"] == 52
    assert split["scene"]["tenth"]["count"] == 41


@pytest.mark.parametrize("count", [0, 6, 2.5, True])
def test_reject_invalid_expansion_before_media_access(tmp_path, count):
    encoder = SimpleNamespace(local_files_only=True)
    with pytest.raises(ValueError, match="Expansion"):
        ls.search(
            tmp_path, tmp_path, "LHE01", encoder, query="x", refine=True, expand_regions=count
        )


def test_expansion_requires_an_unsplit_refinement(tmp_path):
    encoder = SimpleNamespace(local_files_only=True)
    for settings in (dict(refine=False), dict(refine=True, regions=2)):
        with pytest.raises(ValueError, match="Expansion"):
            ls.search(tmp_path, tmp_path, "LHE01", encoder, query="x", expand_regions=3, **settings)


def test_centers_check_every_preceding_peak_and_break_ties_by_time():
    scores = {1000: 0.95, 1400: 0.9, 3000: 0.8, 2000: 0.8, 2399: 0.8}
    assert ls._centers(scores, Fraction(10), 4) == [1000, 2000, 3000]
    assert ls._centers(scores, Fraction(999, 100), 2) == [1000, 1400]


def test_protected_expansion_preserves_primary_and_limits_work(monkeypatch):
    from PIL import Image

    track = SimpleNamespace(time_base=Fraction(1, 10), average_rate=Fraction(10), frames=6500)
    media = SimpleNamespace(streams=SimpleNamespace(video=[track]))
    pool = {i: (["base", "uniform"], i) for i in (500, 1500, 2500, 3500, 4500, 5500)}
    requests = []
    encoded = []

    def decode(media, track, step, first, last):
        requests.append((first, last))
        for i in range(first, last + 1):
            yield i, SimpleNamespace(to_image=lambda i=i: Image.new("I", (1, 1), i))

    def vectors(images):
        x = np.zeros((len(images), 768))
        for j, image in enumerate(images):
            i = image if isinstance(image, int) else image.getpixel((0, 0))
            encoded.append(i)
            x[j, 0] = 1
            # A distant stronger match must not change the protected top one.
            x[j, 1] = {
                500: 4,
                1500: 5,
                2500: 6,
                3500: 7,
                4500: 8,
                5500: 9,
                690: 3,
                694: 2,
                1530: 1,
                2400: 1,
                2600: 1,
            }.get(i, 10)
        return x

    monkeypatch.setattr(ls, "_decode", decode)
    query = np.zeros((1, 768))
    query[0, 0] = 1
    args = media, SimpleNamespace(encode_images=vectors), query, pool, 1, ("uniform",), True
    original = ls._search(*args)["uniform"]
    assert "expanded" not in original
    for n in (1, 2, 3, 4, 5):
        requests.clear()
        encoded.clear()
        stages = ls._search(*args, expand_regions=n)["uniform"]
        review = stages.pop("expanded")
        assert stages == original
        assert review["hits"][0] == original["tenth"]["hits"][0]
        assert review["actual_regions"] == n
        if n > 1:
            assert review["hits"][1]["cosine"] > review["hits"][0]["cosine"]
        ids = [row["source_frame_idx"] for row in review["hits"]]
        assert ids[:n] == [694, 1530, 2400, 3500, 4500][:n]
        assert len(ids) == len(set(ids)) == 10
        assert review["centers"] == list(pool)[:n]
        assert not review["insufficient_regions"]
        windows = review["windows"]
        assert [w["center"]["source_frame_idx"] for w in windows] == review["centers"]
        assert windows[0]["count"] == 51
        assert (windows[0]["first_pts"], windows[0]["last_pts"]) == (300, 700)
        assert [w["hits"][0] for w in windows] == review["hits"][:n]
        assert all(len(w["hits"]) == 3 for w in windows)
        assert all(w["count"] == 21 for w in windows[1:])
        if n > 1:
            assert (windows[1]["first_pts"], windows[1]["last_pts"]) == (1400, 1600)
        assert review["added"] == 20 * (n - 1)
        assert review["count"] == len(encoded) == len(set(encoded)) == 56 + 20 * (n - 1)
        assert (
            requests
            == [(300, 700), (685, 695), (1400, 1600), (2400, 2600), (3400, 3600), (4400, 4600)][
                : n + 1
            ]
        )


def test_missing_regions_and_clipped_window(monkeypatch):
    from PIL import Image

    track = SimpleNamespace(time_base=Fraction(1, 10), average_rate=Fraction(10), frames=1001)
    media = SimpleNamespace(streams=SimpleNamespace(video=[track]))
    pool = {i: (["base"], i) for i in (0, 400, 1000)}

    def decode(media, track, step, first, last):
        assert 0 <= first <= last < track.frames
        for i in range(first, last + 1):
            yield i, SimpleNamespace(to_image=lambda: Image.new("I", (1, 1)))

    monkeypatch.setattr(ls, "_decode", decode)
    encoder = SimpleNamespace(encode_images=lambda ims: np.eye(1, 768).repeat(len(ims), axis=0))
    args = media, encoder, np.ones((1, 768)), pool, 1, ("base",), True
    stages = ls._search(*args, expand_regions=5)["base"]
    review = stages["expanded"]
    assert review["insufficient_regions"] and review["requested_regions"] == 5
    assert review["actual_regions"] == 2
    assert review["centers"] == [0, 1000] and review["added"] == 10
    assert review["hits"][1]["source_frame_idx"] == 900
    assert review["windows"][1]["count"] == 11
    assert review["windows"][1]["last_pts"] == 1000
    del pool[1000]
    review = ls._search(*args, expand_regions=2)["base"]["expanded"]
    assert review["centers"] == [0] and review["added"] == 0 and review["insufficient_regions"]


def test_window_retains_center_even_when_outside_local_top_three():
    scores = {i: i / 10 for i in range(5)}
    w = ls._window(2, set(scores), scores, 1001, Fraction(1, 30000))
    assert w["first_pts"] == 0 and w["last_pts"] == 4004 and w["count"] == 5
    assert w["center"]["pts"] == 2002
    w = ls._window(1, set(scores), scores, 1001, Fraction(1, 30000))
    assert [h["pts"] for h in w["hits"]] == [4004, 3003, 2002]
    assert w["center"]["source_frame_idx"] == 1 and w["center"]["timestamp_ms"] == 33


def test_window_review_retains_peak_and_spreads_without_changing_cosine_ranks():
    scores = {0: 0.2, 4: 0.91, 5: 0.99, 6: 0.92, 10: 0.3, 100: 1.0}
    window = ls._window(4, scores.keys() - {100}, scores, 2, Fraction(1, 20))
    assert [h["source_frame_idx"] for h in window["hits"]] == [5, 6, 4]
    assert [h["timestamp_ms"] for h in window["review_hits"]] == [500, 1000, 0]
    scores[10] = 0.2
    assert ls._review_indices({0, 5, 10}, scores) == [5, 0, 10]
    assert ls._review_indices({10}, scores) == [10]
    assert ls._review_indices({0, 10}, scores) == [0, 10]
    assert ls._review_indices(set(range(11)), dict.fromkeys(range(11), 1)) == [0, 10, 5]


def test_suggestions_keep_alternating_coarse_views_before_local_tail():
    primary = list(range(10))
    choices = ls._suggestions(primary, [100], [10, 200, 300], [98, 190, 500], Fraction(1))
    # 10 and 190 are exactly at the exclusion margin. Nearby frames can
    # return only after other alternatives have been exhausted.
    assert choices == [0, 100, 200, 300, 500, 1, 2, 3, 4, 5]
    assert ls._suggestions(primary, [], [400], [300], Fraction(1))[:3] == [0, 400, 300]


def test_cli_disallows_both_split_and_expansion(monkeypatch, capsys):
    monkeypatch.setattr(
        ls.sys,
        "argv",
        [
            "search_lhe_scenes",
            "--video",
            "LHE01",
            "--root",
            "r",
            "--samples",
            "s",
            "--query",
            "dog",
            "--refine",
            "--regions",
            "2",
            "--expand-regions",
            "3",
        ],
    )
    with pytest.raises(SystemExit) as exc:
        ls.main()
    assert exc.value.code == 2
    assert "--expand-regions" in capsys.readouterr().err


def test_validate_grid_and_check_image_identity(tmp_path, monkeypatch):
    root = tmp_path / "lhe"
    samples = tmp_path / "samples"
    track = SimpleNamespace(
        average_rate=Fraction(25), time_base=Fraction(1, 100), start_time=0, frames=120
    )
    meta = dict(video_id="LHE01", source_sha256="abc", fps_num=25, fps_den=1, time_base="1/100")
    rows = []
    plus = []
    for i in range(120):
        entry = dict(pts=4 * i, source_frame_idx=i, sha256=hashlib.sha256(b"img").hexdigest())
        if i % 5 == 2:
            rows.append(dict(**entry, file=f"{len(rows) + 1:05d}.webp"))
        else:
            plus.append(
                dict(
                    **entry,
                    file=f"pts-{4 * i}.webp",
                    timestamp_ms=40 * i,
                    strategies=["scene", "uniform"],
                )
            )
    raw = json.dumps(dict(**meta, frames=rows)).encode()
    side = dict(**meta, frames=plus, anchor_manifest_sha256=hashlib.sha256(raw).hexdigest())

    def read(path, limit):
        if path.suffix == ".webp":
            return b"img"
        return raw if path.parent.name == "keyframes" else json.dumps(side).encode()

    monkeypatch.setattr(ls, "_read", read)

    def read_pool():
        return ls._candidates(root, samples, "LHE01", track, "abc")

    assert len(read_pool()[0]) == 120
    for key, value in (
        ("file", "../pts-0.webp"),
        ("pts", 3),
        ("timestamp_ms", 1),
        ("sha256", "bad"),
        ("strategies", ["scene"]),
        ("source_frame_idx", 2),
    ):
        old = plus[0][key]
        plus[0][key] = value
        with pytest.raises(ValueError):
            read_pool()
        plus[0][key] = old
    side["anchor_manifest_sha256"] = "bad"
    with pytest.raises(ValueError):
        read_pool()
