"""The default suite exercises the packet clock without PyAV or media files."""

from __future__ import annotations

import sys
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts.vbs_sequence_decode import seek_local, seek_previews


class Packet:
    size = 5
    is_discard = is_corrupt = False
    time_base = Fraction(1, 2000)

    def __init__(self, pts, key):
        self.pts = pts
        self.key_frame = self.is_keyframe = key

    def __bytes__(self):
        return b"\0\0\0\x01\x65"

    def to_image(self):
        return self.pts


class Media:
    def __init__(self):
        # A pre-boundary PTS rounding to 500 must not become a 500 ms sample.
        ticks = [0, 999, 1022, 3000, 3999, 5020, 6011, 7000, 8000, 9311, 11000]
        self.frames = [Packet(t, t in {0, 3999, 6011, 8000}) for t in ticks]
        self.track = SimpleNamespace(
            name="h264",
            codec_context=SimpleNamespace(extradata=b"\x01\x64\x00\x0b\xff"),
            time_base=Packet.time_base,
            frames=len(ticks),
        )
        self.streams = SimpleNamespace(video=[self.track])
        self.seeks = []
        self.adjust = {}

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def demux(self, stream):
        assert stream is self.track
        # Presentation order differs from decoding order.
        yield from self.frames[::2]
        yield from self.frames[1::2]
        yield SimpleNamespace(size=0)

    def seek(self, offset, *, stream, backward, any_frame):
        assert stream is self.track and backward and not any_frame
        self.seeks.append(offset)
        self.pos = self.adjust.get(offset, offset)

    def decode(self, stream):
        assert stream is self.track
        return (f for f in self.frames if f.pts >= self.pos)


@pytest.fixture
def media(monkeypatch):
    data = Media()
    monkeypatch.setitem(sys.modules, "av", SimpleNamespace(open=lambda *a, **k: data))
    return data


def no_fallback(*args):
    pytest.fail("Unexpected sequential fallback")


def local(*, indexed=(0,), windows=((0, 6000),), budget=None, fallback=no_fallback):
    return list(seek_local(Path("sample.mp4"), indexed, windows, 1000, budget, fallback=fallback))


def test_real_clock_before_rounding_and_even_budget(media):
    assert local(windows=((4500, 5500), (511, 511))) == [(511, 1022), (4656, 9311), (5500, 11000)]
    assert media.seeks == [0, 8000]
    assert local(indexed=(511,), budget=3) == [(1500, 3000), (3500, 7000), (5500, 11000)]
    assert local(indexed=(511,), windows=((500, 511),), budget=1) == []


def test_earlier_seek_never_duplicates_overlapping_frames(media):
    media.adjust[8000] = 0
    assert local(windows=((0, 700), (4500, 5000))) == [(511, 1022), (4656, 9311)]
    assert media.seeks == [0, 8000]


def test_previews_round_then_find_first_pts_once(media):
    stream = seek_previews(Path("sample.mp4"), {500, 501, 511, 4000, 5600}, fallback=no_fallback)
    assert [t for t, _ in stream] == [500, 511, 4000]
    assert media.seeks == [0, 8000]


@pytest.mark.parametrize("layout", ["non_avc", "open_gop", "discard", "duplicate"])
def test_unknown_packet_layout_falls_back_before_seek(media, layout, monkeypatch):
    if layout == "non_avc":
        media.track.name = "mpeg4"
    elif layout == "open_gop":
        monkeypatch.setattr(Packet, "__bytes__", lambda _: b"\0\0\0\x01\x61")
    elif layout == "discard":
        media.frames[2].is_discard = True
    else:
        media.frames[2].pts = 999
    assert local(fallback=lambda *args: iter([(100, "sequential")])) == [(100, "sequential")]
    assert not media.seeks


def test_checks_whole_clock_when_only_an_early_window_is_requested(media):
    with pytest.raises(ValueError, match="coverage"):
        local(indexed=(8000,), windows=((0, 550),))
    media.frames[-1].pts = 14000
    with pytest.raises(ValueError, match="missing timestamps"):
        local(windows=((0, 550),))
    assert not media.seeks


def test_incomplete_or_damaged_media_rejected_before_seek(media):
    media.track.frames += 1
    with pytest.raises(ValueError, match="truncated"):
        local()
    media.frames[-1].is_corrupt = True
    with pytest.raises(ValueError, match="Corrupt"):
        local()
    assert not media.seeks


def test_wrong_seek_or_decoder_short_read_is_an_error(media, monkeypatch):
    media.adjust[0] = 3999
    with pytest.raises(ValueError, match="position"):
        local()
    monkeypatch.setattr(media, "decode", lambda *_: iter(media.frames[:2]))
    with pytest.raises(ValueError, match="Missing frames"):
        local()
    monkeypatch.setattr(media, "decode", lambda *_: iter(media.frames[::2]))
    with pytest.raises(ValueError, match="Unexpected frame"):
        local()
