"""CPU fixtures for the offline moment ranking command."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import rank_vbs_moments as tool


class FakeEncoder:
    local_files_only = True
    fingerprint = "a" * 16

    def __init__(self, *, dropped=0):
        self.calls = []
        self.dropped = dropped
        self.unloaded = False

    def encode_text_with_diagnostics(self, text):
        self.calls.append(text)
        values = np.eye(2, 768, dtype=np.float32)
        if text == "Blue.":
            values = values[1:]
        return values, SimpleNamespace(dropped_tokens=self.dropped)

    def unload(self):
        self.unloaded = True


def make_folder(
    parent: Path,
    batch: str = "vbs-v3c",
    video: str = "00005",
    times: tuple[int, ...] = (0, 100, 5100, 11200),
) -> Path:
    folder = parent / batch / FakeEncoder.fingerprint
    folder.mkdir(parents=True, exist_ok=True)
    records = [
        dict(
            batch_id=batch,
            video_id=video,
            keyframe_ordinal=i + 1,
            source_frame_idx=i * 30 + 12,
            timestamp_ms=t,
        )
        for i, t in enumerate(times)
    ]
    metadata = dict(
        batch_id=batch,
        video_id=video,
        frames=records,
        model_fingerprint=FakeEncoder.fingerprint,
        vector_dimension=768,
    )
    (folder / (video + ".json")).write_text(json.dumps(metadata), encoding="utf-8")
    x = np.zeros((len(times), 768), dtype=np.float16)
    x[:, 0] = 1
    x[1:, 1] = 1
    np.save(folder / (video + ".npy"), x, allow_pickle=False)
    return folder


def test_cli_uses_offline_configuration_and_emits_real_identity(tmp_path, monkeypatch, capsys):
    dirs = [
        make_folder(tmp_path, b, v)
        for b, v in [("vbs-v3c", "00001"), ("vbs-mvk2", "Site_0031"), ("vbs-mvk1", "Site_0031")]
    ]
    enc = FakeEncoder()

    def factory(*args, **kwargs):
        assert kwargs["device"] == "cpu" and kwargs["local_files_only"] is True
        return enc

    monkeypatch.setattr(tool, "SigLIP2Encoder", factory)
    assert (
        tool.main(["--query", "Blue.", "--matrices", str(dirs[0].parent), *map(str, dirs[1:])]) == 0
    )
    result = json.loads(capsys.readouterr().out)
    assert enc.unloaded and enc.calls == ["Blue."]
    assert result["method"] == "three"
    assert (result["videos"], result["frames"], result["chunks"], result["sentences"]) == (
        3,
        12,
        1,
        0,
    )
    assert [g["batch_id"] for g in result["groups"]] == ["vbs-mvk1", "vbs-mvk2", "vbs-v3c"]
    assert len(result["ranked"]) == 9
    item = result["ranked"][0]
    assert item == dict(
        batch_id="vbs-mvk1",
        video_id="Site_0031",
        keyframe_ordinal=2,
        source_frame_idx=42,
        timestamp_ms=100,
        cosine=pytest.approx(2**-0.5),
    )
    assert all(len(g["moments"]) == 3 for g in result["groups"])


def test_event_option_accepts_lhe_and_keeps_source_clock(tmp_path):
    folder = make_folder(tmp_path, "vbs-lhe", "LHE01")
    result = tool.search("Red. Blue.", [folder], FakeEncoder(), events=True)
    assert result["method"] == "events" and result["sentences"] == 2
    assert result["ranked"][0]["video_id"] == "LHE01"
    assert result["groups"][0]["moments"][0]["source_frame_idx"] == 12
    with pytest.raises(ValueError, match="one ranking"):
        tool.search("Red.", [folder], FakeEncoder(), events=True, adaptive=True)


def test_adaptive_decision_uses_normalized_sentence_means(tmp_path, monkeypatch):
    folder = make_folder(tmp_path)
    enc = FakeEncoder()
    rank = tool.adaptive_moments
    captured = []

    def record(keys, scores, sentences):
        captured.append((scores, sentences))
        return rank(keys, scores, sentences)

    monkeypatch.setattr(tool, "adaptive_moments", record)
    result = tool.search(" Red. Blue. ", [folder], enc, adaptive=True)
    assert enc.calls == ["Red. Blue.", "Red.", "Blue."]
    assert (result["method"], result["chunks"], result["sentences"]) == ("adaptive", 2, 2)
    raw, sentences = captured[0]
    assert raw.dtype == sentences.dtype == np.float64
    np.testing.assert_allclose(raw[0], [1.0, 0.0])
    np.testing.assert_allclose(sentences[:2], [[2**-0.5, 0.0], [1.0, 2**-0.5]])
    assert len(result["ranked"]) == 1
    assert result["groups"][0]["moments"][0] == result["ranked"][0]


def test_top_ten_frame_budget_and_uniqueness(tmp_path):
    for n in range(14):
        folder = make_folder(tmp_path, video=f"{n:05d}")
    result = tool.search("Blue.", [folder], FakeEncoder())
    assert len(result["ranked"]) == len(result["groups"]) == 10
    assert len({(r["video_id"], r["source_frame_idx"]) for r in result["ranked"]}) == 10


@pytest.mark.parametrize(
    "name,value",
    [
        ("model_fingerprint", "wrong"),
        ("batch_id", "aic26-b2"),
        ("video_id", "00003"),
        ("vector_dimension", 512),
        ("frames", []),
        ("frames", [{}]),
        ("frames", None),
    ],
)
def test_invalid_metadata_before_loading_query(tmp_path, name, value):
    folder = make_folder(tmp_path)
    path = folder / "00005.json"
    data = json.loads(path.read_bytes())
    data[name] = value
    path.write_text(json.dumps(data), encoding="utf-8")
    enc = FakeEncoder()
    with pytest.raises(ValueError):
        tool.search("X", [folder], enc)
    assert not enc.calls


@pytest.mark.parametrize(
    "name,value",
    [
        ("keyframe_ordinal", 1),
        ("timestamp_ms", -1),
        ("source_frame_idx", True),
        ("source_frame_idx", 12),
        ("video_id", "wrong"),
        ("batch_id", "vbs-mvk2"),
    ],
)
def test_invalid_timeline(tmp_path, name, value):
    folder = make_folder(tmp_path)
    path = folder / "00005.json"
    data = json.loads(path.read_bytes())
    data["frames"][1][name] = value
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError):
        tool.search("X", [folder], FakeEncoder())


@pytest.mark.parametrize(
    "kind", ["zero", "nan", "short", "trailing", "zip", "pickle", "dimension", "int"]
)
def test_invalid_matrix(tmp_path, kind):
    folder = make_folder(tmp_path)
    path = folder / "00005.npy"
    if kind == "short":
        path.write_bytes(path.read_bytes()[:-1])
    elif kind == "trailing":
        path.write_bytes(path.read_bytes() + b"extra")
    elif kind == "zip":
        with path.open("wb") as f:
            np.savez(f, array=np.ones((4, 768)))
    elif kind == "pickle":
        np.save(path, np.ones((4, 768), dtype=object))
    elif kind == "dimension":
        np.save(path, np.ones((4, 512)))
    elif kind == "int":
        np.save(path, np.ones((4, 768), dtype=int))
    else:
        np.save(path, np.full((4, 768), 0.0 if kind == "zero" else np.nan))
    with pytest.raises(ValueError):
        tool.search("X", [folder], FakeEncoder())


def test_orphans_duplicates_and_missing_panels(tmp_path):
    folder = make_folder(tmp_path)
    enc = FakeEncoder()
    with pytest.raises(ValueError, match="duplicate"):
        tool.search("X", [folder, folder.parent], enc)
    with pytest.raises(ValueError, match="paired JSON"):
        tool.search("X", [tmp_path], enc)
    (folder / "extra.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="paired JSON"):
        tool.search("X", [folder], enc)
    assert not enc.calls


def test_no_online_mode_or_silent_query_loss(tmp_path):
    folder = make_folder(tmp_path)
    enc = FakeEncoder()
    enc.local_files_only = False
    with pytest.raises(ValueError, match="offline"):
        tool.search("X", [folder], enc)
    with pytest.raises(ValueError, match="truncated"):
        tool.search("X", [folder], FakeEncoder(dropped=3))
    with pytest.raises(ValueError, match="16 sentences"):
        tool.search("test. " * 17, [folder], FakeEncoder(), adaptive=True)
    with pytest.raises(ValueError, match="non-empty"):
        tool.search("  ", [folder], FakeEncoder())


def test_cli_unloads_after_failure(tmp_path, monkeypatch, capsys):
    enc = FakeEncoder(dropped=3)
    monkeypatch.setattr(tool, "SigLIP2Encoder", lambda *args, **kwargs: enc)
    with pytest.raises(SystemExit) as error:
        tool.main(["--query", "test", "--matrices", str(make_folder(tmp_path)), "--adaptive"])
    out = capsys.readouterr()
    assert not out.out and "truncated" in out.err and error.value.code == 2 and enc.unloaded
