"""CPU-only checks for the finite English description bank. Use no weights or network."""

from __future__ import annotations

import hashlib
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from src.embedding import domain_captions as dc


@pytest.fixture
def local(monkeypatch):
    calls = []

    def rows(sentences):
        calls.append(sentences)
        return np.eye(len(sentences), 768, dtype=np.float32)

    dc._bank.cache_clear()
    monkeypatch.setattr(dc, "_text_vectors", rows)
    yield calls
    dc._bank.cache_clear()


def test_build_once_even_for_parallel_batches(local):
    batches = ("vbs-mvk1", "vbs-mvk2", "vbs-lhe") * 3
    with ThreadPoolExecutor(max_workers=3) as pool:
        banks = list(pool.map(dc.build_bank, batches))
    assert len(local) == 2
    assert all(
        b is banks[2] if k == "vbs-lhe" else b is banks[0]
        for b, k in zip(banks, batches, strict=True)
    )
    assert banks[0] is not banks[2]
    assert dc.MODEL_ID == "f0eb28f4eb20d306"
    assert dc.FINGERPRINT == "23f19bad23c4cdc8"
    assert len(dc.V3C_FINGERPRINT) == 16 and dc.V3C_FINGERPRINT != dc.FINGERPRINT


def test_english_vocabularies_are_visual_and_distinct():
    for entries in (dc._UNDERWATER, dc._LHE, dc._V3C):
        assert len(set(entries)) == len(entries) > 10
        assert all(
            s.isascii() and s.endswith(".") and s.strip() == s and len(s.split()) >= 5
            for s in entries
        )
    underwater = " ".join(dc._UNDERWATER).lower()
    assert all(t in underwater for t in ("coral", "diver", "fish", "air bubbles", "murky"))
    neutral = " ".join(dc._LHE).lower()
    assert all(t in neutral for t in ("tool", "pink", "surface", "dark", "blurred"))
    assert not any(
        t in neutral for t in ("diagnosis", "surgery", "organ", "injury", "patient", "disease")
    )


def test_rank_preserves_input_rows_ties_and_order_across_blocks(local):
    select = dc.build_bank("vbs-mvk1")
    values = np.zeros((1027, 768), dtype=np.float16)
    values[:, 1] = 0.5
    values[0, 2] = 2
    values[1024, 0] = 0.5
    values[-1, 3] = 10
    before = values.copy()
    values.flags.writeable = False
    names = local[0]
    expected = [names[2]] + [names[1]] * 1023 + [names[0], names[1], names[3]]
    assert select(values) == expected == select(values.astype(np.float32))
    assert np.array_equal(values, before)
    assert select(values[:0]) == []


def test_v3c_independent_labels_and_no_cache_eviction(local):
    bank = dc.build_bank("vbs-v3c")
    assert 100 <= len(local[0]) <= 160
    assert "black screen" in " ".join(local[0]) and "title card" in " ".join(local[0])
    assert dc.build_bank("vbs-mvk1") is dc.build_bank("vbs-mvk2")
    assert dc.build_bank("vbs-lhe") is not bank
    assert dc.build_bank("vbs-v3c") is bank
    assert len(local) == 3
    assert bank(np.eye(len(local[0]), 768, dtype=np.float32)) == list(local[0])


def test_v3c_label_version_has_separate_cache_and_keeps_old_fingerprint(local):
    v1 = dc.build_bank("vbs-v3c")
    v2 = dc.build_v3c_v2_bank()
    assert dc.V3C_FINGERPRINT == "166f282f546afabf"
    assert dc.V3C_V2_FINGERPRINT == "e5c9424963420229"
    assert local == [dc._V3C, dc._V3C_V2_PROMPTS]
    assert dc._V3C_V2_PROMPTS[: len(dc._V3C)] == dc._V3C
    assert set(dc._V3C_LABELS) <= set(dc._V3C)
    assert len(set(dc._V3C_V2_LABELS)) == len(dc._V3C_V2_PROMPTS) == 248
    assert all(
        label.isascii() and label.startswith("The image shows ") and label.endswith(".")
        for label in dc._V3C_V2_LABELS
    )
    dc.build_bank("vbs-mvk1")
    dc.build_bank("vbs-lhe")
    assert dc.build_v3c_v2_bank() is v2
    assert dc.build_bank("vbs-v3c") is v1
    assert len(local) == 4
    matrix = np.eye(len(dc._V3C_V2_PROMPTS), 768, dtype=np.float16)
    assert v2(matrix) == list(dc._V3C_V2_LABELS)
    assert v1(matrix[: len(dc._V3C)]) == list(dc._V3C)
    assert v2(matrix[:0]) == []
    with pytest.raises(ValueError, match="nonzero"):
        v2(np.zeros((1, 768), dtype=np.float16))


def test_v3c_v2_support_uses_labels_without_loading_vectors(local):
    assert dc.v3c_v2_supports(lambda label: "title card" in label)
    assert dc.v3c_v2_supports(lambda label: label == "The image shows a person in a dark room.")
    assert not dc.v3c_v2_supports(lambda label: "looking at the camera" in label)
    assert not local


def test_v3c_v2_does_not_claim_unobserved_actions(local):
    prompts = dc._V3C_V2_PROMPTS
    vectors = np.eye(len(prompts), 768, dtype=np.float16)
    indices = [
        prompts.index("The image shows two people talking."),
        prompts.index("The image shows a machine with moving parts."),
        prompts.index("The image shows a diver underwater."),
    ]
    assert dc.build_v3c_v2_bank()(vectors[indices]) == [
        "The image shows two people.",
        "The image shows machinery.",
        "The image shows a diver underwater.",
    ]
    with pytest.raises(ValueError, match="Misaligned caption labels"):
        dc._bank(prompts, dc._V3C)


@pytest.mark.parametrize("batch", ["vbs-v3c-other", "vbs-mvk", "lhe", "", None])
def test_unknown_domains_never_load_the_model(batch, local):
    with pytest.raises(ValueError):
        dc.build_bank(batch)
    assert not local


@pytest.mark.parametrize(
    "matrix",
    [
        np.zeros((1, 768)),
        np.ones((2, 767)),
        np.ones((768,)),
        np.ones((0, 7)),
        np.ones((2, 768), dtype=np.uint8),
        np.full((1, 768), np.nan),
        np.full((1, 768), np.inf),
        [[0.0] * 768],
        None,
    ],
)
def test_invalid_images_do_not_get_filler_text(matrix, local):
    with pytest.raises(ValueError):
        dc.build_bank("vbs-lhe")(matrix)


def test_bad_model_output_is_not_cached(local, monkeypatch):
    monkeypatch.setattr(dc, "_text_vectors", lambda group: np.ones((1, 768)))
    with pytest.raises(ValueError, match="Misaligned"):
        dc.build_bank("vbs-lhe")
    assert dc._bank.cache_info().currsize == 0


def test_missing_or_changed_snapshot_is_rejected(tmp_path, monkeypatch):
    files = tmp_path / "models"
    files.mkdir()
    monkeypatch.setattr(dc, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(dc, "_ROOT", files)
    with pytest.raises(ValueError, match="unavailable"):
        dc._assets()
    for key, name in [("_WEIGHTS", "model.safetensors"), ("_TOKENIZER", "tokenizer.json")]:
        (files / name).write_bytes(b"mock")
        monkeypatch.setattr(dc, key, hashlib.sha256(b"mock").hexdigest())
    dc._assets()
    (files / "tokenizer.json").write_bytes(b"changed")
    with pytest.raises(ValueError, match="digest"):
        dc._assets()
    dc._verified.cache_clear()


def test_short_or_missing_end_token_rejected():
    for tokens in ([1] * 63, [0] * 64, [1] * 65):
        with pytest.raises(ValueError):
            dc._encode(None, tokens)
