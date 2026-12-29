"""Offline SigLIP2 query batching, cache isolation and integration."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from src.embedding import siglip_encoder
from src.embedding.cuda_health import CUDAEncoderRestartRequired
from src.embedding.siglip_encoder import SigLIP2Encoder
from src.retrieval.textual_kis import DenseChannel, TextualKISPipeline


class Tokens:
    def num_special_tokens_to_add(self, pair):
        return 1

    def encode(self, text, **kwargs):
        return list(map(ord, text))

    def decode(self, ids, **kwargs):
        return "".join(map(chr, ids))


class Tensor:
    def __init__(self, rows):
        self.rows = rows

    def to(self, device):
        return self

    def float(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self.rows


class Processor:
    def __init__(self):
        self.tokenizer = Tokens()

    def __call__(self, *, text, padding, truncation, max_length, return_tensors):
        assert (padding, truncation, return_tensors) == ("max_length", True, "pt")
        return {"data": Tensor(text)}


def _encoder(entries=8, width=1, *, device="cpu"):
    enc = SigLIP2Encoder(
        device=device,
        text_max_length=8,
        text_chunk_overlap=2,
        text_max_chunks=3,
        vbs_query_cache_entries=entries,
        vbs_query_batch_size=width,
    )
    enc._torch = SimpleNamespace(
        inference_mode=nullcontext, cuda=SimpleNamespace(empty_cache=Mock())
    )
    enc._processor = Processor()

    def infer(data):
        return Tensor(
            np.array([[sum(map(ord, t)), len(t), 1] for t in data.rows], dtype=np.float32)
        )

    enc._model = SimpleNamespace(get_text_features=Mock(side_effect=infer))
    return enc


@pytest.mark.parametrize(
    ("key", "bad"),
    [
        ("vbs_query_batch_size", 0),
        ("vbs_query_batch_size", 33),
        ("vbs_query_batch_size", True),
        ("vbs_query_cache_entries", -1),
        ("vbs_query_cache_entries", 513),
        ("vbs_query_cache_entries", 1.5),
    ],
)
def test_validate_limits_without_loading_a_model(key, bad):
    assert not SigLIP2Encoder().vbs_query_enabled
    with pytest.raises(ValueError, match=key):
        SigLIP2Encoder(**{key: bad})


def _same(actual, expected):
    for (matrix, diag), (old, old_diag) in zip(actual, expected, strict=True):
        assert diag == old_diag
        assert matrix.shape[0] == diag.chunk_count
        np.testing.assert_array_equal(matrix, old)
        np.testing.assert_allclose(np.linalg.norm(matrix, axis=1), 1, atol=1e-6)


@pytest.mark.parametrize("width", [1, 2, 4])
def test_order_chunks_truncation_diagnostics_and_defensive_copies(width):
    texts = ["café", "abcdefghijklmnopqrstuvwxyz", "café", "ABC xyz", "a"]
    ref = _encoder(entries=0)
    old = [ref.encode_text_with_diagnostics(t) for t in texts]
    enc = _encoder(width=width)
    actual = enc.encode_query_variants(texts)
    _same(actual, old)
    assert actual[1][1].query_truncated
    infer = enc._model.get_text_features
    count = infer.call_count
    if width > 1:
        assert max(len(c.kwargs["data"].rows) for c in infer.call_args_list) <= width
    else:
        assert count == len(set(texts))
    actual[0][0].fill(0)
    assert actual[2][0].any()
    _same(enc.encode_query_variants(texts), old)
    assert infer.call_count == count
    assert "café" not in repr(enc._query_cache)


def test_cuda_replay_is_query_only_and_dropped_on_unload(monkeypatch):
    enc = _encoder(device="cuda")
    enc.vbs_query_cuda_graph = True
    graph = Mock()
    graph.run.side_effect = lambda torch, forward, inputs: forward(**inputs)
    monkeypatch.setattr(siglip_encoder, "TextGraphReplay", lambda: graph)
    enc.encode_text("hello")
    graph.run.assert_not_called()
    _same(enc.encode_query_variants(["hello"]), [enc.encode_text_with_diagnostics("hello")])
    graph.run.assert_called_once()
    assert enc._text_graph is graph
    enc.unload()
    assert enc._text_graph is None
    assert not SigLIP2Encoder(vbs_query_cuda_graph=True, vbs_query_batch_size=2).vbs_query_cuda_graph


def test_group_identity_never_depends_on_partial_hits_or_previous_order():
    enc = _encoder(width=3)
    for values in [["a", "b", "c"], ["a", "b", "c"], ["c", "b", "a"], ["a", "b"]]:
        enc.encode_query_variants(values)
    assert [c.kwargs["data"].rows for c in enc._model.get_text_features.call_args_list] == [
        ["a", "b", "c"],
        ["c", "b", "a"],
        ["a", "b"],
    ]
    other = _encoder(width=3)
    other.encode_query_variants(["a", "b", "c"])
    assert other._model.get_text_features.call_count == 1


def test_lru_bytes_device_configuration_and_unload(monkeypatch):
    enc = _encoder(entries=2)
    infer = enc._model.get_text_features
    for t in ["a", "A", "a", "b", "A"]:
        enc.encode_query_variants([t])
    assert infer.call_count == 4
    assert enc._query_cache_bytes == 24
    enc.revision = "new-model"
    enc.encode_query_variants(["A"])
    enc.text_chunk_overlap = 1
    enc.encode_query_variants(["A"])
    enc.device = "cpu:0"
    enc.encode_query_variants(["A"])
    assert infer.call_count == 7
    enc.unload()
    assert not enc._query_cache and enc._query_cache_bytes == 0
    small = _encoder(entries=4)
    monkeypatch.setattr(siglip_encoder, "_QUERY_CACHE_BYTES", 12)
    small.encode_query_variants(["a", "b", "abcdefghijklmnopqrstuvwxyz"])
    assert small._query_cache_bytes == 12 and len(small._query_cache) == 1


def test_malformed_matrix_is_not_cached():
    enc = _encoder()
    enc._model.get_text_features.side_effect = lambda **kw: Tensor(np.ones((2, 3)))
    with pytest.raises(ValueError, match="token chunks"):
        enc.encode_query_variants(["single"])
    assert not enc._query_cache


def test_concurrent_cold_lookups_compute_once_without_sharing_arrays():
    enc = _encoder()
    with ThreadPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(lambda _: enc.encode_query_variants(["hello"])[0][0], range(12)))
    assert enc._model.get_text_features.call_count == 1
    rows[0].fill(0)
    assert all(m.any() for m in rows[1:])


def test_batch_oom_retries_scalar_without_caching_and_fatal_error_blocks_hits():
    enc = _encoder(width=2, device="cuda")
    infer = enc._model.get_text_features
    original = infer.side_effect

    def oom(data):
        if len(data.rows) > 1:
            raise RuntimeError("CUDA out of memory")
        return original(data)

    infer.side_effect = oom
    assert len(enc.encode_query_variants(["a", "b"])) == 2
    enc._torch.cuda.empty_cache.assert_called_once()
    assert not enc._query_cache
    infer.side_effect = original
    enc.encode_query_variants(["a", "b"])
    infer.side_effect = RuntimeError("CUDA error: illegal memory access")
    with pytest.raises(CUDAEncoderRestartRequired):
        enc.encode_query_variants(["c", "d"])
    with pytest.raises(CUDAEncoderRestartRequired):
        enc.encode_query_variants(["a", "b"])


@pytest.mark.parametrize("error", [ValueError("bad tokenizer"), RuntimeError("failed")])
def test_failures_are_not_hidden_or_cached(error):
    enc = _encoder(width=2)
    infer = enc._model.get_text_features
    infer.side_effect = error
    with pytest.raises(type(error)):
        enc.encode_query_variants(["a", "b"])
    assert not enc._query_cache and infer.call_count == 1


@pytest.mark.parametrize(
    ("batch_ids", "mode", "channel", "enabled"),
    [
        (["vbs-v3c"], "automatic", "visual", True),
        (["vbs-mvk1", "vbs-lhe"], "automatic", "visual", True),
        (["vbs-v3c"], "interactive", "visual", False),
        (["vbs-v3c"], "visual_only", "visual", False),
        (["vbs-v3c"], "automatic", "organizer_clip", False),
        (["other"], "automatic", "visual", False),
        ([], "automatic", "visual", False),
    ],
)
def test_query_only_path_preserves_other_workflows(batch_ids, mode, channel, enabled):
    enc = _encoder()
    store = SimpleNamespace(search=lambda *a, **kw: [])
    pipeline = TextualKISPipeline(dense_channels=[DenseChannel(channel, enc, store)])
    request = dict(original_text="blue ocean", batch_filters=batch_ids, mode=mode)
    pipeline.search(request)
    assert not pipeline.last_channel_errors
    count = enc._model.get_text_features.call_count
    assert count > 0
    pipeline.search(request)
    assert enc._model.get_text_features.call_count == count * (1 if enabled else 2)
    assert bool(enc._query_cache) == enabled


@pytest.mark.parametrize("policy", ["mean_vector", "weighted_rrf"])
@pytest.mark.parametrize("width", [1, 4])
def test_real_chunk_arithmetic_is_unchanged_before_vector_search(policy, width):
    text = "A person is sitting on the bridge. Another person is fishing."
    request = dict(original_text=text, batch_filters=["vbs-v3c"])

    def query(entries, size):
        enc = _encoder(entries=entries, width=size)
        scores = []

        def lookup(vector, **kwargs):
            scores.append(vector.copy())
            return []

        pipeline = TextualKISPipeline(
            clip_encoder=enc,
            vector_store=SimpleNamespace(search=lookup),
            semantic_view_fusion=policy,
        )
        for _ in range(2):
            pipeline.search(request)
            assert not pipeline.last_channel_errors
        status = dict(pipeline.last_channel_statuses["visual"])
        status.pop("latency_ms")
        return np.stack(scores), status, enc._model.get_text_features.call_count

    original, diag, count = query(0, 1)
    cached, other, actual = query(64, width)
    np.testing.assert_array_equal(original, cached)
    assert diag == other
    assert actual < count
    if policy == "mean_vector":
        assert len(cached) == 2
