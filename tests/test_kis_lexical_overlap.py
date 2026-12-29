"""Offline checks for overlapping VBS lexical reads with dense retrieval."""

from threading import Event, get_ident
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from src.retrieval.textual_kis import DenseChannel, LexicalChannel, TextualKISPipeline
from src.search_timing import search_clock


def _pipeline(*channels, search=lambda *args, **kwargs: [], **options):
    encoder = SimpleNamespace(encode_text=lambda text: np.array([1.0, 0.0]))
    dense = DenseChannel("visual", encoder, SimpleNamespace(search=search))
    return TextualKISPipeline(dense_channels=(dense,), lexical_channels=channels, **options)


def _collect(pipeline, **fields):
    request = {
        "original_text": "a small blue car",
        "batch_filters": ("vbs-v3c",),
        **fields,
    }
    return pipeline._collect_rankings(pipeline._plan(request), request)


def test_vbs_lexical_reads_overlap_dense_but_resolution_and_state_stay_local():
    caller = get_ident()
    dense_started, lexical_started = Event(), Event()
    calls, resolutions = [], []
    frame = {
        "batch_id": "vbs-v3c",
        "video_id": "video",
        "source_frame_idx": 30,
        "timestamp_ms": 1000,
    }

    def dense_search(vector, **kwargs):
        assert get_ident() == caller
        dense_started.set()
        assert lexical_started.wait(3)
        return [{"score": 0.9, "payload": frame}]

    def available(filters):
        calls.append(("available", get_ident(), filters))
        assert dense_started.wait(3)
        return True

    def search_many(queries, *, top_k, filters):
        calls.append(("search", get_ident(), filters))
        lexical_started.set()
        assert top_k == 19
        assert queries[-1] == ('"BLUE CAR"', None)
        hit = {"score": 0.8, "payload": {**frame, "kind": "ocr", "text": "BLUE CAR"}}
        return [[hit] for _ in queries]

    def resolve(row):
        resolutions.append(get_ident())
        return row

    store = SimpleNamespace(is_available=available, search_many=search_many)
    pipeline = _pipeline(
        LexicalChannel("ocr", store, depth=19),
        search=dense_search,
        frame_resolver=resolve,
    )
    with search_clock() as timings:
        rankings = _collect(
            pipeline,
            original_text='A sign saying "BLUE CAR"',
            batch_filters=("vbs-v3c", "vbs-mvk1"),
        )
    assert not pipeline.last_channel_errors
    assert [rank.name for rank in rankings] == ["visual", "ocr"]
    assert rankings[1].results
    worker = calls[0][1]
    assert worker != caller
    scope = "batch_id = 'vbs-v3c' OR batch_id = 'vbs-mvk1'"
    assert calls == [("available", worker, scope), ("search", worker, scope)]
    assert set(resolutions) == {caller}
    assert pipeline._execution_state.entity_lexical_ready
    assert timings["lexical"] > 0
    assert timings["qdrant"] > 0


def test_vietnamese_retry_waits_for_serial_reads_and_runs_on_request_thread():
    calls = []

    def search(text, *, locales, filters, **kwargs):
        calls.append((get_ident(), text, locales, filters))
        return []

    def unavailable(filters):
        calls.append((get_ident(), "metadata", None, filters))
        return False

    pipeline = _pipeline(
        LexicalChannel("ocr", SimpleNamespace(search=search)),
        LexicalChannel("metadata", SimpleNamespace(is_available=unavailable)),
    )
    _collect(pipeline, original_text="người đàn ông", query_language="vi")
    assert not pipeline.last_channel_errors
    worker = calls[0][0]
    assert worker != get_ident()
    scope = "batch_id = 'vbs-v3c'"
    assert calls == [
        (worker, "người đàn ông", ("vie",), scope),
        (worker, "metadata", None, scope),
        (get_ident(), "nguoi dan ong", ("vie",), scope),
    ]


@pytest.mark.parametrize("failure", ["unavailable", "probe", "search"])
def test_availability_and_search_errors_preserve_request_diagnostics(failure):
    store = Mock()
    store.is_available.return_value = failure != "unavailable"
    if failure == "probe":
        store.is_available.side_effect = TimeoutError("probe")
    store.search_many.side_effect = TimeoutError("search")
    skipped = Mock()
    pipeline = _pipeline(
        LexicalChannel("ocr", store),
        LexicalChannel("objects", skipped),
        LexicalChannel("asr", skipped),
        asr_enabled=True,
    )
    _collect(pipeline)
    assert pipeline._execution_state.entity_lexical_ready == (failure == "search")
    assert not skipped.mock_calls
    assert store.search_many.call_count == int(failure == "search")
    if failure == "unavailable":
        assert not pipeline.last_channel_errors
        assert pipeline.last_channel_statuses["ocr"]["reason_code"] == "no_compatible_documents"
    else:
        assert pipeline.last_channel_errors == {"ocr": failure}
        assert pipeline.last_channel_statuses["ocr"] == pipeline._failure_status(
            TimeoutError(failure)
        )


@pytest.mark.parametrize(
    ("fields", "expected"),
    [
        ({"mode": "visual_only"}, []),
        ({"image_only": True}, []),
        ({"mode": "asr_only"}, ["asr"]),
        ({"batch_filters": ("aic25-b1-reference",)}, ["ocr"]),
        ({"batch_filters": ("vbs-v3c", "aic25-b1-reference")}, ["ocr"]),
    ],
)
def test_other_modes_and_scopes_keep_serial_routing(fields, expected):
    calls = []

    def channel(name):
        def available(filters):
            calls.append((name, get_ident()))
            return False

        return LexicalChannel(name, SimpleNamespace(is_available=available))

    pipeline = _pipeline(channel("ocr"), channel("asr"), asr_enabled=True)
    _collect(pipeline, **fields)
    assert calls == [(name, get_ident()) for name in expected]
