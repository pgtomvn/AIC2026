"""A VBS availability check needs one matching point, never an unfiltered estimate."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from src.indexing.vector_store import BatchVectorStore, VectorStore


def _store(client, vbs=True) -> BatchVectorStore:
    store = BatchVectorStore(
        url="http://127.0.0.1:6343",
        collection_template="frames_{batch}",
        vector_size=768,
        vbs_scope=vbs,
    )
    store._client = client
    return store


def test_vbs_gate_probes_only_until_first_matching_filtered_point():
    client = Mock()
    client.collection_exists.side_effect = [False, True, True]
    client.scroll.side_effect = [([], None), ([object()], None)]
    filters = {
        "batch_id": ["vbs-v3c", "vbs-mvk1", "vbs-mvk2", "vbs-lhe"],
        "timestamp_ms": {"lt": 42},
    }
    assert _store(client).is_available(filters)
    assert client.scroll.call_count == 2
    for call, batch in zip(client.scroll.call_args_list, ["vbs-mvk1", "vbs-mvk2"], strict=True):
        assert call.kwargs == {
            "collection_name": f"frames_{batch}",
            "scroll_filter": VectorStore._build_filter(filters),
            "limit": 1,
            "with_payload": False,
            "with_vectors": False,
        }
    client.count.assert_not_called()


def test_vbs_gate_does_not_cache_absence_or_swallow_failure():
    client = Mock()
    client.scroll.side_effect = [([], None), ([object()], None), TimeoutError("offline")]
    store = _store(client)
    filters = {"batch_id": "vbs-v3c"}
    assert not store.is_available(filters)
    assert store.is_available(filters)
    with pytest.raises(TimeoutError):
        store.is_available(filters)


def test_inventory_legacy_and_non_vbs_still_use_exact_counts():
    count = Mock(return_value={"count": 7})
    client = SimpleNamespace(collection_exists=lambda **kw: True, count=count)
    store = _store(client)
    assert store.is_available({"batch_id": "vbs-mvk1"})
    client.scroll = Mock()
    assert store.count({"batch_id": ["vbs-mvk1", "vbs-v3c"]}) == 14
    assert _store(client, False).is_available({"batch_id": "aic26-b1"})
    assert count.call_count == 4
    assert all(call.kwargs["exact"] for call in count.call_args_list)
    client.scroll.assert_not_called()
