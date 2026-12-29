"""Offline parity, order and isolation tests for bounded VBS collection reads."""

from __future__ import annotations

from threading import Event, Lock, current_thread
from types import SimpleNamespace

import numpy as np
import pytest
from qdrant_client import models

from src.indexing.vector_store import BatchVectorStore

ENV = "AIC_VBS_QDRANT_WORKERS"
BATCHES = ["vbs-v3c", "vbs-mvk1", "vbs-mvk2", "vbs-lhe"]
FILTERS = {"batch_id": BATCHES}
NAMES = [f"frames_{b}" for b in BATCHES]
VEC = np.array([0.8, 0.6])


@pytest.fixture(autouse=True)
def clear_flags(monkeypatch):
    monkeypatch.delenv(ENV, raising=False)
    monkeypatch.delenv("AIC_VBS_QDRANT_LIST", raising=False)


class Reader:
    def __init__(self):
        self.names = NAMES.copy()
        self.aliases = set()
        self.listings = 0
        self.probes = []
        self.reads = []
        self.params = {}
        self.threads = []
        self.lock = Lock()
        self.active = 0
        self.peak = 0
        self.release = None
        self.failure = None

    def get_collections(self):
        self.listings += 1
        return SimpleNamespace(collections=[SimpleNamespace(name=v) for v in reversed(self.names)])

    def collection_exists(self, *, collection_name):
        self.probes.append(collection_name)
        return collection_name in self.names or collection_name in self.aliases

    def query_points(self, **kwargs):
        name = kwargs["collection_name"]
        with self.lock:
            self.threads.append(current_thread().name)
            self.active += 1
            self.peak = max(self.peak, self.active)
        try:
            if self.release is not None and name == NAMES[0]:
                assert self.release.wait(4), "second collection was never scheduled"
            if self.failure == name:
                raise RuntimeError("simulated read failure")
            with self.lock:
                self.reads.append(name)
                self.params[name] = kwargs.get("search_params")
                if self.release is not None and name == NAMES[1]:
                    self.release.set()
            # Deliberately identical scores and IDs across all four collections.
            item = SimpleNamespace(id="tie", score=0.75, payload={"source": name})
            return SimpleNamespace(points=[item])
        finally:
            with self.lock:
                self.active -= 1

    def query_points_groups(self, **kwargs):
        return SimpleNamespace(
            groups=[SimpleNamespace(id="tie", hits=self.query_points(**kwargs).points)]
        )


def store(client, *, scope=True, url="http://127.0.0.1:6343"):
    router = BatchVectorStore(
        url=url, collection_template="frames_{batch}", vector_size=2, vbs_scope=scope
    )
    router._client = client
    return router


@pytest.mark.parametrize("workers", ["1", "2"])
def test_exact_search_uses_original_vectors_for_all_batches_once(monkeypatch, workers):
    monkeypatch.setenv(ENV, workers)
    client = Reader()
    router = store(client)
    router.vbs_search = {"rescore": False, "hnsw_ef": 64}
    hits = router.search(VEC, top_k=2, filters=FILTERS, exact=True)
    assert [hit["payload"]["source"] for hit in hits] == NAMES[:2]
    assert sorted(client.reads) == sorted(NAMES)
    assert client.params == dict.fromkeys(
        NAMES, models.SearchParams(exact=True, quantization=models.QuantizationSearchParams(ignore=True))
    )
    client.params.clear()
    assert router.search(VEC, top_k=2, filters=FILTERS) == hits
    assert client.params == dict.fromkeys(
        NAMES, models.SearchParams(hnsw_ef=64, quantization=models.QuantizationSearchParams(rescore=False))
    )


@pytest.mark.parametrize("grouped", [False, True])
def test_parallel_vbs_queries_apply_parameters_to_every_collection(monkeypatch, grouped):
    monkeypatch.setenv(ENV, "2")
    router = BatchVectorStore(
        url="http://127.0.0.1:6343", collection_template="frames_{batch}", vector_size=2,
        vbs_scope=True, vbs_search={"rescore": False, "hnsw_ef": 64},
    )
    client = Reader()
    router._client = client
    if grouped:
        router.search_grouped(VEC, filters=FILTERS)
    else:
        router.search(VEC, filters=FILTERS)
    expected = models.SearchParams(
        hnsw_ef=64, quantization=models.QuantizationSearchParams(rescore=False)
    )
    assert client.params == dict.fromkeys(NAMES, expected)


@pytest.mark.parametrize("grouped", [False, True])
def test_parallel_ties_truncate_in_input_order_after_out_of_order_reads(monkeypatch, grouped):
    def run(client):
        router = store(client)
        if grouped:
            return router.search_grouped(VEC, top_k_groups=3, filters=FILTERS)
        return router.search(VEC, top_k=3, filters=FILTERS)

    monkeypatch.delenv(ENV, raising=False)
    before = Reader()
    serial = run(before)
    assert before.probes == before.reads == NAMES and before.listings == 0
    monkeypatch.setenv(ENV, "2")
    after = Reader()
    after.release = Event()
    assert run(after) == serial and len(serial) == 3
    assert after.peak == 2 and after.active == 0 and after.reads[0] == NAMES[1]
    assert after.listings == 1 and not after.probes and sorted(after.reads) == sorted(NAMES)


def test_positive_snapshot_has_no_cross_call_cache_and_accepts_aliases(monkeypatch):
    monkeypatch.setenv(ENV, "2")
    client = Reader()
    client.names = [NAMES[0], "other"]
    client.aliases = {NAMES[1]}
    router = store(client)
    result = router.search(VEC, filters=FILTERS)
    assert [v["payload"]["source"] for v in result] == NAMES[:2]
    assert client.probes == NAMES[1:]
    client.names = [NAMES[3]]
    client.aliases.clear()
    assert [v["payload"]["source"] for v in router.search(VEC, filters=FILTERS)] == [NAMES[3]]
    client.names.clear()
    assert router.search(VEC, filters=FILTERS) == []
    assert client.listings == 3


@pytest.mark.parametrize("workers", ["", "1", "0", "3", "true", "-2"])
def test_only_explicit_two_workers_activates_new_path(monkeypatch, workers):
    monkeypatch.setenv(ENV, workers)
    client = Reader()
    store(client).search(VEC, filters=FILTERS)
    assert client.listings == 0 and client.probes == NAMES and client.reads == NAMES


def test_one_collection_remote_and_unscoped_adapters_keep_old_paths(monkeypatch):
    monkeypatch.setenv(ENV, "2")
    client = Reader()
    store(client).search(VEC, filters={"batch_id": [BATCHES[0]] * 2})
    store(client, url="http://qdrant.internal:6343").search(VEC, filters=FILTERS)
    store(client, scope=None).search(VEC, filters=FILTERS)
    assert client.listings == 0 and client.probes == NAMES[:1] + NAMES * 2
    assert all(thread == current_thread().name for thread in client.threads)


def test_no_partial_result_when_a_read_fails(monkeypatch):
    monkeypatch.setenv(ENV, "2")
    client = Reader()
    client.failure = NAMES[1]
    with pytest.raises(RuntimeError, match="simulated read failure"):
        store(client).search(VEC, filters=FILTERS)
    assert client.active == 0


def test_unimplemented_listing_falls_back_to_individual_checks(monkeypatch):
    monkeypatch.setenv(ENV, "2")
    client = Reader()

    def unsupported():
        raise NotImplementedError

    monkeypatch.setattr(client, "get_collections", unsupported)
    client.names = [NAMES[0]]
    assert len(store(client).search(VEC, filters=FILTERS)) == 1
    assert client.probes == NAMES and client.reads == NAMES[:1]


def test_listing_only_reduces_probes_without_worker_threads(monkeypatch):
    monkeypatch.setenv("AIC_VBS_QDRANT_LIST", "1")
    client = Reader()
    router = store(client)
    assert len(router.search(VEC, filters=FILTERS)) == 4
    assert len(router.search_grouped(VEC, filters=FILTERS)) == 4
    assert client.listings == 2 and not client.probes
    assert client.reads == NAMES * 2 and client.peak == 1
    assert all(t == current_thread().name for t in client.threads)


@pytest.mark.parametrize("flag,value", [(ENV, "2"), ("AIC_VBS_QDRANT_LIST", "1")])
def test_failed_listing_does_not_yield_partial_hits(monkeypatch, flag, value):
    monkeypatch.setenv(flag, value)
    client = Reader()

    def fail():
        raise RuntimeError("list denied")

    monkeypatch.setattr(client, "get_collections", fail)
    with pytest.raises(RuntimeError, match="list denied"):
        store(client).search(VEC, filters=FILTERS)
    assert not client.probes and not client.reads
