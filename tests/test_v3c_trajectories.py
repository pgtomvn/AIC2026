"""V3C local trajectory pages must match the activated Qdrant receipts."""

import json
import sqlite3

import numpy as np
import pytest

from scripts.index_vectors import _mapping_fingerprint, vector_receipt_prefix
from src.retrieval.trake_snapshot import TRAKETrajectorySnapshotStore
from src.retrieval.trake_trajectory_cache import TRAKETrajectoryCache, TRAKETrajectoryCacheError

BATCH = "vbs-v3c"


def test_paged_scores_reuse_only_identical_queries_on_one_snapshot(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    from src.retrieval.v3c_trajectories import PagedVectors

    vectors = np.arange(24, dtype=np.float32).reshape(8, 3)
    pages = PagedVectors([vectors[:3], vectors[3:]])
    query = np.eye(3, dtype=np.float32)
    calls = []
    matmul = np.matmul

    def counted(q, block, **kwargs):
        calls.append(block.shape[1])
        return matmul(q, block, **kwargs)

    monkeypatch.setattr(np, "matmul", counted)
    with ThreadPoolExecutor(max_workers=3) as pool:
        first, *repeats = pool.map(pages.score_frames, [query.copy() for _ in range(3)])
    assert sorted(calls) == [3, 5]
    assert all(item is first for item in repeats) and not first.flags.writeable
    np.testing.assert_array_equal(first, query @ vectors.T)
    query[:] = query[::-1]
    np.testing.assert_array_equal(pages.score_frames(query), query @ vectors.T)
    np.testing.assert_array_equal(PagedVectors([-vectors]).score_frames(query), query @ -vectors.T)
    assert sorted(calls) == [3, 3, 5, 5, 8]
    monkeypatch.setattr(PagedVectors, "SCORE_BUDGET_BYTES", 12)
    assert pages.score_frames(query[:1]) is None
    assert sorted(calls) == [3, 3, 5, 5, 8]


def test_failed_page_does_not_publish_partial_scores(monkeypatch):
    from src.retrieval.v3c_trajectories import PagedVectors

    query = np.eye(2, dtype=np.float32)
    pages = PagedVectors([query, -query])
    matmul = np.matmul

    def interrupted(q, block, **kwargs):
        if block[0, 0] < 0:
            raise OSError("missing page")
        return matmul(q, block, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(np, "matmul", interrupted)
        with pytest.raises(OSError, match="missing page"):
            pages.score_frames(query)
    np.testing.assert_array_equal(pages.score_frames(query), np.hstack((query, -query)))


def test_v3c_trajectory_shards_are_exact_reusable_and_receipt_bound(tmp_path):
    from src.retrieval.v3c_trajectories import V3CSource

    db = tmp_path / "jobs.db"
    options = {"url": "http://localhost:6333", "collections": {"native_frames": "n_{batch}"}}
    prefix = vector_receipt_prefix(options, BATCH)
    jobs = sqlite3.connect(db)
    jobs.executescript("""
        CREATE TABLE videos(batch_id,video_id,active);
        CREATE TABLE stages(batch_id,video_id,state,stage_name,fingerprint);
    """)
    folder = tmp_path / "enc"
    folder.mkdir()
    for video in ("00001", "00139", "00280"):
        points = [
            dict(
                video_id=video, batch_id=BATCH, source_frame_idx=i, timestamp_ms=10 * i, shot_id="s"
            )
            for i in [1, 2]
        ]
        mapping = dict(batch_id=BATCH, video_id=video, model_fingerprint="enc", frames=points)
        matrix = np.array([[3, 4], [0, 1]], dtype=np.float16)
        np.save(folder / (video + ".npy"), matrix)
        (folder / (video + ".json")).write_text(json.dumps(mapping))
        receipt = _mapping_fingerprint(mapping, matrix, "n_vbs-v3c", prefix)
        jobs.execute("INSERT INTO videos VALUES (?,?,1)", (BATCH, video))
        jobs.execute(
            "INSERT INTO stages VALUES (?,?,'completed','qdrant_vectors',?)",
            (BATCH, video, receipt),
        )
    jobs.commit()

    class Store:
        vector_size = 2
        points = 6

        def count(self, filters):
            return self.points

    store = Store()
    source = V3CSource(db, folder, "n_vbs-v3c", prefix)
    snapshots = TRAKETrajectorySnapshotStore(
        tmp_path / "snap", channel="visual", vector_size=2, cache_version="test"
    )
    cache = TRAKETrajectoryCache(store, snapshot_store=snapshots, v3c_source=source)
    assert cache.warm(BATCH)["source"] == "local_embeddings"
    entry = cache.require(BATCH)
    assert entry.frame_count == 6
    np.testing.assert_allclose(entry.vectors[1:5], [[0, 1], [0.6, 0.8], [0, 1], [0.6, 0.8]])
    assert entry.video("00139").timestamps_ms.tolist() == [10, 20]
    assert not entry.video("00001").vectors.flags.writeable
    cache.invalidate()
    np.save(folder / "00280.npy", matrix[::-1])
    assert cache.warm(BATCH)["source"] == "disk"
    cache.invalidate()
    store.points = 7
    with pytest.raises(TRAKETrajectoryCacheError):
        cache.warm(BATCH)
    store.points = 6
    jobs.execute("UPDATE stages SET fingerprint=fingerprint||'bad' WHERE video_id='00280'")
    jobs.commit()
    jobs.close()
    with pytest.raises(TRAKETrajectoryCacheError):
        cache.warm(BATCH)
    assert cache.batch(BATCH) is None
