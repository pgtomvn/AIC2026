"""Offline regression checks for bounded VBS imports and point-level recovery."""

from types import SimpleNamespace as NS
from zipfile import ZipFile

import numpy as np
import pytest

from scripts import build_embeddings, build_vbs_graph, import_vbs, index_vectors
from src.indexing.vector_store import VectorStore
from src.ingest.vbs_state import vbs_embedding_root
from src.retrieval.video_evidence import available_vectors
from tests.test_vbs_importer import _create_vbs_fixture, _state
from tests.test_vbs_timeline import _fixture

BATCH = "vbs-v3c"


@pytest.mark.parametrize(
    "opts",
    [
        [],
        ["--limit", "0"],
        ["--skip-keyframes", "--index-qdrant"],
        ["--skip-keyframes", "--import-asr"],
        ["--skip-keyframes", "--import-asr", "--asr-scope", "all", "--embed"],
        ["--limit", "1", "--skip-keyframes", "--embed"],
    ],
)
def test_unbounded_import_rejected_before_opening_stores(opts, monkeypatch):
    monkeypatch.setattr(import_vbs, "load_config", lambda: pytest.fail("opened storage"))
    with pytest.raises(SystemExit) as exc:
        import_vbs.run_import(["--dataset", "v3c", *opts])
    assert exc.value.code == 2


@pytest.fixture
def setup_import(tmp_path, monkeypatch):
    root = _create_vbs_fixture(tmp_path)
    repo, ledger = _state(tmp_path)
    cfg = {
        "data": {
            "artifact_db": str(repo.path),
            "catalog_db": str(ledger.path),
            "embeddings": str(tmp_path / "vectors"),
        },
        "models": {"visual": {"embedding_dim": 3}},
        "services": {
            "qdrant": {
                "url": "http://127.0.0.1:6343",
                "distance": "Cosine",
                "collections": {"native_frames": "native_{batch}"},
                "batch_storage": {
                    "vbs-*": {"on_disk": True, "hnsw_on_disk": True, "scalar_quantization": "int8"}
                },
            }
        },
    }
    monkeypatch.setattr(build_embeddings, "_emit_log", lambda *_: None)
    encoder = NS(fingerprint="cpu", encode_images=lambda inputs: np.ones((len(inputs), 3)))

    def run(*args):
        return import_vbs.run_import(
            [
                "--dataset",
                "v3c",
                "--data-root",
                str(root),
                "--v3c-metadata-root",
                str(tmp_path / "v3c_meta"),
                "--embed-workers",
                "0",
                *args,
            ],
            config=cfg,
            encoder=encoder,
        )

    return NS(
        run=run,
        repo=repo,
        ledger=ledger,
        cfg=cfg,
        encoder=encoder,
        root=root,
        vectors=tmp_path / "vectors" / BATCH / "cpu",
    )


def test_full_and_explicit_transcript_scope_remain_available(setup_import):
    f = setup_import
    for part in ("V3C1", "V3C2"):
        with ZipFile(f.root / "whisper_transcripts" / f"{part}.zip", "x"):
            pass
    assert f.run("--full")["keyframes"]["imported_frames"] == 3
    assert (
        f.run("--skip-keyframes", "--import-asr", "--asr-scope", "all")["asr"]["failed_count"] == 0
    )
    assert f.repo.count_text_segments(BATCH, kind="asr") == 5


def test_limit_retries_failed_and_corrupted_embedding_then_advances(setup_import):
    f = setup_import
    args = ("--limit", "1", "--embed")
    original = f.encoder.encode_images

    def fail(_):
        raise OSError("interrupted encoding")

    f.encoder.encode_images = fail
    assert set(f.run(*args)["embeddings"]["failed_videos"]) == {"17236"}
    assert f.repo.video_frame_counts(BATCH) == {"17236": 2}
    f.encoder.encode_images = original
    result = f.run(*args)
    assert result["keyframes"]["imported_frames"] == 0
    assert result["embeddings"]["encoded_frames"] == 2
    mat = f.vectors / "17236.npy"
    assert np.isfinite(np.load(mat)).all()
    np.save(mat, np.full((2, 3), np.nan, dtype=np.float16))
    assert f.run(*args)["embeddings"]["encoded_frames"] == 2
    assert np.isfinite(np.load(mat)).all()
    assert f.run(*args)["embeddings"]["encoded_frames"] == 1
    assert "embeddings" not in f.run(*args)
    f.encoder.fingerprint = "next"
    assert f.run(*args)["embeddings"]["encoded_frames"] == 2


def test_probe_batches_uuids_without_payload_and_rejects_unknown_ids():
    store = VectorStore()
    called = []

    def retrieve(*, collection_name, ids, with_payload, with_vectors):
        assert collection_name == store.collection_name
        assert with_payload is with_vectors is False
        called.append(len(ids))
        return [NS(id=i) for i in reversed(ids) if i != store._point_id("lost")]

    store._client = NS(retrieve=retrieve)
    assert store.missing_points(["a", "b", "lost"], batch_size=2) == {"lost"}
    assert called == [2, 1]
    assert store.has_points(["a", "b"]) and not store.has_points(["lost"])
    for ids in ([], ["a", "a"], [""]):
        with pytest.raises(ValueError):
            store.has_points(ids)
    store._client.retrieve = lambda **_: [{"id": "foreign"}]
    with pytest.raises(ValueError, match="Unexpected"):
        store.has_points(["a"])


def test_restore_after_one_video_then_after_partial_write(setup_import, monkeypatch):
    f = setup_import
    points = set()
    writes = []

    def write(ids, matrix, frames):
        writes.append(frames[0]["video_id"])
        points.update(ids)

    store = NS(
        collection_name="native_vbs-v3c",
        create_collection=lambda **kw: None,
        count=lambda: len(points),
        is_available=lambda: bool(points),
        has_points=lambda ids: points.issuperset(ids),
        upsert=write,
    )
    monkeypatch.setattr(index_vectors, "VectorStore", lambda **kw: store)
    assert f.run("--full", "--embed", "--index-qdrant")["qdrant"]["indexed"] == 3
    assert f.ledger.is_batch_active(BATCH)
    points.clear()
    args = ("--limit", "1", "--index-qdrant")
    assert f.run(*args)["qdrant"]["indexed"] == 2
    assert not f.ledger.is_batch_active(BATCH)
    assert f.run(*args)["qdrant"]["indexed"] == 1
    assert f.ledger.is_batch_active(BATCH)
    assert "qdrant" not in f.run(*args)
    assert writes == ["17236", "17237", "17236", "17237"]
    points.remove(next(i for i in points if ":17236:" in i))

    def interrupt(*args):
        raise RuntimeError("offline interruption")

    store.upsert = interrupt
    with pytest.raises(RuntimeError, match="offline interruption"):
        f.run(*args)
    assert not f.ledger.is_batch_active(BATCH)
    store.upsert = write
    assert f.run(*args)["qdrant"]["indexed"] == 2
    assert f.ledger.is_batch_active(BATCH)
    f.ledger.deactivate_video(BATCH, "17236", "interrupted after durable write")
    assert f.run(*args)["qdrant"]["skipped_videos"] == 1
    assert f.ledger.is_batch_active(BATCH)
    assert f.run("--videos", "17236", "--index-qdrant")["qdrant"]["skipped_videos"] == 1
    assert len(points) == 3 and len(writes) == 5
    path = f.vectors / "17237.npy"
    matrix = np.load(path)
    matrix[0, 1] = 0
    np.save(path, matrix)
    assert f.run(*args)["qdrant"]["indexed"] == 1
    assert writes[-1] == "17237"
    matrix[0, 1] = np.nan
    np.save(path, matrix)
    with pytest.raises(ValueError, match="matrix/mapping"):
        f.run(*args)
    assert f.run(*args, "--embed")["embeddings"]["encoded_frames"] == 1


def test_external_embeddings_shared_by_graph_and_scene_ranking(tmp_path, monkeypatch):
    f = _fixture(tmp_path, monkeypatch)
    media = tmp_path / "elsewhere"
    media.mkdir()
    assert (
        vbs_embedding_root({"data": {"embeddings": "data/embeddings"}}, media)
        == media / "embeddings"
    )
    cfg = {"data": {"embeddings": str(tmp_path / "embeddings"), "vbs_data_root": str(media)}}
    ctx = NS(
        config=cfg, pipeline=NS(dense_channels=[NS(name="visual", encoder=NS(fingerprint="fixed"))])
    )
    assert available_vectors(ctx, "vbs-lhe", "LHE01").manifest == f.path
    result = build_vbs_graph.build(
        "lhe", media, ["LHE01"], database=f.db, graph_root=f.root, config=cfg
    )
    assert result["frames"] == 9
