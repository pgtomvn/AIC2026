"""Index canonical per-video embedding matrices into Qdrant."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if not __package__:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.indexing.vector_receipt import mapping_fingerprint as _mapping_fingerprint
from src.indexing.vector_receipt import vector_receipt_prefix
from src.indexing.vector_store import (
    VectorStore,
    batch_collection_name,
    qdrant_collection_storage_options,
    qdrant_for_batch,
)
from src.ingest.ledger import ArtifactSpec, JobLedger, StageState
from src.ingest.vbs_state import vbs_state_config
from src.utils.io_helpers import load_config


def _project_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def vbs_vector_probe(config: dict[str, Any], batch_id: str) -> VectorStore:
    """Read the same native collection as the VBS writer, without creating it."""
    q = qdrant_for_batch(config["services"]["qdrant"], batch_id)
    return VectorStore(
        url=q["url"], api_key=q.get("api_key"),
        collection_name=batch_collection_name(q["collections"]["native_frames"], batch_id),
        vector_size=int(config["models"]["visual"]["embedding_dim"]),
        timeout_seconds=q.get("timeout_seconds") or 120,
    )


def _matches_legacy_points(
    store: VectorStore, ids: list[str], frames: list[dict[str, Any]], matrix: np.ndarray
) -> bool:
    """Verify the first pilot's weak receipts once, without rewriting correct points."""
    points = store.retrieve_points_with_vectors([store._point_id(item) for item in ids])
    if len(points) != len(ids):
        return False
    for point, external_id, frame in zip(points, ids, frames, strict=True):
        if point["id"] != external_id or any(
            point["payload"].get(k) != value for k, value in frame.items()
        ):
            return False
    expected = matrix.astype(np.float32)
    norms = np.linalg.norm(expected, axis=1, keepdims=True)
    expected /= np.where(norms > 0, norms, 1)
    return bool(np.allclose([p["vector"] for p in points], expected, atol=1e-6))


def index_embeddings_directory(
    *,
    embeddings_dir: Path,
    collection: str = "native_frames",
    batch_id: str | None = None,
    recreate: bool = False,
    skip_indexed: bool = False,
    force: bool = False,
    video_ids: set[str] | None = None,
    on_disk: bool | None = None,
    hnsw_on_disk: bool | None = None,
    scalar_quantization: str | None = None,
    config: dict[str, Any] | None = None,
    store: VectorStore | None = None,
) -> dict[str, Any]:
    """Index per-video .npy/.json matrices into Qdrant, optionally skipping already-indexed videos."""

    cfg = vbs_state_config(config or load_config(), batch_id)
    qdrant = qdrant_for_batch(cfg["services"]["qdrant"], batch_id)
    dimension = (
        cfg["models"]["visual"]["embedding_dim"]
        if collection == "native_frames"
        else cfg["models"]["organizer_clip"]["embedding_dim"]
    )
    configured_name = qdrant["collections"][collection]
    if collection == "native_frames":
        if not batch_id:
            raise ValueError("--batch-id is required for --collection native_frames")
        collection_name = batch_collection_name(configured_name, batch_id)
    else:
        collection_name = configured_name

    vbs = bool(batch_id and batch_id.startswith("vbs-"))
    if vbs and collection != "native_frames":
        raise ValueError("VBS vectors require their own native_frames collection")
    receipt_prefix = vector_receipt_prefix(cfg["services"]["qdrant"], batch_id)
    ledger: JobLedger | None = None
    if batch_id:
        ledger = JobLedger(_project_path(cfg["data"]["catalog_db"]))
        ledger.initialize()
        if skip_indexed:
            ledger.register_batch(batch_id, "vbs2027" if batch_id.startswith("vbs-") else "aic2026")
        else:
            ledger.retrieval_generation(batch_id)

    storage_opts = qdrant_collection_storage_options(qdrant, batch_id)
    if on_disk is not None:
        storage_opts["on_disk"] = bool(on_disk)
    if hnsw_on_disk is not None:
        storage_opts["hnsw_on_disk"] = hnsw_on_disk
    if scalar_quantization is not None:
        storage_opts["scalar_quantization"] = (
            None if scalar_quantization.casefold() in {"", "none", "off"} else scalar_quantization
        )

    if vbs and not (
        storage_opts.get("on_disk") and isinstance(storage_opts.get("hnsw_on_disk"), bool)
        and storage_opts.get("scalar_quantization") == "int8"
        and storage_opts.get("quantization_always_ram", True)
    ):
        raise ValueError("VBS requires on-disk vectors, explicit hnsw_on_disk and int8 always_ram")

    active_store = store or VectorStore(
        url=qdrant["url"],
        api_key=qdrant.get("api_key"),
        collection_name=collection_name,
        vector_size=int(dimension),
        distance=qdrant["distance"],
        prefer_grpc=bool(qdrant.get("prefer_grpc", False)),
        timeout_seconds=qdrant.get("timeout_seconds"),
        grpc_port=(int(qdrant["grpc_port"]) if qdrant.get("grpc_port") is not None else None),
        **storage_opts,
    )

    if video_ids is None:
        matrix_paths = sorted(Path(embeddings_dir).glob("*.npy"))
    else:
        # Avoid walking the entire corpus on every small append.
        if any(not v or v in {".", ".."} or any(c in v for c in "/\\:") for v in video_ids):
            raise ValueError("unsafe embedding ID")
        matrix_paths = [Path(embeddings_dir) / f"{vid}.npy" for vid in sorted(video_ids)]
        matrix_paths = [p for p in matrix_paths if p.is_file()]
    if not matrix_paths:
        raise ValueError("no .npy matrices were found")

    if video_ids is not None and video_ids.difference(p.stem for p in matrix_paths):
        raise ValueError("missing requested embeddings; run --embed before indexing")
    active_store.create_collection(recreate=recreate)
    empty = skip_indexed and active_store.count() == 0
    if empty and vbs and ledger is not None and batch_id:
        ledger.suspend_missing_vectors(
            batch_id,
            (row["video_id"] for row in ledger.stage_records(batch_id, "qdrant_vectors")
             if row["fingerprint"].startswith(receipt_prefix)),
        )
    total_indexed = 0
    skipped_videos = 0
    indexed_videos = 0
    for matrix_path in matrix_paths:
        mapping_path = matrix_path.with_suffix(".json")
        if not mapping_path.is_file():
            raise FileNotFoundError(f"missing mapping for {matrix_path.name}")
        mapping = json.loads(mapping_path.read_text(encoding="utf-8-sig"))
        frames = mapping.get("frames", [])
        if batch_id and any(frame.get("batch_id") != batch_id for frame in frames):
            raise ValueError(f"mapping batch does not match --batch-id for {matrix_path.name}")
        video_id = str(mapping.get("video_id") or matrix_path.stem)
        if not frames or (vbs and (
            video_id != matrix_path.stem or mapping.get("batch_id") != batch_id
            or any(frame.get("video_id") != video_id for frame in frames)
        )):
            raise ValueError(f"invalid video mapping for {matrix_path.name}")
        matrix = np.load(matrix_path, allow_pickle=False)
        if matrix.shape != (len(frames), int(dimension)) or (
            vbs and (matrix.dtype != np.float16 or not np.isfinite(matrix).all())
        ):
            raise ValueError(f"matrix/mapping mismatch for {matrix_path.name}")
        ids = [
            f"{frame['batch_id']}:{frame['video_id']}:{frame['source_frame_idx']}"
            for frame in frames
        ]
        vector_fp = _mapping_fingerprint(mapping, matrix, collection_name, receipt_prefix)
        record = skip_indexed and ledger is not None and batch_id is not None
        matched = False
        if record:
            previous = ledger.get_stage(batch_id, video_id, "qdrant_vectors")
            if previous is None:
                ledger.register_video(batch_id, video_id, f"reference://{batch_id}/{video_id}")
            elif not (force or recreate or empty) and previous["state"] == StageState.COMPLETED:
                matched = previous["fingerprint"] == vector_fp
                if matched and vbs:
                    # A collection recreated at the same URL may have been partially restored.
                    matched = active_store.has_points(ids)
                if vbs and previous["fingerprint"].startswith("qdrant-vectors-v1:"):
                    matched = _matches_legacy_points(active_store, ids, frames, matrix)
            if vbs and previous and not matched:
                # An interrupted repair must not leave this video advertised as ready.
                ledger.deactivate_video(batch_id, video_id, "Qdrant vector refresh pending")
        if matched:
            skipped_videos += 1
        else:
            active_store.upsert(ids, matrix, frames)
            total_indexed += len(ids)
            indexed_videos += 1

        if record:
            # Record only successful writes. A crash before this point safely retries UUID upserts.
            if not previous or previous["fingerprint"] != vector_fp or previous["state"] != StageState.COMPLETED:
                ledger.start_stage(
                    batch_id, video_id, "qdrant_vectors", vector_fp, allow_reprocess=True
                )
                ledger.complete_stage(
                    batch_id, video_id, "qdrant_vectors",
                    artifacts=(ArtifactSpec(
                        "qdrant_vectors", f"qdrant://{collection_name}/{video_id}",
                        vector_fp, None, len(ids),
                    ),),
                )
            if vbs and ledger.get_stage(batch_id, video_id, "vbs_frames"):
                ledger.activate_video(
                    batch_id, video_id, required_stages=("vbs_frames", "qdrant_vectors")
                )

    generation = None
    if ledger is not None and batch_id:
        if total_indexed > 0 or not skip_indexed:
            generation = ledger.bump_retrieval_generation(batch_id)
        else:
            generation = ledger.retrieval_generation(batch_id)

    return {
        "indexed": total_indexed,
        "indexed_videos": indexed_videos,
        "skipped_videos": skipped_videos,
        "collection": active_store.collection_name,
        "collection_count": active_store.count(),
        "retrieval_generation": generation,
    }


def main(argv: list[str] | None = None) -> int:
    existing_np = [p.strip() for p in os.environ.get("NO_PROXY", "").split(",") if p.strip()]
    for host in ("127.0.0.1", "localhost", "::1"):
        if host not in existing_np:
            existing_np.append(host)
    os.environ["NO_PROXY"] = ",".join(existing_np)
    os.environ["no_proxy"] = os.environ["NO_PROXY"]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--embeddings-dir", type=Path, required=True)
    parser.add_argument(
        "--collection", choices=("native_frames", "organizer_frames"), default="native_frames"
    )
    parser.add_argument("--batch-id", help="Required for a batch-qualified native collection")
    parser.add_argument("--recreate", action="store_true")
    parser.add_argument(
        "--skip-indexed",
        action="store_true",
        help="Skip videos whose identical embedding matrix fingerprint was already indexed",
    )
    parser.add_argument("--on-disk", action="store_true", default=None)
    parser.add_argument("--hnsw-on-disk", action="store_true", default=None)
    parser.add_argument("--scalar-quantization", choices=("none", "int8"))
    args = parser.parse_args(argv)
    summary = index_embeddings_directory(
        embeddings_dir=args.embeddings_dir,
        collection=args.collection,
        batch_id=args.batch_id,
        recreate=args.recreate,
        skip_indexed=args.skip_indexed,
        on_disk=args.on_disk,
        hnsw_on_disk=args.hnsw_on_disk,
        scalar_quantization=args.scalar_quantization,
    )
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
