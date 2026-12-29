"""Build per-video SigLIP2 matrices from canonical frame records."""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from itertools import groupby
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if not __package__:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.embedding.siglip_encoder import SigLIP2Encoder
from src.ingest.artifacts import ArtifactRepository
from src.ingest.vbs_state import vbs_embedding_root, vbs_state_config
from src.utils.io_helpers import configured_media_roots, load_config


def _project_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def _atomic_npy(array: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as output:
            np.save(output, array, allow_pickle=False)
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _atomic_json(value: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as output:
            json.dump(value, output, ensure_ascii=False, sort_keys=True, indent=2)
            output.write("\n")
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _existing_output_is_compatible(
    matrix_path: Path,
    mapping_path: Path,
    *,
    frames: list,
    model_fingerprint: str,
    vector_dimension: int,
    verify_receipt: Callable[[dict, np.ndarray], bool] | None = None,
) -> bool:
    if not matrix_path.is_file() or not mapping_path.is_file():
        return False
    try:
        mapping = json.loads(mapping_path.read_text(encoding="utf-8-sig"))
        expected = [frame.to_dict() for frame in frames]
        matrix = np.load(matrix_path, mmap_mode="r", allow_pickle=False)
        return (
            mapping.get("model_fingerprint") == model_fingerprint
            and int(mapping.get("vector_dimension", -1)) == vector_dimension
            and mapping.get("frames") == expected
            and mapping.get("video_id") == frames[0].video_id
            and mapping.get("batch_id") == frames[0].batch_id
            and matrix.dtype == np.float16
            and np.isfinite(matrix).all()
            and matrix.shape == (len(frames), vector_dimension)
            and (verify_receipt is None or verify_receipt(mapping, matrix))
        )
    except (OSError, ValueError, TypeError, AttributeError, EOFError):
        return False


def _emit_log(message: str, log_file: Path | None) -> None:
    print(message, flush=True)
    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().astimezone().isoformat(timespec="seconds")
        with log_file.open("a", encoding="utf-8") as handle:
            handle.write(f"[{stamp}] {message}\n")


def _load_frame_rgb_224_uint8(frame: Any, resolver: Any) -> np.ndarray:
    uri = str(frame.image_uri)
    if uri.startswith("zip://"):
        from io import BytesIO

        payload = resolver.resolve(frame).data
        with Image.open(BytesIO(payload)) as img:
            resized = img.convert("RGB").resize((224, 224), Image.Resampling.BILINEAR)
            return np.ascontiguousarray(np.array(resized, dtype=np.uint8).transpose(2, 0, 1))
    path = Path(uri)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    with Image.open(path) as img:
        resized = img.convert("RGB").resize((224, 224), Image.Resampling.BILINEAR)
        return np.ascontiguousarray(np.array(resized, dtype=np.uint8).transpose(2, 0, 1))


def build_embeddings_for_batch(
    *,
    batch_id: str,
    config: dict[str, Any] | None = None,
    video_id: str | None = None,
    video_ids: set[str] | None = None,
    output_dir: Path | None = None,
    force: bool = False,
    batch_size: int | None = None,
    max_batch_size: int | None = None,
    workers: int = 0,
    log_file: Path | None = None,
    encoder: Any | None = None,
) -> dict[str, Any]:
    """Encode canonical frames per video into float16 .npy + .json matrices."""

    cfg = vbs_state_config(config or load_config(), batch_id)
    data = cfg["data"]
    visual = cfg["models"]["visual"]
    repository = ArtifactRepository(_project_path(data["artifact_db"]))
    repository.initialize()
    def frame_groups() -> Iterator[tuple[str, list]]:
        # The canonical cursor is ordered by video. Never retain the full V3C corpus.
        if video_ids is not None and len(video_ids) < 100:
            for vid in sorted(video_ids):
                if video_id is not None and video_id != vid:
                    continue
                rows = list(repository.iter_frames(
                    batch_id=batch_id, video_id=vid, index_ready_only=True
                ))
                if rows:
                    yield vid, rows
            return
        records = repository.iter_frames(batch_id=batch_id, video_id=video_id, index_ready_only=True)
        for vid, group in groupby(records, key=lambda frame: frame.video_id):
            if video_ids is None or vid in video_ids:
                yield vid, list(group)

    eff_batch = int(batch_size if batch_size is not None else visual["batch_size"])
    eff_max_batch = int(
        max_batch_size
        if max_batch_size is not None
        else max(eff_batch, int(visual["max_batch_size"]))
    )
    active_encoder = encoder or SigLIP2Encoder(
        visual["model_name"],
        revision=visual.get("revision"),
        device=visual["device"],
        batch_size=eff_batch,
        max_batch_size=eff_max_batch,
        cache_dir=_project_path(visual["cache_dir"]),
        local_files_only=bool(visual.get("local_files_only", True)),
    )
    if output_dir is not None:
        root = Path(output_dir)
    else:
        base = vbs_embedding_root(cfg) if batch_id.startswith("vbs-") else _project_path(data["embeddings"])
        root = base / batch_id / active_encoder.fingerprint
    from src.retrieval.qa_media import CanonicalImageResolver

    visual_qa = cfg.get("retrieval", {}).get("visual_qa", {})
    resolver = CanonicalImageResolver(
        configured_media_roots(cfg, project_root=PROJECT_ROOT),
        max_input_bytes=int(visual_qa.get("image_max_source_bytes", 16 * 1024 * 1024)),
        max_dimension=int(visual_qa.get("image_max_dimension", 768)),
    )

    vector_dim = int(visual["embedding_dim"])
    resumed_videos = 0
    resumed_frames = 0
    failed_videos: dict[str, str] = {}

    def pending_videos() -> Iterator[tuple[str, list]]:
        nonlocal resumed_videos, resumed_frames
        for vid, frames in frame_groups():
            if not force and _existing_output_is_compatible(
                root / f"{vid}.npy", root / f"{vid}.json", frames=frames,
                model_fingerprint=active_encoder.fingerprint, vector_dimension=vector_dim,
            ):
                resumed_videos += 1
                resumed_frames += len(frames)
                continue
            yield vid, frames

    def chunks() -> Iterator[list[tuple[str, list]]]:
        group = []
        count = 0
        for vid, frames in pending_videos():
            group.append((vid, frames))
            count += len(frames)
            if count >= max(eff_max_batch * 3, 384):
                yield group
                group, count = [], 0
        if group:
            yield group

    def report_failure(vid: str, exc: Exception) -> None:
        failed_videos[vid] = str(exc)
        _emit_log(f"failed batch={batch_id} video={vid}: {exc}", log_file)

    encoded_videos = 0
    encoded_frames = 0
    started = time.perf_counter()

    try:
        if workers <= 0:
            for vid, frames in pending_videos():
                matrix_path = root / f"{vid}.npy"
                mapping_path = root / f"{vid}.json"
                inputs = [
                    resolver.resolve(frame).data
                    if str(frame.image_uri).startswith("zip://")
                    else frame.image_uri
                    for frame in frames
                ]
                try:
                    vectors = active_encoder.encode_images(inputs)
                except (OSError, Image.DecompressionBombError) as exc:
                    if not batch_id.startswith("vbs-"):
                        raise
                    report_failure(vid, exc)
                    continue
                if vectors.shape != (len(frames), vector_dim):
                    raise ValueError(f"unexpected embedding shape for {vid}: {vectors.shape}")
                _atomic_npy(vectors.astype(np.float16), matrix_path)
                mapping = {
                    "batch_id": batch_id,
                    "video_id": vid,
                    "model_fingerprint": active_encoder.fingerprint,
                    "vector_dimension": int(vectors.shape[1]),
                    "frames": [frame.to_dict() for frame in frames],
                }
                _atomic_json(mapping, mapping_path)
                encoded_videos += 1
                encoded_frames += len(frames)
                _emit_log(f"{vid}: {len(frames)} vectors", log_file)
        else:
            groups = chunks()
            first_group = next(groups, None)
            load_fn = getattr(active_encoder, "_load_model", None)
            if callable(load_fn) and first_group:
                load_fn()
            started = time.perf_counter()
            fast_fn = getattr(active_encoder, "encode_rgb_224_uint8", None)

            def decode_chunk(group: list[tuple[str, list]]) -> tuple[list, np.ndarray | None]:
                valid, arrays = [], []
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    for vid, frames in group:
                        try:
                            images = list(pool.map(
                                lambda fr: _load_frame_rgb_224_uint8(fr, resolver), frames
                            ))
                        except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as exc:
                            if not batch_id.startswith("vbs-"):
                                raise
                            report_failure(vid, exc)
                            continue
                        valid.append((vid, frames))
                        arrays.extend(images)
                return valid, np.stack(arrays, axis=0) if arrays else None

            with ThreadPoolExecutor(max_workers=1) as prefetch_pool:
                future = prefetch_pool.submit(decode_chunk, first_group) if first_group else None
                while future is not None:
                    video_group, batch_u8 = future.result()
                    following = next(groups, None)
                    future = prefetch_pool.submit(decode_chunk, following) if following else None
                    if batch_u8 is None:
                        continue
                    if callable(fast_fn):
                        vectors = fast_fn(batch_u8)
                    else:
                        imgs = [
                            Image.fromarray(arr.transpose(1, 2, 0), mode="RGB")
                            for arr in batch_u8
                        ]
                        try:
                            vectors = active_encoder.encode_images(imgs)
                        finally:
                            for im in imgs:
                                im.close()
                    offset = 0
                    for vid, frames in video_group:
                        count = len(frames)
                        sub = vectors[offset : offset + count]
                        offset += count
                        if sub.shape != (count, vector_dim):
                            raise ValueError(f"unexpected embedding shape for {vid}: {sub.shape}")
                        _atomic_npy(sub.astype(np.float16), root / f"{vid}.npy")
                        _atomic_json(
                            {
                                "batch_id": batch_id,
                                "video_id": vid,
                                "model_fingerprint": active_encoder.fingerprint,
                                "vector_dimension": int(sub.shape[1]),
                                "frames": [frame.to_dict() for frame in frames],
                            },
                            root / f"{vid}.json",
                        )
                        encoded_videos += 1
                        encoded_frames += count
                    elapsed = max(1e-6, time.perf_counter() - started)
                    rate = encoded_frames / elapsed
                    _emit_log(
                        f"progress batch={batch_id} videos={encoded_videos} "
                        f"frames={encoded_frames} rate={rate:.1f} img/s elapsed={elapsed:.1f}s",
                        log_file,
                    )
    finally:
        close = getattr(resolver, "close", None)
        if callable(close):
            close()

    if not (encoded_videos or resumed_videos or failed_videos):
        raise ValueError("no canonical index-ready frames matched the request")
    if resumed_videos:
        _emit_log(
            f"Resumed {resumed_videos} already-embedded videos ({resumed_frames} vectors)",
            log_file,
        )
    elapsed_s = max(1e-6, time.perf_counter() - started)
    return {
        "batch_id": batch_id,
        "output_dir": str(root),
        "model_fingerprint": active_encoder.fingerprint,
        "failed_count": len(failed_videos),
        "failed_videos": failed_videos,
        "encoded_videos": encoded_videos,
        "encoded_frames": encoded_frames,
        "resumed_videos": resumed_videos,
        "resumed_frames": resumed_frames,
        "elapsed_seconds": round(elapsed_s, 3),
        "images_per_second": round(encoded_frames / elapsed_s, 2) if encoded_frames else 0.0,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-id", required=True)
    parser.add_argument("--video-id")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--max-batch-size", type=int)
    parser.add_argument(
        "--workers",
        type=int,
        default=0,
        help="Background image decoder threads (e.g. 4 for high-throughput GPU batching)",
    )
    parser.add_argument("--log-file", type=Path)
    parser.add_argument(
        "--force",
        action="store_true",
        help="Rebuild compatible per-video outputs instead of resuming them",
    )
    args = parser.parse_args(argv)
    result = build_embeddings_for_batch(
        batch_id=args.batch_id,
        video_id=args.video_id,
        output_dir=args.output_dir,
        force=args.force,
        batch_size=args.batch_size,
        max_batch_size=args.max_batch_size,
        workers=args.workers,
        log_file=args.log_file,
    )
    return int(bool(result["failed_count"]))


if __name__ == "__main__":
    raise SystemExit(main())
