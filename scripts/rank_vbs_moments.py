"""Rank up to ten moments across local VBS SigLIP2 matrices for offline review."""

from __future__ import annotations

import argparse
import json
import re
import sys
from io import BytesIO
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from src.embedding.siglip_encoder import SigLIP2Encoder
from src.retrieval.vbs_adaptive import adaptive_moments, split_sentences
from src.retrieval.vbs_events import event_moments, visual_changes
from src.retrieval.vbs_moments import FrameKey, rank_moments

_BATCHES = {"vbs-v3c", "vbs-mvk1", "vbs-mvk2", "vbs-lhe"}
_MAX_FRAMES = 250_000
_DIM = 768


def _local(path: Path) -> Path:
    if path.as_posix().startswith("//") or path.resolve(strict=True) != path.absolute():
        raise ValueError("use a direct local path")
    return path


def _read(path: Path, limit: int) -> bytes:
    if not _local(path).is_file() or path.stat().st_size > limit:
        raise ValueError(f"invalid or oversized file: {path.name}")
    with path.open("rb") as f:
        raw = f.read(limit + 1)
    if len(raw) > limit:
        raise ValueError(f"file grew during read: {path.name}")
    return raw


def _unit(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != _DIM or not len(x):
        raise ValueError("expected a nonempty 768-dimensional SigLIP2 matrix")
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or (norms <= 0).any():
        raise ValueError("nonfinite or zero embedding")
    return x / norms


def _matrix(file: Path, count: int) -> np.ndarray:
    # Verify the byte count before materializing arrays. Never load pickle or NPZ.
    raw = _read(file, count * _DIM * 8 + 16384)
    buf = BytesIO(raw)
    version = np.lib.format.read_magic(buf)
    if version == (1, 0):
        shape, fortran, dtype = np.lib.format.read_array_header_1_0(buf)
    elif version == (2, 0):
        shape, fortran, dtype = np.lib.format.read_array_header_2_0(buf)
    else:
        raise ValueError(f"unsupported NPY version: {file.name}")
    if (
        shape != (count, _DIM)
        or dtype.kind != "f"
        or dtype.itemsize not in (2, 4, 8)
        or len(raw) - buf.tell() != count * _DIM * dtype.itemsize
    ):
        raise ValueError(f"incompatible matrix: {file.name}")
    x = np.frombuffer(raw, dtype=dtype, offset=buf.tell())
    return _unit(x.reshape(shape, order="F" if fortran else "C"))


def _metadata(path: Path, fingerprint: str) -> tuple[list[FrameKey], list[int]]:
    meta = json.loads(_read(path, 16 << 20))
    if not isinstance(meta, dict):
        raise ValueError(f"invalid manifest: {path.name}")
    batch, video = meta.get("batch_id"), path.stem
    frames = meta.get("frames")
    if (
        not isinstance(batch, str)
        or batch not in _BATCHES
        or meta.get("video_id") != video
        or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,127}", video)
        or meta.get("model_fingerprint") != fingerprint
        or meta.get("vector_dimension") != _DIM
        or not isinstance(frames, list)
        or not 1 <= len(frames) <= 16384
    ):
        raise ValueError(f"incompatible VBS manifest: {path.name}")
    keys, indices = [], []
    for row in frames:
        if not isinstance(row, dict) or (row.get("batch_id"), row.get("video_id")) != (
            batch,
            video,
        ):
            raise ValueError(f"wrong frame identity: {path.name}")
        k, ms, idx = (row.get(f) for f in ("keyframe_ordinal", "timestamp_ms", "source_frame_idx"))
        if any(type(i) is not int or not 0 <= i <= 2**63 - 5001 for i in (k, ms, idx)) or (
            keys and (k <= keys[-1][2] or ms < keys[-1][3] or idx <= indices[-1])
        ):
            raise ValueError(f"invalid timeline: {path.name}")
        keys.append((batch, video, k, ms))
        indices.append(idx)
    return keys, indices


def _text(encoder: SigLIP2Encoder, query: str, adaptive: bool) -> tuple[np.ndarray, int]:
    def chunks(text: str) -> np.ndarray:
        values, info = encoder.encode_text_with_diagnostics(text)
        if info.dropped_tokens:
            raise ValueError("query truncated by the text encoder, shorten the description")
        return _unit(values)

    parts = split_sentences(query) if adaptive else []
    if len(parts) > 16:
        raise ValueError("use at most 16 sentences in adaptive or event mode")
    full = chunks(query)
    if not parts:
        return full, len(full)
    means = [(full if text == query else chunks(text)).mean(axis=0) for text in parts]
    return np.vstack((full, _unit(np.stack(means)))), len(full)


def search(
    query: str,
    folders: list[Path],
    encoder: SigLIP2Encoder,
    *,
    adaptive: bool = False,
    events: bool = False,
    preserve: bool = False,
) -> dict:
    """Score one matrix at a time. Only row identities and cosine scores stay resident."""
    if sum((events, adaptive, preserve)) > 1:
        raise ValueError("choose one ranking method")
    if not encoder.local_files_only:
        raise ValueError("this command requires an offline encoder")
    if not query.strip() or len(query) > 4096 or not folders:
        raise ValueError("expected a non-empty query of at most 4096 characters and local matrices")
    fp = encoder.fingerprint
    sources = {}
    total = 0
    for folder in folders:
        folder = _local(folder)
        if (folder / fp).is_dir():
            folder = _local(folder / fp)
        manifests = set(folder.glob("*.json"))
        if not manifests or {p.with_suffix(".npy") for p in manifests} != set(folder.glob("*.npy")):
            raise ValueError(f"expected paired JSON and NPY files in {folder.name}")
        for path in sorted(manifests):
            keys, indices = _metadata(path, fp)
            name = keys[0][:2]
            total += len(keys)
            if name in sources or total > _MAX_FRAMES:
                raise ValueError("duplicate video or more than 250000 frames, use smaller panels")
            sources[name] = keys, indices, path.with_suffix(".npy")

    texts, n = _text(encoder, query.strip(), adaptive or events or preserve)
    changes = np.empty(total, dtype=np.float64) if events or preserve else None
    keys, indices = [], []
    scores = np.empty((total, len(texts)), dtype=np.float64)
    for group, ids, path in (sources[k] for k in sorted(sources)):
        start = len(keys)
        keys.extend(group)
        indices.extend(ids)
        matrix = _matrix(path, len(group))
        scores[start : len(keys)] = np.einsum("ij,kj->ik", matrix, texts, optimize=False)
        if changes is not None:
            changes[start : len(keys)] = visual_changes(matrix)
    full = scores[:, :n]
    if changes is not None:
        order = event_moments(keys, full, scores[:, n:], changes, preserve=preserve)
    elif adaptive:
        order = adaptive_moments(keys, full, scores[:, n:])
    else:
        order = rank_moments(keys, full)

    def hit(i: int) -> dict:
        batch, video, ordinal, time = keys[i]
        return dict(
            batch_id=batch,
            video_id=video,
            keyframe_ordinal=ordinal,
            source_frame_idx=indices[i],
            timestamp_ms=time,
            cosine=float(full[i].max()),
        )

    return dict(
        method="preserve"
        if preserve
        else "events"
        if events
        else "adaptive"
        if adaptive
        else "three",
        model_fingerprint=fp,
        videos=len(sources),
        frames=len(keys),
        chunks=n,
        sentences=len(texts) - n,
        ranked=[hit(i) for i in order.ranked],
        groups=[
            dict(batch_id=b, video_id=v, moments=[hit(i) for i in g])
            for (b, v), g in zip(order.videos, order.groups, strict=True)
        ],
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--query", required=True, help="Final text description")
    parser.add_argument(
        "--matrices",
        nargs="+",
        type=Path,
        required=True,
        help="Local directories of JSON/NPY pairs or their batch roots",
    )
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--adaptive", action="store_true", help="Use sentence-level evidence for additional moments"
    )
    modes.add_argument(
        "--events", action="store_true", help="Use adjacent visual changes for event boundaries"
    )
    modes.add_argument(
        "--preserve", action="store_true", help="Reserve up to two slots for unseen event matches"
    )
    args = parser.parse_args(argv)
    cfg = yaml.safe_load((ROOT / "config/settings.yaml").read_text(encoding="utf-8"))["models"][
        "visual"
    ]
    encoder = SigLIP2Encoder(
        cfg["model_name"],
        revision=cfg["revision"],
        device=args.device,
        cache_dir=ROOT / cfg["cache_dir"],
        local_files_only=True,
    )
    try:
        result = search(
            args.query,
            args.matrices,
            encoder,
            adaptive=args.adaptive,
            events=args.events,
            preserve=args.preserve,
        )
    except (ValueError, OSError, RuntimeError, EOFError, RecursionError) as exc:
        parser.error(str(exc))
    finally:
        encoder.unload()
    print(json.dumps(result, allow_nan=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
