"""Create a bounded, target-enriched V3C1+2 replay panel from VISIONE (Zenodo 8188570)."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import re
import sys
import tarfile
import tempfile
from decimal import Decimal
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from src.evaluation.vbs_archive import load_archive
from src.evaluation.vbs_visione import FINGERPRINT

# The published archives identify different middle frames from the T-11 transcodes.
_ARCHIVES = {
    "msb.tar.gz": ("c0e7e87a5117fa9494a424c455c47c8f", re.compile(r"msb/(\d{5})\.tsv")),
    "features-clip-laion.tar.gz": (
        "f2cfa4aefc786f61c33eb121206a224c",
        re.compile(r"features-clip-laion/(\d{5})/\1-clip-laion\.hdf5"),
    ),
}


def sample_ids(targets: set[str], size: int) -> set[str]:
    """Choose controls by a stable hash, independently of any retrieval scores."""
    universe = {f"{i:05d}" for i in range(1, 17236)}
    if not targets or not targets <= universe or not len(targets) <= size <= 1000:
        raise ValueError("expected V3C1+2 targets and a panel of up to 1000 videos")
    controls = sorted(
        universe - targets, key=lambda v: hashlib.sha256(f"vbs-panel-v1/{v}".encode()).digest()
    )
    return targets | set(controls[: size - len(targets)])


def _stage(path: Path, selected: set[str], tmp: Path) -> None:
    """Stream once. Keep only selected regular members and check MD5 before HDF5 reads."""
    expected, pattern = _ARCHIVES[path.name]
    digest = hashlib.md5(usedforsecurity=False)
    seen = set()
    with path.open("rb") as src:

        class Reader:
            def read(self, n: int = -1) -> bytes:
                block = src.read(n)
                digest.update(block)
                return block

        with tarfile.open(fileobj=Reader(), mode="r|gz", bufsize=256 * 1024) as archive:
            for member in archive:
                match = pattern.fullmatch(member.name)
                if not match or match[1] not in selected:
                    continue
                vid = match[1]
                if not member.isfile() or vid in seen or not 0 < member.size <= 128 * 2**20:
                    raise ValueError(f"invalid archive member for {vid}")
                with archive.extractfile(member) as data:
                    (tmp / (vid + Path(member.name).suffix)).write_bytes(data.read())
                seen.add(vid)
        for block in iter(lambda: src.read(2**20), b""):
            digest.update(block)
    if digest.hexdigest() != expected or selected != seen:
        raise ValueError(f"archive checksum or coverage mismatch for {path.name}")
    print(f"{path.name}: {len(seen)} members selected, checksum OK", flush=True)


def align(vid: str, msb: str, ids: list[str], vectors: np.ndarray) -> tuple[list[dict], np.ndarray]:
    """Join by full id_visione, including subshot suffixes. HDF5 order is lexical."""
    positions = {s: i for i, s in enumerate(ids)}
    if (
        len(positions) != len(ids)
        or not ids
        or vectors.shape != (len(ids), 1024)
        or not np.isfinite(vectors).all()
        or np.any(np.linalg.norm(vectors, axis=1) <= 0)
    ):
        raise ValueError(f"invalid CLIP data for {vid}")
    order = []
    frames = []
    previous = -1
    for row in csv.DictReader(io.StringIO(msb), delimiter="\t"):
        key = f"{vid}_{row['id_visione']}"
        time_ms = int((Decimal(row["middletime"]) * 1000).to_integral_value())
        if key not in positions or time_ms <= previous:
            raise ValueError(f"unmatched ID or invalid timeline for {key}")
        order.append(positions.pop(key))
        frames.append(
            {"video_id": vid, "batch_id": "vbs-v3c", "timestamp_ms": time_ms, "visione_id": key}
        )
        previous = time_ms
    if positions:
        raise ValueError(f"incomplete timestamp map for {vid}")
    return frames, vectors[order]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--size", type=int, default=300)
    args = parser.parse_args(argv)
    try:
        import h5py
    except ImportError:
        parser.error("use uv run --frozen --group vbs-archive for HDF5 support")
    targets = {
        v
        for year in (2025, 2026)
        for task in load_archive(args.archive, year)
        if task.kind == "KIST"
        for v in task.targets
        if 1 <= int(v) <= 17235
    }
    chosen = sample_ids(targets, args.size)
    if args.out.exists():
        parser.error("choose a new pilot directory")
    args.out.mkdir(parents=True)
    with tempfile.TemporaryDirectory(dir=args.out) as scratch:
        tmp = Path(scratch)
        for name in _ARCHIVES:
            _stage(args.features / name, chosen, tmp)
        dest = tmp / "matrices"
        dest.mkdir()
        count = 0
        for vid in sorted(chosen):
            with h5py.File(tmp / (vid + ".hdf5"), "r") as f:
                if f.attrs.get("features_name") != "clip-laion":
                    raise ValueError(f"wrong feature family for {vid}")
                frames, matrix = align(
                    vid,
                    (tmp / (vid + ".tsv")).read_text(encoding="utf8"),
                    f["ids"].asstr()[:].tolist(),
                    f["data"][:],
                )
            metadata = {
                "batch_id": "vbs-v3c",
                "video_id": vid,
                "model_fingerprint": FINGERPRINT,
                "vector_dimension": 1024,
                "frames": frames,
            }
            (dest / (vid + ".json")).write_text(json.dumps(metadata), encoding="utf8")
            np.save(dest / (vid + ".npy"), matrix, allow_pickle=False)
            count += len(frames)
        receipt = {
            "source": "https://zenodo.org/records/8188570",
            "md5": {k: v[0] for k, v in _ARCHIVES.items()},
            "method": "vbs-panel-v1",
            "videos": len(chosen),
            "frames": count,
            "included_targets": sorted(targets),
            "video_ids_sha256": hashlib.sha256("\n".join(sorted(chosen)).encode()).hexdigest(),
        }
        dest.rename(args.out / "matrices")
        (args.out / "panel.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf8")
        print(json.dumps(receipt))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
