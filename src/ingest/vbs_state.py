"""Select a verified external pair of SQLite databases only for local VBS batches."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from src import PROJECT_ROOT

_DATABASES = {"catalog_db": "jobs.sqlite3", "artifact_db": "artifacts.sqlite3"}
_BATCHES = {"vbs-v3c", "vbs-mvk1", "vbs-mvk2", "vbs-lhe"}


def vbs_embedding_root(config: dict[str, Any], data_root: Path | None = None) -> Path:
    """Use the configured embedding base, relocating only the project default for VBS."""
    from src.ingest.vbs_importer import resolve_vbs_data_root

    configured = Path(config.get("data", {}).get("embeddings", "data/embeddings"))
    if configured == Path("data/embeddings"):
        return resolve_vbs_data_root(config, data_root) / "embeddings"
    return PROJECT_ROOT / configured


def vbs_state_config(
    config: dict[str, Any], batch_id: str | None, *, root: Path | None = None
) -> dict[str, Any]:
    """Preserve custom stores. Once selected, never silently fall back to a stale copy."""
    data = config.get("data", {})
    if batch_id not in _BATCHES or not isinstance(data, dict):
        return config
    if any(Path(data.get(k) or ".") != Path("data/state") / f for k, f in _DATABASES.items()):
        return config
    marker = PROJECT_ROOT / "data/state/vbs-corpus/active.json"
    try:
        raw = marker.read_bytes()
    except FileNotFoundError:
        if marker.is_symlink():
            raise ValueError("Broken VBS database selection") from None
        return config
    record = json.loads(raw)
    if (
        not isinstance(record, dict)
        or record.get("version") != 1
        or not re.fullmatch(r"vbs-[0-9]{8}", str(record.get("folder")))
        or not re.fullmatch("[0-9a-f]{32}", str(record.get("identifier")))
    ):
        raise ValueError("Invalid VBS database selection")
    base = Path(record["data_root"])
    if not base.is_absolute() or base.as_posix().startswith("//"):
        raise ValueError("VBS database root must be a local absolute path")
    requested = root or data.get("vbs_data_root")
    if requested and Path(requested) != base:
        raise ValueError("VBS data root differs from the active database")
    # Optional: the SQLite pair may live on a faster drive than the media (keyframes, matrices).
    state_base = base
    if record.get("state_root") is not None:
        state_base = Path(str(record["state_root"]))
        if not state_base.is_absolute() or state_base.as_posix().startswith("//"):
            raise ValueError("VBS state root must be a local absolute path")
    folder = state_base / "state" / record["folder"]
    if (
        folder.resolve(strict=True) != folder
        or json.loads((folder / "origin.json").read_bytes()) != record
    ):
        raise ValueError("Mismatched VBS database origin")
    selected = dict(data, vbs_data_root=str(base))
    for k, f in _DATABASES.items():
        path = folder / f
        if path.resolve(strict=True) != path or not path.is_file():
            raise ValueError(f"Missing direct VBS database: {f}")
        with path.open("rb") as db:
            if db.read(16) != b"SQLite format 3\x00":
                raise ValueError(f"Invalid VBS database: {f}")
        selected[k] = str(path)
    return {**config, "data": selected}
