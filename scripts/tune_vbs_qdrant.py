"""Inspect or change HNSW placement on dedicated local VBS collections.

Pause the workers and verify backups before applying changes. Changing placement
can trigger optimization. This command does not edit the YAML storage policy.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import warnings
from contextlib import closing
from pathlib import Path

from qdrant_client import QdrantClient, models

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.indexing.vector_store import batch_collection_name, qdrant_for_batch
from src.retrieval.batch_scope import VBS_BATCHES
from src.utils.io_helpers import load_config

_TEMPLATE = "aic_native_{batch}_siglip2_b16_224_r75de2d55_768d_v1"
_NAMES = {batch: batch_collection_name(_TEMPLATE, batch) for batch in VBS_BATCHES}


class _TuneError(RuntimeError):
    """An operator-facing failure without client credentials or server response bodies."""


def _client(timeout: int) -> QdrantClient:
    source = load_config()["services"]["qdrant"]
    cfg = qdrant_for_batch(source, VBS_BATCHES[0])
    if (
        not re.fullmatch(r"http://(127\.0\.0\.1|localhost|\[::1\]):[0-9]+/?", source["url"])
        or cfg.get("vbs_http_port") != 6343
        or cfg["url"] != "http://127.0.0.1:6343"
        or cfg["collections"]["native_frames"] != _TEMPLATE
    ):
        raise _TuneError("Expected the dedicated local VBS SigLIP2 service on port 6343")
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", r"^Api key is used with an insecure connection\.$", UserWarning)
        return QdrantClient(
            url=cfg["url"], api_key=cfg.get("api_key"), timeout=min(timeout, 10),
            trust_env=False, check_compatibility=False,
        )


def _state(client: QdrantClient, name: str) -> tuple[bool, str]:
    info = client.get_collection(collection_name=name)
    mode = info.config.hnsw_config.on_disk
    if not isinstance(mode, bool):
        raise _TuneError(f"{name} has no explicit HNSW placement")
    if info.optimizer_status != "ok":
        raise _TuneError(f"{name} reported an optimizer error")
    return mode, str(info.status)


def _update(client: QdrantClient, name: str, target: bool, timeout: int) -> None:
    deadline = time.monotonic() + timeout
    accepted = client.update_collection(
        collection_name=name, hnsw_config=models.HnswConfigDiff(on_disk=target),
        timeout=min(timeout, 10),
    )
    if accepted is not True:
        raise _TuneError(f"{name} update was rejected")
    while time.monotonic() < deadline:
        current, status = _state(client, name)
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        if status == "green" and current is target:
            return
        if status not in {"green", "yellow"}:
            raise _TuneError(f"{name} reported {status} after the update")
        time.sleep(min(2.0, remaining))
    raise _TuneError(f"{name} timed out waiting for green with the requested HNSW placement")


def _tune(
    client: QdrantClient, names: list[str], *, target: bool, dry_run: bool, timeout: int,
) -> None:
    # A collection alias could point outside VBS. Require physical names for the whole selection.
    listed = {item.name for item in client.get_collections().collections}
    missing = set(names) - listed
    if missing:
        raise _TuneError(f"Missing VBS collections {', '.join(sorted(missing))}")
    states = {name: _state(client, name) for name in names}
    for name, (current, status) in states.items():
        print(json.dumps({
            "collection": name, "status": status, "current_on_disk": current,
            "target_on_disk": target,
        }), flush=True)
    if dry_run:
        return
    if any(status != "green" for _, status in states.values()):
        raise _TuneError("All selected VBS collections must be green before applying changes")
    for name, (current, _) in states.items():
        if current is not target:
            _update(client, name, target, timeout)
            print(json.dumps({"collection": name, "status": "green", "on_disk": target}), flush=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--hnsw-in-ram", dest="on_disk", action="store_false")
    mode.add_argument("--hnsw-on-disk", dest="on_disk", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Only read current settings")
    parser.add_argument(
        "--collections", nargs="+", choices=[*_NAMES, *_NAMES.values()], default=VBS_BATCHES,
        metavar="NAME", help="VBS batch IDs or physical names (default all four)",
    )
    parser.add_argument("--timeout-seconds", type=int, default=1800, help="Per collection update")
    args = parser.parse_args(argv)
    if args.timeout_seconds < 1:
        parser.error("--timeout-seconds must be positive")
    names = list(dict.fromkeys(_NAMES.get(name, name) for name in args.collections))
    try:
        with closing(_client(args.timeout_seconds)) as client:
            _tune(
                client, names, target=args.on_disk, dry_run=args.dry_run,
                timeout=args.timeout_seconds,
            )
    except Exception as exc:
        # SDK errors can include response bodies and credentials. Keep only safe diagnostics.
        error = str(exc) if isinstance(exc, _TuneError) else type(exc).__name__
        print(f"VBS tuning stopped ({error}). Inspect with --dry-run before retrying.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
