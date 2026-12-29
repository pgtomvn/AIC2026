"""Index canonical OCR or ASR segments into a Meilisearch lexical index."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if not __package__:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.indexing.text_store import TextStore
from src.ingest.artifacts import ArtifactRepository
from src.ingest.ledger import JobLedger
from src.ingest.vbs_state import vbs_state_config
from src.utils.io_helpers import load_config


def _project_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def main(argv: list[str] | None = None) -> int:
    existing_np = [p.strip() for p in os.environ.get("NO_PROXY", "").split(",") if p.strip()]
    for host in ("127.0.0.1", "localhost", "::1"):
        if host not in existing_np:
            existing_np.append(host)
    os.environ["NO_PROXY"] = ",".join(existing_np)
    os.environ["no_proxy"] = os.environ["NO_PROXY"]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-id", required=True)
    parser.add_argument("--kind", choices=("ocr", "asr"), required=True)
    parser.add_argument("--chunk-size", type=int, default=50_000)
    args = parser.parse_args(argv)
    if args.chunk_size < 1:
        parser.error("--chunk-size must be positive")
    config = vbs_state_config(load_config(), args.batch_id)
    meili = config["services"]["meilisearch"]
    store = TextStore(
        url=meili["url"],
        api_key=meili.get("api_key"),
        index_name=meili["indexes"][args.kind],
        task_timeout_ms=900_000,
    )
    repository = ArtifactRepository(_project_path(config["data"]["artifact_db"]))
    repository.initialize()
    ledger = JobLedger(_project_path(config["data"]["catalog_db"]))
    ledger.initialize()
    ledger.retrieval_generation(args.batch_id)

    total = 0
    chunk: list[dict] = []
    index_created = False
    for segment in repository.iter_text_segments(
        batch_id=args.batch_id,
        kind=args.kind,
        index_ready_only=True,
    ):
        chunk.append({"id": segment.segment_id, **segment.to_dict(), "text": segment.text_nfc})
        if len(chunk) >= args.chunk_size:
            if not index_created:
                store.create_index()
                index_created = True
            store.add_documents(chunk, batch_size=25_000)
            total += len(chunk)
            chunk.clear()
    if chunk:
        if not index_created:
            store.create_index()
            index_created = True
        store.add_documents(chunk, batch_size=25_000)
        total += len(chunk)
        chunk.clear()
    if total == 0:
        raise ValueError("no canonical text segments matched the request")
    generation = ledger.bump_retrieval_generation(args.batch_id)
    print(
        json.dumps(
            {
                "indexed": total,
                "index": store.index_name,
                "retrieval_generation": generation,
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
