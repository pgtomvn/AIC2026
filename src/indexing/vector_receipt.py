"""Identity of the indexed frame mapping, embedding matrix and physical destination."""

from __future__ import annotations

import hashlib
import json
from typing import Any

import numpy as np

from src.indexing.vector_store import batch_collection_name, qdrant_for_batch


def vector_receipt_prefix(options: dict[str, Any], batch_id: str | None) -> str:
    """Do not reuse VBS receipts from another endpoint, even for limited passes."""
    if not batch_id or not batch_id.startswith("vbs-"):
        return "qdrant-vectors-v2:"
    service = qdrant_for_batch(options, batch_id)
    target = [
        service.get("url"),
        service.get("grpc_port"),
        batch_collection_name(service["collections"]["native_frames"], batch_id),
    ]
    digest = hashlib.sha256(json.dumps(target).encode("utf-8")).hexdigest()
    return f"qdrant-vectors-v3:{digest}:"


def mapping_fingerprint(
    mapping: dict[str, Any], matrix: np.ndarray, collection: str, prefix: str
) -> str:
    """Bind a receipt to all coordinates, payloads, matrix bytes and the physical collection."""
    digest = hashlib.sha256(
        json.dumps(
            [collection, mapping, matrix.dtype.str, matrix.shape],
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    )
    digest.update(np.ascontiguousarray(matrix).view(np.uint8))
    return prefix + digest.hexdigest()
