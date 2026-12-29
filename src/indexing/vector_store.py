"""Lazy Qdrant adapter for dense retrieval.

Importing or constructing :class:`VectorStore` does not contact Qdrant.  The
first operation that needs the service creates the client.
"""

from __future__ import annotations

import fnmatch
import hashlib
import ipaddress
import math
import os
import re
import warnings
from collections.abc import Callable, Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from threading import RLock
from typing import Any, Optional
from urllib.parse import urlsplit
from uuid import NAMESPACE_URL, uuid5

import numpy as np

_DISTANCE_NAMES = {
    "cosine": "COSINE",
    "euclid": "EUCLID",
    "dot": "DOT",
    "manhattan": "MANHATTAN",
}

_PAYLOAD_INDEXES = {
    "batch_id": "KEYWORD",
    "video_id": "KEYWORD",
    "source_frame_idx": "INTEGER",
    "shot_id": "KEYWORD",
}

_BATCH_PLACEHOLDER = "{batch}"
_SAFE_COLLECTION_COMPONENT = re.compile(r"^[A-Za-z0-9_-]+$")
_INSECURE_KEY_WARNING = r"^Api key is used with an insecure connection\.$"
_TRAJECTORY_PAYLOAD_FIELDS = (
    "batch_id",
    "video_id",
    "source_frame_idx",
    "timestamp_ms",
)


@dataclass(frozen=True, slots=True)
class VectorPointBatch:
    """One contiguous Qdrant vector page with aligned payload metadata."""

    point_ids: tuple[Any, ...]
    payloads: tuple[Mapping[str, Any], ...]
    vectors: np.ndarray
    source_point_count: int


def _validate_grpc_transport(*, prefer_grpc: bool, grpc_port: int | None) -> None:
    if not isinstance(prefer_grpc, bool):
        raise TypeError("prefer_grpc must be a boolean")
    if grpc_port is not None and (
        isinstance(grpc_port, bool)
        or not isinstance(grpc_port, int)
        or not 1 <= grpc_port <= 65_535
    ):
        raise ValueError("grpc_port must be an integer between 1 and 65535")


def _is_literal_loopback_http(url: str) -> bool:
    """Return true only for an HTTP URL whose literal host is loopback."""

    try:
        parsed = urlsplit(url)
        host = parsed.hostname
        if parsed.scheme.casefold() != "http" or host is None:
            return False
        if host.casefold() == "localhost":
            return True
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def qdrant_for_batch(
    options: Mapping[str, Any], batch_id: str | None, *, interactive: bool = False
) -> dict[str, Any]:
    """Resolve both transports together without modifying the shared AIC configuration."""
    result = dict(options)
    if not batch_id or not batch_id.startswith("vbs-"):
        result.pop("vbs_search", None)
        return result
    key = "vbs_search_timeout_seconds" if interactive else "vbs_timeout_seconds"
    timeout = options.get(key, 8 if interactive else 60)
    if type(timeout) is not int or timeout < 1:
        raise ValueError(f"{key} must be a positive integer")
    result["timeout_seconds"] = timeout
    port = options.get("vbs_http_port")
    if port is None:
        return result
    if type(port) is not int or not 1024 <= port <= 65534:
        raise ValueError("vbs_http_port must be an integer between 1024 and 65534")
    url = urlsplit(str(options.get("url", "")))
    if url.hostname in {"localhost", "127.0.0.1", "::1"} and (
        {port, port + 1} & {url.port, options.get("grpc_port")}
    ):
        raise ValueError("VBS ports must be separate from AIC Qdrant")
    result.update(url=f"http://127.0.0.1:{port}", grpc_port=port + 1)
    return result


def collection_batch_token(batch_id: str) -> str:
    """Return a stable, Qdrant-safe token that preserves batch identity.

    Ordinary competition batch IDs (letters, digits, hyphens, and underscores)
    remain readable.  Unusual IDs receive a digest suffix so sanitization cannot
    silently alias two distinct batches.
    """

    if not isinstance(batch_id, str) or not batch_id.strip():
        raise ValueError("batch_id must be a non-empty string")
    value = batch_id.strip()
    if _SAFE_COLLECTION_COMPONENT.fullmatch(value):
        return value
    sanitized = re.sub(r"[^A-Za-z0-9_-]+", "_", value).strip("_") or "batch"
    digest = hashlib.sha256(value.encode("utf-8")).hexdigest()[:8]
    return f"{sanitized}_{digest}"


def batch_collection_name(collection_template: str, batch_id: str) -> str:
    """Resolve exactly one ``{batch}`` placeholder to a safe physical name."""

    if collection_template.count(_BATCH_PLACEHOLDER) != 1:
        raise ValueError("a batch collection template must contain exactly one {batch} placeholder")
    name = collection_template.replace(_BATCH_PLACEHOLDER, collection_batch_token(batch_id))
    if len(name) > 255 or not _SAFE_COLLECTION_COMPONENT.fullmatch(name):
        raise ValueError(f"invalid resolved Qdrant collection name: {name!r}")
    return name


def qdrant_collection_storage_options(
    qdrant_config: Mapping[str, Any] | None,
    batch_id: str | None = None,
) -> dict[str, Any]:
    """Resolve optional on-disk and scalar-quantization flags for ``batch_id``."""

    if not isinstance(qdrant_config, Mapping) or not batch_id:
        return {}
    batch_storage = qdrant_config.get("batch_storage")
    if not isinstance(batch_storage, Mapping):
        return {}
    matched: Mapping[str, Any] | None = None
    if batch_id in batch_storage and isinstance(batch_storage[batch_id], Mapping):
        matched = batch_storage[batch_id]
    else:
        for pattern, candidate in batch_storage.items():
            if isinstance(pattern, str) and isinstance(candidate, Mapping):
                if fnmatch.fnmatchcase(batch_id, pattern):
                    matched = candidate
                    break
    if matched is None:
        return {}
    options: dict[str, Any] = {}
    if "on_disk" in matched:
        options["on_disk"] = bool(matched["on_disk"])
    if "hnsw_on_disk" in matched:
        if not isinstance(matched["hnsw_on_disk"], bool):
            raise ValueError("hnsw_on_disk must be a boolean")
        options["hnsw_on_disk"] = matched["hnsw_on_disk"]
    raw_quant = matched.get("scalar_quantization")
    if isinstance(raw_quant, str) and raw_quant.strip().casefold() not in {"", "none", "off"}:
        options["scalar_quantization"] = raw_quant.strip().casefold()
    if "quantization_always_ram" in matched:
        options["quantization_always_ram"] = bool(matched["quantization_always_ram"])
    if matched.get("quantization_quantile") is not None:
        options["quantization_quantile"] = float(matched["quantization_quantile"])
    return options


def _vbs_search_params(options: Mapping[str, Any] | None) -> Any:
    """Keep the client defaults unless the experiment explicitly sets an ANN option."""
    if options is None:
        return None
    if not isinstance(options, Mapping) or set(options) - {"rescore", "oversampling", "hnsw_ef"}:
        raise ValueError("vbs_search accepts only rescore, oversampling and hnsw_ef")
    rescore = options.get("rescore")
    oversampling = options.get("oversampling")
    hnsw_ef = options.get("hnsw_ef")
    if rescore is None and oversampling is None and hnsw_ef is None:
        return None
    if rescore is not None and not isinstance(rescore, bool):
        raise ValueError("vbs_search.rescore must be a boolean")
    if oversampling is not None and (
        type(oversampling) not in (int, float) or not math.isfinite(oversampling) or oversampling < 1
    ):
        raise ValueError("vbs_search.oversampling must be finite and at least 1")
    if hnsw_ef is not None and (type(hnsw_ef) is not int or hnsw_ef < 1):
        raise ValueError("vbs_search.hnsw_ef must be a positive integer")

    from qdrant_client import models

    quantization = None
    if rescore is not None or oversampling is not None:
        quantization = models.QuantizationSearchParams(rescore=rescore, oversampling=oversampling)
    return models.SearchParams(hnsw_ef=hnsw_ef, quantization=quantization)


class VectorStore:
    """Qdrant vector database client wrapper.

    Args:
        url: Qdrant server URL.
        collection_name: Name of the Qdrant collection.
        vector_size: Dimensionality of stored vectors.
        distance: Distance metric (``Cosine``, ``Euclid``, ``Dot``, or
            ``Manhattan``).
    """

    def __init__(
        self,
        url: str = "http://localhost:6333",
        collection_name: str = "aic2026_keyframes",
        vector_size: int = 1024,
        distance: str = "Cosine",
        api_key: Optional[str] = None,
        prefer_grpc: bool = False,
        grpc_port: int | None = None,
        *,
        on_disk: bool = False,
        hnsw_on_disk: bool | None = None,
        scalar_quantization: str | None = None,
        quantization_always_ram: bool = True,
        quantization_quantile: float = 0.99,
        timeout_seconds: int | None = None,
        vbs_search: Mapping[str, Any] | None = None,
    ) -> None:
        if not url:
            raise ValueError("url must not be empty")
        if not collection_name:
            raise ValueError("collection_name must not be empty")
        if vector_size <= 0:
            raise ValueError("vector_size must be positive")
        if not isinstance(distance, str):
            raise TypeError("distance must be a string")
        if distance.casefold() not in _DISTANCE_NAMES:
            choices = ", ".join(name.title() for name in _DISTANCE_NAMES)
            raise ValueError(f"unsupported distance {distance!r}; expected one of {choices}")
        _validate_grpc_transport(prefer_grpc=prefer_grpc, grpc_port=grpc_port)
        if not isinstance(on_disk, bool) or (
            hnsw_on_disk is not None and not isinstance(hnsw_on_disk, bool)
        ):
            raise TypeError("on_disk and hnsw_on_disk must be booleans")
        if not isinstance(quantization_always_ram, bool):
            raise TypeError("quantization_always_ram must be a boolean")
        normalized_quant: str | None = None
        if scalar_quantization is not None:
            if not isinstance(scalar_quantization, str):
                raise TypeError("scalar_quantization must be a string or None")
            cleaned_quant = scalar_quantization.strip().casefold()
            if cleaned_quant not in {"", "none", "off"}:
                if cleaned_quant != "int8":
                    raise ValueError("scalar_quantization must be 'int8' or None")
                normalized_quant = "int8"
        if not 0.5 <= float(quantization_quantile) <= 1.0:
            raise ValueError("quantization_quantile must be between 0.5 and 1.0")

        self.url = url
        self.collection_name = collection_name
        self.vector_size = vector_size
        self.distance = distance
        self.api_key = api_key
        self.prefer_grpc = prefer_grpc
        self.grpc_port = grpc_port
        self.on_disk = on_disk
        self.hnsw_on_disk = hnsw_on_disk
        self.scalar_quantization = normalized_quant
        self.quantization_always_ram = quantization_always_ram
        self.quantization_quantile = float(quantization_quantile)
        self.timeout_seconds = timeout_seconds
        self._search_params = _vbs_search_params(vbs_search)
        self._client: Any = None
        self._client_lock = RLock()

    def _client_kwargs(self) -> dict[str, Any]:
        """Return transport settings for lazy Qdrant client construction."""

        kwargs: dict[str, Any] = {
            "url": self.url,
            "api_key": self.api_key,
            "prefer_grpc": self.prefer_grpc,
        }
        if self.grpc_port is not None:
            kwargs["grpc_port"] = self.grpc_port
        if self.timeout_seconds is not None:
            kwargs["timeout"] = self.timeout_seconds
        return kwargs

    def _connect(self) -> None:
        """Create the Qdrant client without issuing a service request."""
        if self._client is not None:
            return
        with self._client_lock:
            if self._client is not None:
                return
            try:
                from qdrant_client import QdrantClient
            except ImportError as exc:  # pragma: no cover - dependency is part of the lockfile
                raise RuntimeError(
                    "Qdrant support is unavailable; install the locked project dependencies"
                ) from exc
            client_kwargs = self._client_kwargs()
            if self.api_key and _is_literal_loopback_http(self.url):
                # Authentication is intentionally retained for the loopback-only
                # Compose service. Suppress only Qdrant's exact generic warning;
                # non-loopback plaintext endpoints must continue to warn.
                with warnings.catch_warnings():
                    warnings.filterwarnings(
                        "ignore",
                        message=_INSECURE_KEY_WARNING,
                        category=UserWarning,
                    )
                    self._client = QdrantClient(**client_kwargs)
            else:
                self._client = QdrantClient(**client_kwargs)

    def _get_client(self) -> Any:
        if self._client is None:
            self._connect()
        return self._client

    def _distance_model(self) -> Any:
        from qdrant_client import models

        return getattr(models.Distance, _DISTANCE_NAMES[self.distance.casefold()])

    def _validate_existing_collection(self, client: Any) -> None:
        """Reject accidental reuse of an incompatible collection when inspectable."""
        get_collection = getattr(client, "get_collection", None)
        if not callable(get_collection):
            if self.scalar_quantization or self.on_disk or self.hnsw_on_disk is not None:
                raise ValueError("cannot verify existing collection storage settings")
            return

        info = get_collection(collection_name=self.collection_name)
        config = getattr(info, "config", None)
        params = getattr(config, "params", None)
        vectors = getattr(params, "vectors", None)
        if self.on_disk and getattr(vectors, "on_disk", None) is not True:
            raise ValueError(f"collection {self.collection_name!r} requires vectors.on_disk=true")
        hnsw = getattr(config, "hnsw_config", None)
        if self.hnsw_on_disk is not None and getattr(hnsw, "on_disk", None) is not self.hnsw_on_disk:
            raise ValueError(
                f"collection {self.collection_name!r} requires "
                f"hnsw_config.on_disk={str(self.hnsw_on_disk).lower()}"
            )
        if self.scalar_quantization:
            quant = getattr(config, "quantization_config", None)
            scalar = getattr(quant, "scalar", None)
            if (getattr(scalar, "type", None) != self.scalar_quantization
                    or getattr(scalar, "always_ram", None) != self.quantization_always_ram):
                raise ValueError(
                    f"collection {self.collection_name!r} requires {self.scalar_quantization} "
                    f"scalar quantization with always_ram={self.quantization_always_ram}"
                )
        if vectors is None:
            return
        if isinstance(vectors, Mapping):
            raise ValueError(
                f"collection {self.collection_name!r} uses named vectors; expected one "
                "unnamed vector. Pass recreate=True to replace it."
            )

        actual_size = getattr(vectors, "size", None)
        actual_distance = getattr(vectors, "distance", None)
        if hasattr(actual_distance, "value"):
            actual_distance = actual_distance.value

        expected_distance = self.distance.casefold()
        wrong_size = actual_size is not None and int(actual_size) != self.vector_size
        wrong_distance = (
            actual_distance is not None and str(actual_distance).casefold() != expected_distance
        )
        if wrong_size or wrong_distance:
            raise ValueError(
                f"collection {self.collection_name!r} has vector configuration "
                f"size={actual_size}, distance={actual_distance}; expected "
                f"size={self.vector_size}, distance={self.distance}. "
                "Pass recreate=True to replace it."
            )

    def _ensure_payload_indexes(self, client: Any) -> None:
        create_payload_index = getattr(client, "create_payload_index", None)
        if not callable(create_payload_index):
            return

        from qdrant_client import models

        for field_name, schema_name in _PAYLOAD_INDEXES.items():
            try:
                create_payload_index(
                    collection_name=self.collection_name,
                    field_name=field_name,
                    field_schema=getattr(models.PayloadSchemaType, schema_name),
                    wait=True,
                )
            except NotImplementedError:
                # Some embedded/test backends intentionally do not implement payload indexes.
                return

    def create_collection(self, recreate: bool = False) -> None:
        """Create the configured collection and its canonical payload indexes.

        Existing collections are validated against ``vector_size`` and ``distance``.
        Set ``recreate`` to explicitly replace an incompatible collection.
        """
        from qdrant_client import models

        client = self._get_client()
        exists = bool(client.collection_exists(collection_name=self.collection_name))
        if recreate and exists:
            client.delete_collection(collection_name=self.collection_name)
            exists = False

        if not exists:
            vector_kwargs: dict[str, Any] = {
                "size": self.vector_size,
                "distance": self._distance_model(),
            }
            if self.on_disk:
                vector_kwargs["on_disk"] = True
            create_kwargs: dict[str, Any] = {
                "collection_name": self.collection_name,
                "vectors_config": models.VectorParams(**vector_kwargs),
            }
            if self.hnsw_on_disk is not None:
                create_kwargs["hnsw_config"] = models.HnswConfigDiff(on_disk=self.hnsw_on_disk)
            if self.scalar_quantization == "int8":
                create_kwargs["quantization_config"] = models.ScalarQuantization(
                    scalar=models.ScalarQuantizationConfig(
                        type=models.ScalarType.INT8,
                        quantile=self.quantization_quantile,
                        always_ram=self.quantization_always_ram,
                    )
                )
            client.create_collection(**create_kwargs)
        else:
            self._validate_existing_collection(client)

        self._ensure_payload_indexes(client)

    def is_available(self, filters: Optional[dict] = None) -> bool:
        """Return whether the fixed collection has points for ``filters``.

        Fixed organizer collections can contain more than one logical batch.
        Checking existence alone therefore risks loading a heavy encoder for a
        batch that has no compatible points.  A filtered exact count keeps the
        availability decision aligned with the query that will follow.
        """

        client = self._get_client()
        if not client.collection_exists(collection_name=self.collection_name):
            return False
        return self.count(filters) > 0

    def _point_id(self, external_id: str) -> str:
        """Map an arbitrary external string ID to a stable Qdrant UUID."""
        return str(uuid5(NAMESPACE_URL, f"aic2026:qdrant:{self.collection_name}:{external_id}"))

    def missing_points(self, ids: list[str], *, batch_size: int = 512) -> set[str]:
        """Return absent external IDs without transferring vectors or payloads."""
        if batch_size < 1 or not ids or not all(ids) or len(set(ids)) != len(ids):
            raise ValueError("Expected unique nonempty point IDs and a positive batch size")
        client = self._get_client()
        missing = set()
        for start in range(0, len(ids), batch_size):
            requested = {self._point_id(i): i for i in ids[start : start + batch_size]}
            points = client.retrieve(
                collection_name=self.collection_name, ids=list(requested),
                with_payload=False, with_vectors=False,
            )
            found = {str(p["id"] if isinstance(p, Mapping) else p.id) for p in points}
            if not found <= requested.keys():
                raise ValueError("Unexpected Qdrant point ID")
            missing.update(requested[i] for i in requested.keys() - found)
        return missing

    def has_points(self, ids: list[str], *, batch_size: int = 512) -> bool:
        """Check every expected external ID, regardless of retrieval order."""
        return not self.missing_points(ids, batch_size=batch_size)

    def upsert(
        self,
        ids: list[str],
        vectors: np.ndarray,
        payloads: list[dict[str, Any]],
        batch_size: int = 256,
    ) -> None:
        """Validate and batch-upsert vectors and payloads.

        Qdrant point IDs can only be unsigned integers or UUIDs.  Arbitrary
        application IDs are deterministically converted to UUID5 values and are
        retained in each payload as ``external_id``.
        """
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")

        matrix = np.asarray(vectors)
        if matrix.ndim != 2:
            raise ValueError(f"vectors must have shape (N, D); received {matrix.shape}")
        if matrix.shape[1] != self.vector_size:
            raise ValueError(
                f"vector dimension {matrix.shape[1]} does not match collection "
                f"dimension {self.vector_size}"
            )
        if len(ids) != matrix.shape[0] or len(payloads) != matrix.shape[0]:
            raise ValueError("ids, vectors, and payloads must have the same length")
        if not np.issubdtype(matrix.dtype, np.number) or np.issubdtype(
            matrix.dtype, np.complexfloating
        ):
            raise TypeError("vectors must contain numeric values")
        if not np.all(np.isfinite(matrix)):
            raise ValueError("vectors must not contain NaN or infinite values")
        if any(not isinstance(item, str) or not item for item in ids):
            raise ValueError("every point ID must be a non-empty string")
        if len(set(ids)) != len(ids):
            raise ValueError("point IDs must be unique within an upsert call")
        if any(not isinstance(payload, dict) for payload in payloads):
            raise TypeError("every payload must be a dictionary")
        if not ids:
            return

        from qdrant_client import models

        client = self._get_client()
        float_vectors = matrix.astype(np.float32, copy=False)
        for start in range(0, len(ids), batch_size):
            stop = min(start + batch_size, len(ids))
            points = []
            for index in range(start, stop):
                external_id = ids[index]
                payload = dict(payloads[index])
                existing_external_id = payload.get("external_id", external_id)
                if str(existing_external_id) != external_id:
                    raise ValueError(
                        f"payload external_id {existing_external_id!r} conflicts with "
                        f"point ID {external_id!r}"
                    )
                payload["external_id"] = external_id
                points.append(
                    models.PointStruct(
                        id=self._point_id(external_id),
                        vector=float_vectors[index].tolist(),
                        payload=payload,
                    )
                )
            client.upsert(
                collection_name=self.collection_name,
                points=points,
                wait=True,
            )

    @staticmethod
    def _build_filter(filters: Optional[dict[str, Any]]) -> Any:
        if filters is None:
            return None

        from qdrant_client import models

        if isinstance(filters, models.Filter):
            return filters
        if not isinstance(filters, dict):
            raise TypeError("filters must be a dictionary or Qdrant Filter")
        if not filters:
            return None
        if {"must", "should", "must_not", "min_should"}.intersection(filters):
            return models.Filter.model_validate(filters)

        conditions = []
        range_fields = {"gt", "gte", "lt", "lte"}
        for field_name, value in filters.items():
            if isinstance(value, Mapping) and range_fields.intersection(value):
                conditions.append(
                    models.FieldCondition(key=field_name, range=models.Range(**dict(value)))
                )
            elif isinstance(value, (list, tuple, set, frozenset)):
                conditions.append(
                    models.FieldCondition(
                        key=field_name,
                        match=models.MatchAny(any=list(value)),
                    )
                )
            else:
                conditions.append(
                    models.FieldCondition(
                        key=field_name,
                        match=models.MatchValue(value=value),
                    )
                )
        return models.Filter(must=conditions)

    def search(
        self,
        query_vector: np.ndarray,
        top_k: int = 100,
        filters: Optional[dict] = None,
        *,
        exact: bool = False,
    ) -> list[dict]:
        """Return nearest neighbors as ``id``, ``score``, and ``payload`` mappings.

        ``exact=True`` requests an exhaustive search of the original vectors for verification.
        Ordinary searches keep the configured ANN parameters.
        """
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        vector = np.asarray(query_vector)
        if vector.ndim != 1 or vector.shape[0] != self.vector_size:
            raise ValueError(
                f"query_vector must have shape ({self.vector_size},); received {vector.shape}"
            )
        if not np.issubdtype(vector.dtype, np.number) or np.issubdtype(
            vector.dtype, np.complexfloating
        ):
            raise TypeError("query_vector must contain numeric values")
        if not np.all(np.isfinite(vector)):
            raise ValueError("query_vector must not contain NaN or infinite values")

        client = self._get_client()
        query_filter = self._build_filter(filters)
        query = vector.astype(np.float32, copy=False).tolist()

        search_params = self._search_params
        if exact:
            from qdrant_client import models

            search_params = models.SearchParams(
                exact=True, quantization=models.QuantizationSearchParams(ignore=True)
            )

        query_points = getattr(client, "query_points", None)
        if callable(query_points):
            query_kwargs = dict(
                collection_name=self.collection_name,
                query=query,
                query_filter=query_filter,
                limit=top_k,
                with_payload=True,
                with_vectors=False,
            )
            if search_params is not None:
                query_kwargs["search_params"] = search_params
            response = query_points(**query_kwargs)
            hits = getattr(response, "points", response)
        else:
            legacy_search = getattr(client, "search", None)
            if not callable(legacy_search):
                raise RuntimeError("the installed Qdrant client has no supported search method")
            search_kwargs = dict(
                collection_name=self.collection_name,
                query_vector=query,
                query_filter=query_filter,
                limit=top_k,
                with_payload=True,
                with_vectors=False,
            )
            if search_params is not None:
                search_kwargs["search_params"] = search_params
            hits = legacy_search(**search_kwargs)

        results = []
        for hit in hits:
            payload = dict(getattr(hit, "payload", None) or {})
            point_id = getattr(hit, "id", None)
            external_id = payload.get("external_id", point_id)
            results.append(
                {
                    "id": str(external_id),
                    "score": float(getattr(hit, "score", 0.0)),
                    "payload": payload,
                }
            )
        return results

    @staticmethod
    def _normalized_hit(
        hit: Any,
        *,
        with_vector: bool = False,
    ) -> dict[str, Any]:
        payload = dict(
            (hit.get("payload") if isinstance(hit, Mapping) else getattr(hit, "payload", None))
            or {}
        )
        point_id = hit.get("id") if isinstance(hit, Mapping) else getattr(hit, "id", None)
        score = hit.get("score", 0.0) if isinstance(hit, Mapping) else getattr(hit, "score", 0.0)
        normalized = {
            "id": str(payload.get("external_id", point_id)),
            "score": float(score),
            "payload": payload,
        }
        if point_id is not None:
            # ``id`` remains the canonical/external identity exposed by the
            # adapter.  TRAKE uses this private store identity to retrieve
            # vectors only after it has pruned grouped candidates.
            normalized["_point_id"] = point_id
        if with_vector:
            vector = hit.get("vector") if isinstance(hit, Mapping) else getattr(hit, "vector", None)
            if isinstance(vector, Mapping):
                vector = next(iter(vector.values())) if len(vector) == 1 else None
            normalized["vector"] = vector
        return normalized

    def retrieve_points_with_vectors(
        self,
        point_ids: list[Any] | tuple[Any, ...],
        *,
        filters: Optional[dict[str, Any]] = None,
        batch_size: int = 4_096,
    ) -> list[dict[str, Any]]:
        """Retrieve exact Qdrant points by private store identity.

        ``filters`` is accepted for parity with :class:`BatchVectorStore`; a
        fixed collection is already the isolation boundary.  Input IDs are
        deduplicated in first-seen order, and records are returned in that same
        deterministic order even if Qdrant reorders its response.
        """

        del filters
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        ordered_ids: list[Any] = []
        seen: set[str] = set()
        for point_id in point_ids:
            if point_id is None:
                continue
            identity = str(point_id)
            if identity in seen:
                continue
            seen.add(identity)
            ordered_ids.append(point_id)
        if not ordered_ids:
            return []

        client = self._get_client()
        retrieve = getattr(client, "retrieve", None)
        if not callable(retrieve):
            raise NotImplementedError("the Qdrant client does not support point retrieval")

        result_by_id: dict[str, dict[str, Any]] = {}
        for start in range(0, len(ordered_ids), batch_size):
            requested = ordered_ids[start : start + batch_size]
            response = retrieve(
                collection_name=self.collection_name,
                ids=requested,
                with_payload=True,
                with_vectors=True,
            )
            points = (
                response.get("points", ())
                if isinstance(response, Mapping)
                else getattr(response, "points", response)
            )
            for point in points:
                normalized = self._normalized_hit(point, with_vector=True)
                actual_id = normalized.get("_point_id")
                if actual_id is None:
                    continue
                identity = str(actual_id)
                result_by_id.setdefault(identity, normalized)

        return [
            result_by_id[str(point_id)]
            for point_id in ordered_ids
            if str(point_id) in result_by_id
        ]

    def search_grouped(
        self,
        query_vector: np.ndarray,
        *,
        group_by: str = "video_id",
        top_k_groups: int = 300,
        group_size: int = 1,
        filters: Optional[dict] = None,
        with_vectors: bool = False,
        with_payload: bool = True,
    ) -> list[dict[str, Any]]:
        """Search nearest frames grouped by one canonical payload field.

        Current Qdrant clients use ``query_points_groups``.  A deterministic
        client-side fallback preserves offline fakes and older compatible
        clients without changing score semantics.
        """

        if not isinstance(group_by, str) or not group_by.strip():
            raise ValueError("group_by must be a non-empty string")
        if top_k_groups < 1 or group_size < 1:
            raise ValueError("top_k_groups and group_size must be positive")
        vector = np.asarray(query_vector)
        if vector.ndim != 1 or vector.shape[0] != self.vector_size:
            raise ValueError(
                f"query_vector must have shape ({self.vector_size},); received {vector.shape}"
            )
        if not np.issubdtype(vector.dtype, np.number) or np.issubdtype(
            vector.dtype, np.complexfloating
        ):
            raise TypeError("query_vector must contain numeric values")
        if not np.all(np.isfinite(vector)):
            raise ValueError("query_vector must not contain NaN or infinite values")

        client = self._get_client()
        grouped_query = getattr(client, "query_points_groups", None)
        if callable(grouped_query):
            options = {}
            if self._search_params is not None:
                options["search_params"] = self._search_params
            response = grouped_query(
                collection_name=self.collection_name,
                query=vector.astype(np.float32, copy=False).tolist(),
                group_by=group_by,
                limit=top_k_groups,
                group_size=group_size,
                query_filter=self._build_filter(filters),
                with_payload=with_payload,
                with_vectors=with_vectors,
                **options,
            )
            groups = (
                response.get("groups", ())
                if isinstance(response, Mapping)
                else getattr(response, "groups", response)
            )
            results: list[dict[str, Any]] = []
            for group in groups:
                raw_hits = (
                    group.get("hits", ())
                    if isinstance(group, Mapping)
                    else getattr(group, "hits", ())
                )
                hits = [self._normalized_hit(hit, with_vector=with_vectors) for hit in raw_hits]
                if not hits:
                    continue
                raw_id = (
                    group.get("id") if isinstance(group, Mapping) else getattr(group, "id", None)
                )
                group_id = raw_id if raw_id is not None else hits[0]["payload"].get(group_by)
                if group_id is None:
                    continue
                hits.sort(key=lambda item: (-float(item["score"]), str(item["id"])))
                results.append(
                    {
                        "group_id": str(group_id),
                        "score": float(hits[0]["score"]),
                        "hits": hits,
                    }
                )
            results.sort(key=lambda item: (-float(item["score"]), str(item["group_id"])))
            return results[:top_k_groups]

        hits = self.search(
            vector,
            top_k=top_k_groups * group_size,
            filters=filters,
        )
        grouped: dict[str, list[dict[str, Any]]] = {}
        for hit in hits:
            group_id = hit["payload"].get(group_by)
            if group_id is None:
                continue
            grouped.setdefault(str(group_id), []).append(hit)
        results = []
        for group_id, group_hits in grouped.items():
            group_hits.sort(key=lambda item: (-float(item["score"]), str(item["id"])))
            retained = group_hits[:group_size]
            results.append(
                {
                    "group_id": group_id,
                    "score": float(retained[0]["score"]),
                    "hits": retained,
                }
            )
        results.sort(key=lambda item: (-float(item["score"]), str(item["group_id"])))
        return results[:top_k_groups]

    def grouped_search(self, *args: Any, **kwargs: Any) -> list[dict[str, Any]]:
        """Compatibility alias for :meth:`search_grouped`."""

        return self.search_grouped(*args, **kwargs)

    def count(self, filters: Optional[dict[str, Any]] = None) -> int:
        """Return an exact total, optionally scoped by canonical payload filters."""
        result = self._get_client().count(
            collection_name=self.collection_name,
            count_filter=self._build_filter(filters),
            exact=True,
        )
        if isinstance(result, Mapping):
            return int(result["count"])
        if hasattr(result, "count"):
            return int(result.count)
        return int(result)

    def iter_payloads(
        self,
        filters: Optional[dict[str, Any]] = None,
        *,
        batch_size: int = 256,
    ) -> Iterator[dict[str, Any]]:
        """Stream payloads exactly, following Qdrant scroll pagination."""

        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        client = self._get_client()
        offset: Any = None
        while True:
            response = client.scroll(
                collection_name=self.collection_name,
                scroll_filter=self._build_filter(filters),
                limit=batch_size,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            if isinstance(response, tuple):
                points, next_offset = response
            else:
                points = getattr(response, "points", response)
                next_offset = getattr(response, "next_page_offset", None)
            for point in points:
                yield dict(getattr(point, "payload", None) or {})
            if next_offset is None:
                break
            offset = next_offset

    def iter_points_with_vectors(
        self,
        filters: Optional[dict[str, Any]] = None,
        *,
        batch_size: int = 256,
    ) -> Iterator[dict[str, Any]]:
        """Stream exact point identity, payload, and vectors with pagination."""

        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        client = self._get_client()
        offset: Any = None
        while True:
            response = client.scroll(
                collection_name=self.collection_name,
                scroll_filter=self._build_filter(filters),
                limit=batch_size,
                offset=offset,
                with_payload=True,
                with_vectors=True,
            )
            if isinstance(response, tuple):
                points, next_offset = response
            else:
                points = getattr(response, "points", response)
                next_offset = getattr(response, "next_page_offset", None)
            for point in points:
                payload = dict(
                    (
                        point.get("payload")
                        if isinstance(point, Mapping)
                        else getattr(point, "payload", None)
                    )
                    or {}
                )
                point_id = (
                    point.get("id") if isinstance(point, Mapping) else getattr(point, "id", None)
                )
                vector = (
                    point.get("vector")
                    if isinstance(point, Mapping)
                    else getattr(point, "vector", None)
                )
                if isinstance(vector, Mapping):
                    if len(vector) != 1:
                        raise ValueError("point has ambiguous named vectors")
                    vector = next(iter(vector.values()))
                yield {
                    "id": str(payload.get("external_id", point_id)),
                    "payload": payload,
                    "vector": vector,
                }
            if next_offset is None:
                break
            offset = next_offset

    def iter_point_batches_with_vectors(
        self,
        filters: Optional[dict[str, Any]] = None,
        *,
        batch_size: int = 16_384,
    ) -> Iterator[VectorPointBatch]:
        """Stream contiguous vector pages without per-point adapter objects."""

        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        client = self._get_client()
        offset: Any = None
        while True:
            response = client.scroll(
                collection_name=self.collection_name,
                scroll_filter=self._build_filter(filters),
                limit=batch_size,
                offset=offset,
                with_payload=list(_TRAJECTORY_PAYLOAD_FIELDS) + (
                    ["trake_eligible", "keyframe_ordinal", "shot_id"]
                    if isinstance(filters, dict) and filters.get("batch_id") == "aic26-b2" else []
                ),
                with_vectors=True,
            )
            if isinstance(response, tuple):
                points, next_offset = response
            else:
                points = getattr(response, "points", response)
                next_offset = getattr(response, "next_page_offset", None)
            point_ids: list[Any] = []
            payloads: list[Mapping[str, Any]] = []
            raw_vectors: list[Any] = []
            source_point_count = 0
            for point in points:
                source_point_count += 1
                payload = (
                    point.get("payload", {})
                    if isinstance(point, Mapping)
                    else getattr(point, "payload", None) or {}
                )
                vector = (
                    point.get("vector")
                    if isinstance(point, Mapping)
                    else getattr(point, "vector", None)
                )
                if isinstance(vector, Mapping):
                    vector = next(iter(vector.values())) if len(vector) == 1 else None
                try:
                    vector_length = len(vector)  # type: ignore[arg-type]
                except TypeError:
                    continue
                if vector_length != self.vector_size:
                    continue
                point_id = (
                    point.get("id") if isinstance(point, Mapping) else getattr(point, "id", None)
                )
                point_ids.append(point_id)
                payloads.append(payload)
                raw_vectors.append(vector)
            matrix = np.empty((0, self.vector_size), dtype=np.float32)
            if raw_vectors:
                try:
                    matrix = np.asarray(raw_vectors, dtype=np.float32)
                except (TypeError, ValueError):
                    valid_ids: list[Any] = []
                    valid_payloads: list[Mapping[str, Any]] = []
                    valid_rows: list[np.ndarray] = []
                    for point_id, payload, raw_vector in zip(
                        point_ids, payloads, raw_vectors, strict=True
                    ):
                        try:
                            row = np.asarray(raw_vector, dtype=np.float32)
                        except (TypeError, ValueError):
                            continue
                        if row.shape != (self.vector_size,):
                            continue
                        valid_ids.append(point_id)
                        valid_payloads.append(payload)
                        valid_rows.append(row)
                    point_ids = valid_ids
                    payloads = valid_payloads
                    matrix = (
                        np.stack(valid_rows)
                        if valid_rows
                        else np.empty((0, self.vector_size), dtype=np.float32)
                    )
            if matrix.shape != (len(payloads), self.vector_size):
                point_ids = []
                payloads = []
                matrix = np.empty((0, self.vector_size), dtype=np.float32)
            # Empty/all-invalid pages still carry the physical source count so
            # cache fingerprints and status snapshots cannot silently undercount.
            yield VectorPointBatch(
                point_ids=tuple(point_ids),
                payloads=tuple(payloads),
                vectors=np.ascontiguousarray(matrix),
                source_point_count=source_point_count,
            )
            if next_offset is None:
                break
            offset = next_offset

    def vectors_for_frames(
        self,
        frame_keys: list[tuple[str, int]] | tuple[tuple[str, int], ...],
        *,
        batch_id: str | None = None,
        coordinate: str = "source_frame_idx",
    ) -> np.ndarray:
        """Fetch vectors by canonical payload identity for Rocchio feedback.

        A missing frame or an identity duplicated across batches is rejected;
        callers may pass ``batch_id`` to disambiguate a multi-batch collection.
        """

        if coordinate not in {"source_frame_idx", "keyframe_ordinal"}:
            raise ValueError("unsupported feedback coordinate")
        if (batch_id == "aic26-b2") != (coordinate == "keyframe_ordinal"):
            raise ValueError("B02 feedback requires explicit ordinal identity")
        client = self._get_client()
        rows: list[np.ndarray] = []
        for video_id, source_frame_idx in frame_keys:
            filters: dict[str, Any] = {
                "video_id": video_id,
                coordinate: int(source_frame_idx),
            }
            if batch_id is not None:
                filters["batch_id"] = batch_id
            response = client.scroll(
                collection_name=self.collection_name,
                scroll_filter=self._build_filter(filters),
                limit=2,
                with_payload=True,
                with_vectors=True,
            )
            points = (
                response[0]
                if isinstance(response, tuple)
                else getattr(response, "points", response)
            )
            if len(points) != 1:
                reason = "missing" if not points else "ambiguous across batches"
                raise ValueError(f"feedback frame {video_id}:{source_frame_idx} is {reason}")
            vector = getattr(points[0], "vector", None)
            if isinstance(vector, Mapping):
                if len(vector) != 1:
                    raise ValueError("feedback point has ambiguous named vectors")
                vector = next(iter(vector.values()))
            row = np.asarray(vector, dtype=np.float32)
            if row.shape != (self.vector_size,):
                raise ValueError("feedback point has an incompatible vector dimension")
            rows.append(row)
        if not rows:
            return np.empty((0, self.vector_size), dtype=np.float32)
        return np.stack(rows)


class BatchVectorStore:
    """Route one logical channel across batch-qualified Qdrant collections.

    The wrapper intentionally exposes only retrieval and explicit ``for_batch``
    binding.  Mutating ingestion operations must bind a batch first, preventing
    writes to a global or accidentally selected collection.
    """

    def __init__(
        self,
        *,
        url: str,
        collection_template: str,
        collection_overrides: Mapping[str, str] | None = None,
        readable_batches: set[str] | frozenset[str] | None = None,
        vector_size: int,
        distance: str = "Cosine",
        api_key: Optional[str] = None,
        prefer_grpc: bool = False,
        grpc_port: int | None = None,
        batch_storage: Mapping[str, Any] | None = None,
        vbs_scope: bool | None = None,
        timeout_seconds: int | None = None,
        vbs_search: Mapping[str, Any] | None = None,
    ) -> None:
        # Validate the template independently of any real batch.
        batch_collection_name(collection_template, "validation")
        _validate_grpc_transport(prefer_grpc=prefer_grpc, grpc_port=grpc_port)
        self.url = url
        self.collection_template = collection_template
        self.collection_name = collection_template
        self.collection_overrides = dict(collection_overrides or {})
        self.readable_batches = (
            None if readable_batches is None else frozenset(readable_batches)
        )
        if self.readable_batches is not None:
            for batch_id in self.readable_batches:
                collection_batch_token(batch_id)
        if len(set(self.collection_overrides.values())) != len(self.collection_overrides):
            raise ValueError("collection overrides must bind distinct physical collections")
        for batch_id, name in self.collection_overrides.items():
            collection_batch_token(batch_id)
            if not name or len(name) > 255 or not _SAFE_COLLECTION_COMPONENT.fullmatch(name):
                raise ValueError(f"invalid Qdrant collection override: {name!r}")
        self.vector_size = vector_size
        self.distance = distance
        self.api_key = api_key
        self.prefer_grpc = prefer_grpc
        self.grpc_port = grpc_port
        self.batch_storage = dict(batch_storage or {})
        self.vbs_scope = vbs_scope
        self.vbs_search = vbs_search
        self.timeout_seconds = timeout_seconds
        self._client: Any = None
        self._client_lock = RLock()

    def _store(self, collection_name: str, *, batch_id: str | None = None) -> VectorStore:
        storage_opts = (
            qdrant_collection_storage_options({"batch_storage": self.batch_storage}, batch_id)
            if self.batch_storage and batch_id
            else {}
        )
        is_vbs = self.vbs_scope
        if is_vbs is None and self.vbs_search:
            # Shared instances can return both AIC and VBS names in the same listing.
            prefix = self.collection_template.partition(_BATCH_PLACEHOLDER)[0]
            token = batch_id or next(
                (b for b, name in self.collection_overrides.items() if name == collection_name),
                collection_name.removeprefix(prefix),
            )
            is_vbs = token.startswith("vbs-")
        store = VectorStore(
            url=self.url,
            api_key=self.api_key,
            collection_name=collection_name,
            vector_size=self.vector_size,
            distance=self.distance,
            prefer_grpc=self.prefer_grpc,
            grpc_port=self.grpc_port,
            timeout_seconds=self.timeout_seconds,
            vbs_search=self.vbs_search if is_vbs else None,
            **storage_opts,
        )
        if self._client is not None:
            store._client = self._client
        return store

    def for_batch(self, batch_id: str) -> VectorStore:
        """Return a normal store bound to one physical batch collection."""

        return self._store(self._collection_for_batch(batch_id), batch_id=batch_id)

    def _collection_for_batch(self, batch_id: str) -> str:
        if self.vbs_scope is not None and batch_id.startswith("vbs-") != self.vbs_scope:
            raise ValueError("batch belongs to the other Qdrant instance")
        return self.collection_overrides.get(
            batch_id, batch_collection_name(self.collection_template, batch_id)
        )

    def _get_client(self) -> Any:
        if self._client is None:
            with self._client_lock:
                if self._client is None:
                    probe = self._store(batch_collection_name(self.collection_template, "probe"))
                    self._client = probe._get_client()
        return self._client

    def _listed_collection_names(self) -> list[str]:
        response = self._get_client().get_collections()
        collections = (
            response.get("collections", ())
            if isinstance(response, Mapping)
            else getattr(response, "collections", ())
        )
        names = []
        for item in collections:
            name = item.get("name") if isinstance(item, Mapping) else getattr(item, "name", None)
            if isinstance(name, str):
                names.append(name)
        return names

    def _discover_collection_names(self) -> list[str]:
        prefix, suffix = self.collection_template.split(_BATCH_PLACEHOLDER)
        names = [
            name for name in self._listed_collection_names()
            if name.startswith(prefix) and name.endswith(suffix)
        ]
        if self.vbs_scope is not None:
            # AIC may still contain the original VBS pilot after a non-destructive migration.
            names = [n for n in names if n[len(prefix):].startswith("vbs-") == self.vbs_scope]
        names.extend(
            name for batch, name in self.collection_overrides.items()
            if name not in names and (self.vbs_scope is None or batch.startswith("vbs-") == self.vbs_scope)
        )
        if self.readable_batches is not None:
            selected = {
                self._collection_for_batch(batch) for batch in self.readable_batches
                if self.vbs_scope is None or batch.startswith("vbs-") == self.vbs_scope
            }
            names = [name for name in names if name in selected]
        return sorted(names)

    @staticmethod
    def _requested_batches(filters: Optional[dict]) -> tuple[str, ...] | None:
        if not filters or "batch_id" not in filters:
            return None
        value = filters["batch_id"]
        if isinstance(value, (list, tuple, set, frozenset)):
            return tuple(str(item) for item in value)
        return (str(value),)

    def _selected_collection_names(self, filters: Optional[dict]) -> list[str]:
        batches = self._requested_batches(filters)
        if batches is None:
            return self._discover_collection_names()
        if self.readable_batches is not None:
            batches = tuple(batch for batch in batches if batch in self.readable_batches)
        return list(dict.fromkeys(self._collection_for_batch(batch) for batch in batches))

    def _search_selected(
        self,
        filters: Optional[dict],
        search: Callable[[VectorStore], list[dict]],
    ) -> list[dict]:
        """Optionally list local VBS collections once and overlap two reads, preserving ties."""
        client = self._get_client()
        names = self._selected_collection_names(filters)
        parallel = os.environ.get("AIC_VBS_QDRANT_WORKERS") == "2"
        if not (
            self.vbs_scope is True
            and len(names) > 1
            and self._requested_batches(filters) is not None
            and _is_literal_loopback_http(self.url)
            and (parallel or os.environ.get("AIC_VBS_QDRANT_LIST") == "1")
        ):
            hits = []
            for name in names:
                if client.collection_exists(collection_name=name):
                    hits.extend(search(self._store(name)))
            return hits

        # A new listing for each operation avoids stale state during ingestion.
        # Aliases may be searchable without appearing in the physical collection list.
        try:
            listed = (
                set(self._listed_collection_names())
                if callable(getattr(client, "get_collections", None)) else set()
            )
        except NotImplementedError:
            listed = set()
        available = [
            name for name in names if name in listed or client.collection_exists(collection_name=name)
        ]
        if not parallel or len(available) < 2:
            return [hit for name in available for hit in search(self._store(name))]

        # map yields results in input order, not completion order, and propagates errors.
        stores = [self._store(name) for name in available]
        with ThreadPoolExecutor(max_workers=2, thread_name_prefix="vbs-read") as pool:
            return [hit for part in pool.map(search, stores) for hit in part]

    def search(
        self,
        query_vector: np.ndarray,
        top_k: int = 100,
        filters: Optional[dict] = None,
        *,
        exact: bool = False,
    ) -> list[dict]:
        """Merge cosine scores across batches, optionally using exact search in each."""

        if top_k <= 0:
            raise ValueError("top_k must be positive")
        from src.retrieval.preview import frame_observer

        # Capture once on the request thread, including for parallel VBS reads.
        observer = frame_observer.get() if self.vbs_scope is True else None

        def read(store: VectorStore) -> list[dict]:
            if exact:
                part = store.search(query_vector, top_k, filters, exact=True)
            else:
                part = store.search(query_vector, top_k, filters)
            if observer is not None:
                observer(part)
            return part

        hits = self._search_selected(filters, read)
        hits.sort(key=lambda item: (-float(item.get("score", 0.0)), str(item.get("id", ""))))
        return hits[:top_k]

    def search_grouped(
        self,
        query_vector: np.ndarray,
        *,
        group_by: str = "video_id",
        top_k_groups: int = 300,
        group_size: int = 1,
        filters: Optional[dict] = None,
        with_vectors: bool = False,
        with_payload: bool = True,
    ) -> list[dict[str, Any]]:
        """Route a grouped search across the selected physical collections."""

        if top_k_groups < 1:
            raise ValueError("top_k_groups must be positive")
        groups = self._search_selected(
            filters,
            lambda store: store.search_grouped(
                query_vector,
                group_by=group_by,
                top_k_groups=top_k_groups,
                group_size=group_size,
                filters=filters,
                with_vectors=with_vectors,
                with_payload=with_payload,
            ),
        )
        groups.sort(key=lambda item: (-float(item["score"]), str(item["group_id"])))
        return groups[:top_k_groups]

    def grouped_search(self, *args: Any, **kwargs: Any) -> list[dict[str, Any]]:
        """Compatibility alias for :meth:`search_grouped`."""

        return self.search_grouped(*args, **kwargs)

    def retrieve_frame_vectors_by_id(
        self, external_ids: list[str], *, batch_id: str
    ) -> list[dict[str, Any]]:
        """Read up to 100 exact frame IDs in one batch without a collection scan."""
        if (
            not isinstance(batch_id, str)
            or not batch_id.strip()
            or (self.readable_batches is not None and batch_id not in self.readable_batches)
        ):
            raise ValueError("Unavailable frame vector batch")
        if (
            len(external_ids) > 100
            or any(not isinstance(i, str) or not i.startswith(f"{batch_id}:") for i in external_ids)
            or len(set(external_ids)) != len(external_ids)
        ):
            raise ValueError("Expected unique batch-qualified frame IDs")
        if not external_ids:
            return []
        store = self.for_batch(batch_id)
        store._client = self._get_client()
        points = store.retrieve_points_with_vectors([store._point_id(i) for i in external_ids])
        if [point["id"] for point in points] != external_ids:
            raise ValueError("Missing or mismatched frame vector")
        return points

    def retrieve_points_with_vectors(
        self,
        point_ids: list[Any] | tuple[Any, ...],
        *,
        filters: Optional[dict[str, Any]] = None,
        batch_size: int = 4_096,
    ) -> list[dict[str, Any]]:
        """Retrieve private point IDs from the selected batch collections."""

        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        if not point_ids:
            return []
        client = self._get_client()
        points: list[dict[str, Any]] = []
        for collection_name in self._selected_collection_names(filters):
            if not client.collection_exists(collection_name=collection_name):
                continue
            points.extend(
                self._store(collection_name).retrieve_points_with_vectors(
                    point_ids,
                    filters=filters,
                    batch_size=batch_size,
                )
            )
        return points

    def is_available(self, filters: Optional[dict] = None) -> bool:
        """Return whether a selected compatible collection contains points."""

        client = self._get_client()
        for name in self._selected_collection_names(filters):
            if not client.collection_exists(collection_name=name):
                continue
            store = self._store(name)
            # A full filtered count scales with the corpus. This gate needs
            # only one matching ID. Keep exact counts for coverage checks.
            if self.vbs_scope is True and callable(getattr(client, "scroll", None)):
                points, _ = client.scroll(
                    collection_name=name,
                    scroll_filter=store._build_filter(filters),
                    limit=1,
                    with_payload=False,
                    with_vectors=False,
                )
                if points:
                    return True
            elif store.count(filters) > 0:
                return True
        return False

    def count(self, filters: Optional[dict[str, Any]] = None) -> int:
        """Return the exact point count across selected batch collections."""

        client = self._get_client()
        total = 0
        for name in self._selected_collection_names(filters):
            if client.collection_exists(collection_name=name):
                total += self._store(name).count(filters)
        return total

    def vectors_for_frames(
        self,
        frame_keys: list[tuple[str, int]] | tuple[tuple[str, int], ...],
        *,
        batch_id: str | None = None,
        coordinate: str = "source_frame_idx",
    ) -> np.ndarray:
        """Fetch feedback vectors, rejecting missing or cross-batch ambiguity."""

        names = (
            [self._collection_for_batch(batch_id)]
            if batch_id is not None
            else self._discover_collection_names()
        )
        if batch_id is not None and self.readable_batches is not None:
            if batch_id not in self.readable_batches:
                raise ValueError(f"batch {batch_id!r} is not verified for this vector store")
        matches: list[np.ndarray] = []
        for name in names:
            if not self._get_client().collection_exists(collection_name=name):
                continue
            try:
                kwargs = {"coordinate": coordinate} if coordinate != "source_frame_idx" else {}
                matches.append(self._store(name).vectors_for_frames(frame_keys, batch_id=batch_id, **kwargs))
            except ValueError as error:
                if " is missing" not in str(error):
                    raise
        if len(matches) != 1:
            reason = "missing" if not matches else "ambiguous across batches"
            raise ValueError(f"feedback frames are {reason}")
        return matches[0]

    def iter_points_with_vectors(
        self,
        filters: Optional[dict[str, Any]] = None,
        *,
        batch_size: int = 256,
    ) -> Iterator[dict[str, Any]]:
        """Stream vectors from each selected, existing batch collection."""

        client = self._get_client()
        for collection_name in self._selected_collection_names(filters):
            if not client.collection_exists(collection_name=collection_name):
                continue
            yield from self._store(collection_name).iter_points_with_vectors(
                filters,
                batch_size=batch_size,
            )

    def iter_point_batches_with_vectors(
        self,
        filters: Optional[dict[str, Any]] = None,
        *,
        batch_size: int = 16_384,
    ) -> Iterator[VectorPointBatch]:
        """Stream contiguous vector pages from selected batch collections."""

        client = self._get_client()
        for collection_name in self._selected_collection_names(filters):
            if not client.collection_exists(collection_name=collection_name):
                continue
            yield from self._store(collection_name).iter_point_batches_with_vectors(
                filters,
                batch_size=batch_size,
            )
