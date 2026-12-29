"""Bounded HSV verification and Advanced Textual KIS reranking."""

from __future__ import annotations

import hashlib
import io
import threading
import time
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any

import numpy as np
from PIL import Image

from src.contracts import FrameRecord
from src.query.query_decomposer import (
    ColorConstraint,
    NegationConstraint,
    ObjectInstance,
)
from src.query.translator import QueryProcessing
from src.retrieval.batch_scope import VBS_BATCHES
from src.retrieval.fusion import canonical_key
from src.retrieval.hsv_index import CENTER_BOX, HSV_VERSION, HSVIndex, fresh_resolver
from src.retrieval.qa_media import CanonicalImageResolver, ImageResolver
from src.retrieval.spatial_graph import (
    SpatialGraphMatch,
    SpatialOntologyConfig,
    class_aware_nms,
    forbidden_object_matches,
    iou,
    match_spatial_graph,
)
from src.retrieval.spatial_rerank import (
    FrameRepository,
    ObjectDetection,
    ObjectEvidence,
    OrganizerObjectArchive,
    labels_compatible,
    labels_positive_compatible,
    spatial_constraint_score,
)

_Box = tuple[float, float, float, float] | None
_Job = tuple[FrameRecord, _Box]
_Descriptors = dict[_Box, tuple[dict[str, float], bool]]


class _ColorWaitError(Exception):
    """A query could not obtain the complete set of descriptors in time."""


class HSVColorVerifier:
    """Compute all supported color ratios once per frame/ROI in a bounded LRU."""

    def __init__(
        self,
        resolver: ImageResolver,
        *,
        max_entries: int = 512,
        max_cache_bytes: int = 16 * 1024 * 1024,
        index: HSVIndex | None = None,
    ) -> None:
        if min(max_entries, max_cache_bytes) < 1:
            raise ValueError("color cache bounds must be positive")
        self.resolver = resolver
        self.index = index
        self.max_entries = int(max_entries)
        self.max_cache_bytes = int(max_cache_bytes)
        self._guard = threading.RLock()
        self._cache: OrderedDict[str, tuple[dict[str, float], int]] = OrderedDict()
        self._cache_bytes = 0
        self._cache_hits = 0
        self._cache_misses = 0
        self._request = threading.local()
        self._pool: ThreadPoolExecutor | None = None
        self._loading: dict[_Job, Future[_Descriptors]] = {}

    def begin_request(self) -> None:
        """At most eight decoded frames, shared by ROIs within this thread's request."""
        self._request.images = OrderedDict()
        self._request.resolve_ms = 0.0
        self._request.pairs = None
        self._request.revisions = {}
        self._request.index_stats = {}
        self._request.fallback_resolver = None
        self._request.deadline = None
        self._request.jobs = {}
        self._request.busy = False

    def close(self, *, wait: bool = False) -> None:
        """Cancel queued reads. A running filesystem read cannot be interrupted."""
        with self._guard:
            pool, self._pool = self._pool, None
        if pool is not None:
            pool.shutdown(wait=wait, cancel_futures=True)

    @staticmethod
    def _revision(frame: FrameRecord) -> str:
        return (
            f"{frame.source_sha256}:{frame.extractor_version}:"
            f"{frame.batch_id}:{frame.video_id}:{frame.source_frame_idx}:{frame.image_uri}"
        )

    def _cache_key(self, revision: str, box: _Box) -> str:
        box_key = "full" if box is None else repr(box)
        return hashlib.sha256(f"{self.fingerprint}:{revision}:{box_key}".encode()).hexdigest()

    def _load(self, frame: FrameRecord, box: _Box) -> _Descriptors:
        # Worker-local decoded pixels never cross request threads. Only the bounded
        # descriptor cache is shared. A full-frame fallback also needs its center.
        self.begin_request()
        boxes = (None, CENTER_BOX) if box is None else (box,)
        return {region: self.ratios(frame, box=region) for region in boxes}

    def _schedule(self, job: _Job) -> Future[_Descriptors] | None:
        with self._guard:
            existing = self._loading.get(job)
            if existing is not None:
                if not existing.done():
                    return existing
                # A retry can reach us before the failed read's callback.
                del self._loading[job]
            if len(self._loading) >= self._request.capacity:
                return None
            if self._pool is None:
                self._pool = ThreadPoolExecutor(
                    max_workers=self._request.workers, thread_name_prefix="kis-color"
                )
            future = self._pool.submit(self._load, *job)
            self._loading[job] = future

            def release(done: Future[_Descriptors]) -> None:
                with self._guard:
                    if self._loading.get(job) is done:
                        del self._loading[job]

            future.add_done_callback(release)
            return future

    def prepare_local(
        self, frames: Sequence[FrameRecord], *, deadline: float, workers: int, capacity: int
    ) -> None:
        """Start known full-frame reads. Localized ROIs use the same limit on demand."""
        if self.index is not None or not isinstance(self.resolver, CanonicalImageResolver):
            return
        self._request.deadline = deadline
        self._request.workers = workers
        self._request.capacity = capacity
        for frame in frames:
            if time.perf_counter() > deadline:
                break
            revision = self._revision(frame)
            keys = (self._cache_key(revision, None), self._cache_key(revision, CENTER_BOX))
            with self._guard:
                if all(k in self._cache for k in keys):
                    continue
            job = (frame, None)
            future = self._schedule(job)
            if future is not None:
                self._request.jobs[job] = future

    def _wait(self, frame: FrameRecord, box: _Box) -> tuple[dict[str, float], bool]:
        job = (frame, None if box == CENTER_BOX else box)
        future = self._request.jobs.get(job)
        if future is None:
            future = self._schedule(job)
            if future is None:
                self._request.busy = True
                raise _ColorWaitError
            self._request.jobs[job] = future
        start = time.perf_counter()
        try:
            # On Windows, condition waits can round up by ~15 ms. Python 3.11
            # sleep uses a high-resolution timer. Leave time for wake-up,
            # merging scores and the final deadline check. When several images
            # remain, a single worker scheduling delay can cost another 5 ms.
            reserve = min(0.002, max(0, self._request.deadline - start) * 0.1)
            while not future.done():
                remaining = self._request.deadline - time.perf_counter()
                if remaining <= reserve or (
                    remaining <= 0.005
                    and any(
                        other is not future and not other.done()
                        for other in self._request.jobs.values()
                    )
                ):
                    raise _ColorWaitError
                time.sleep(min(remaining - reserve, 0.0005))
            return future.result()[box]
        finally:
            self._request.resolve_ms += (time.perf_counter() - start) * 1_000

    @property
    def busy(self) -> bool:
        return getattr(self._request, "busy", False)

    @property
    def index_stats(self) -> dict[str, int]:
        """Request-local frame counts, separate from the shared ROI cache."""
        return dict(getattr(self._request, "index_stats", {}))

    def prefetch(self, frames: Sequence[FrameRecord], *, deadline: float) -> None:
        """Read eligible fallback colors once, within the normal verification budget."""
        if self.index is None or not isinstance(self.resolver, CanonicalImageResolver):
            return
        requested = {
            (f.batch_id, f.video_id, f.source_frame_idx): f
            for f in frames if f.batch_id in VBS_BATCHES
        }
        hits = self.index.lookup(tuple(requested.values()), self.resolver, deadline=deadline)
        self._request.pairs = {requested[key]: pair for key, pair in hits.items()}
        self._request.index_stats = {
            "index_hits": len(hits),
            "index_misses": len(requested) - len(hits),
        }

    @property
    def request_resolve_ms(self) -> float:
        """Time spent resolving images or waiting on their background descriptors."""
        return getattr(self._request, "resolve_ms", 0.0)

    @property
    def fingerprint(self) -> str:
        resolver_value = str(getattr(self.resolver, "fingerprint", type(self.resolver).__name__))
        payload = (
            f"{HSV_VERSION}:{resolver_value}:{self.max_entries}:"
            f"{self.max_cache_bytes}"
        )
        if self.index is not None:
            payload += f":{self.index.fingerprint}:{self.index.path}:{self.index.max_bytes}"
        return hashlib.sha256(payload.encode()).hexdigest()

    @property
    def diagnostics(self) -> dict[str, int]:
        with self._guard:
            return {
                "cache_entries": len(self._cache),
                "cache_bytes": self._cache_bytes,
                "cache_hits": self._cache_hits,
                "cache_misses": self._cache_misses,
                **self.index_stats,
            }

    @staticmethod
    def _descriptor(hsv: np.ndarray) -> dict[str, float]:
        """Count all eight colors using shared, contiguous HSV planes."""
        if hsv.size == 0:
            raise ValueError("empty color region")
        hue, saturation, value = np.ascontiguousarray(hsv.transpose(2, 0, 1))
        saturated = (saturation >= 70) & (value >= 45)

        def ratio(mask: np.ndarray) -> float:
            return float(np.count_nonzero(mask) / hue.size)

        return {
            "red": ratio(saturated & ((hue <= 12) | (hue >= 244))),
            "blue": ratio(saturated & (hue >= 125) & (hue <= 180)),
            "yellow": ratio(saturated & (hue >= 24) & (hue <= 48)),
            "green": ratio(saturated & (hue >= 50) & (hue <= 112)),
            "black": ratio(value <= 55),
            "white": ratio((value >= 205) & (saturation <= 50)),
            "pink": ratio((saturation >= 45) & (value >= 90) & (hue >= 221) & (hue <= 243)),
            "purple": ratio(saturated & (hue >= 181) & (hue <= 220)),
        }

    @staticmethod
    def _crop(
        image: Image.Image,
        box: tuple[float, float, float, float] | None,
    ) -> Image.Image:
        if box is None:
            return image
        ymin, xmin, ymax, xmax = box
        width, height = image.size
        left = max(0, min(width - 1, int(xmin * width)))
        upper = max(0, min(height - 1, int(ymin * height)))
        right = max(left + 1, min(width, int(np.ceil(xmax * width))))
        lower = max(upper + 1, min(height, int(np.ceil(ymax * height))))
        return image.crop((left, upper, right, lower))

    def ratios(
        self,
        frame: FrameRecord,
        *,
        box: tuple[float, float, float, float] | None,
    ) -> tuple[dict[str, float], bool]:
        frame_revision = self._revision(frame)
        indexed = (
            self.index is not None
            and isinstance(self.resolver, CanonicalImageResolver)
            and frame.batch_id in VBS_BATCHES
            and "://" not in frame.image_uri
        )
        if indexed:
            if box is None or box == CENTER_BOX:
                pairs = getattr(self._request, "pairs", None)
                if pairs is None:
                    pair = self.index.lookup((frame,), self.resolver).get(
                        (frame.batch_id, frame.video_id, frame.source_frame_idx)
                    )
                else:
                    pair = pairs.get(frame)
                if pair is not None:
                    return dict(pair.full if box is None else pair.center), True
            # Misses and arbitrary ROIs must not see an older descriptor or
            # decoded image from the same URI after a file replacement.
            revisions = getattr(self._request, "revisions", {})
            if frame not in revisions:
                revisions[frame] = self.index.revision(frame, self.resolver)
            frame_revision = revisions[frame].hex()
        key = self._cache_key(frame_revision, box)
        timed = (
            getattr(self._request, "deadline", None) is not None
            and frame.batch_id in VBS_BATCHES and "://" not in frame.image_uri
        )
        with self._guard:
            cached = self._cache.pop(key, None)
            if cached is not None:
                self._cache[key] = cached
                self._cache_hits += 1
                return dict(cached[0]), True
            if not timed:
                self._cache_misses += 1
        if timed:
            return self._wait(frame, box)

        images = getattr(self._request, "images", None)
        image = images.pop(frame_revision, None) if images is not None else None
        if image is None:
            started = time.perf_counter()
            try:
                resolver = self.resolver
                if indexed:
                    resolver = getattr(self._request, "fallback_resolver", None)
                    if resolver is None:
                        resolver = fresh_resolver(self.resolver)
                        if images is not None:
                            self._request.fallback_resolver = resolver
                resolved = resolver.resolve(frame)
            finally:
                if images is not None:
                    self._request.resolve_ms += (time.perf_counter() - started) * 1_000
            with Image.open(io.BytesIO(resolved.data)) as source:
                image = source.convert("RGB")
        # A full-frame fallback is followed by a center crop. HSV conversion
        # is pixelwise, so the crop can reuse the same converted pixels.
        if box is None and image.mode != "HSV":
            image = image.convert("HSV")
        if images is not None and image.width * image.height <= 1024 * 1024:
            if len(images) >= 8:
                images.popitem(last=False)
            images[frame_revision] = image
        region = self._crop(image, box)
        if region.mode != "HSV":
            region = region.convert("HSV")
        descriptor = self._descriptor(np.asarray(region, dtype=np.uint8))
        size = 512
        with self._guard:
            prior = self._cache.pop(key, None)
            if prior is not None:
                self._cache_bytes -= prior[1]
            self._cache[key] = (dict(descriptor), size)
            self._cache_bytes += size
            while self._cache and (
                len(self._cache) > self.max_entries
                or self._cache_bytes > self.max_cache_bytes
            ):
                _old_key, (_old_value, old_size) = self._cache.popitem(last=False)
                self._cache_bytes -= old_size
        return descriptor, False

    def ratio(
        self,
        frame: FrameRecord,
        color: str,
        *,
        box: tuple[float, float, float, float] | None,
    ) -> tuple[float, bool]:
        descriptor, cache_hit = self.ratios(frame, box=box)
        if color not in descriptor:
            raise ValueError("unsupported color constraint")
        return descriptor[color], cache_hit


class AdvancedKISReranker:
    """Verify absolute/relative spatial, color binding, and negation evidence."""

    def __init__(
        self,
        repository: FrameRepository,
        object_archive: OrganizerObjectArchive,
        color_verifier: HSVColorVerifier,
        *,
        spatial_depth: int = 100,
        color_depth: int = 12,
        spatial_beta: float = 0.35,
        color_absent_multiplier: float = 0.65,
        color_workers: int = 2,
        relation_beta: float = 0.40,
        strict_color_threshold: float = 0.12,
        strict_color_beta: float = 0.25,
        strict_mismatch_multiplier: float = 0.10,
        negation_confidence_threshold: float = 0.60,
        negation_multiplier: float = 0.10,
        spatial_ontology: SpatialOntologyConfig | None = None,
        verification_budget_ms: float = 20.0,
    ) -> None:
        if not 1 <= spatial_depth <= 100 or not 1 <= color_depth <= spatial_depth:
            raise ValueError("advanced KIS depths are invalid")
        for name, value in (
            ("spatial_beta", spatial_beta),
            ("relation_beta", relation_beta),
            ("strict_color_beta", strict_color_beta),
        ):
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be between zero and one")
        for name, value in (
            ("color_absent_multiplier", color_absent_multiplier),
            ("strict_mismatch_multiplier", strict_mismatch_multiplier),
            ("negation_multiplier", negation_multiplier),
        ):
            if not 0.0 < value <= 1.0:
                raise ValueError(f"{name} must be in (0, 1]")
        if not 0.0 < strict_color_threshold <= 1.0:
            raise ValueError("strict_color_threshold must be in (0, 1]")
        if not 0.0 <= negation_confidence_threshold <= 1.0:
            raise ValueError("negation confidence threshold must be in [0, 1]")
        if not 1 <= color_workers <= 2:
            raise ValueError("color_workers must be one or two")
        if not 0 < verification_budget_ms <= 5_000:
            raise ValueError("verification_budget_ms must be in (0, 5000]")
        self.repository = repository
        self.object_archive = object_archive
        self.color_verifier = color_verifier
        self.spatial_depth = int(spatial_depth)
        self.color_depth = int(color_depth)
        self.spatial_beta = float(spatial_beta)
        self.color_absent_multiplier = float(color_absent_multiplier)
        self.color_workers = int(color_workers)
        self.relation_beta = float(relation_beta)
        self.strict_color_threshold = float(strict_color_threshold)
        self.strict_color_beta = float(strict_color_beta)
        self.strict_mismatch_multiplier = float(strict_mismatch_multiplier)
        self.negation_confidence_threshold = float(negation_confidence_threshold)
        self.negation_multiplier = float(negation_multiplier)
        self.spatial_ontology = spatial_ontology or SpatialOntologyConfig()
        self.verification_budget_ms = float(verification_budget_ms)
        self._state = threading.local()

    @property
    def fingerprint(self) -> str:
        return hashlib.sha256(
            (
                f"advanced-kis-v7-bounded-color:{self.object_archive.fingerprint}:"
                f"{self.color_verifier.fingerprint}:{self.spatial_depth}:{self.color_depth}:"
                f"{self.spatial_beta}:{self.color_absent_multiplier}:{self.relation_beta}:"
                f"{self.strict_color_threshold}:{self.strict_color_beta}:"
                f"{self.strict_mismatch_multiplier}:{self.negation_confidence_threshold}:"
                f"{self.negation_multiplier}:{self.spatial_ontology!r}:"
                f"{self.verification_budget_ms}:{self.color_workers}"
            ).encode()
        ).hexdigest()

    @property
    def last_diagnostics(self) -> dict[str, Any]:
        return dict(getattr(self._state, "diagnostics", {}))

    @staticmethod
    def _batch_id(item: Mapping[str, Any]) -> str | None:
        payload = item.get("payload")
        source = payload if isinstance(payload, Mapping) else item
        value = source.get("batch_id")
        return value if isinstance(value, str) and value else None

    def _frame(self, item: Mapping[str, Any]) -> FrameRecord | None:
        batch_id = self._batch_id(item)
        if batch_id is None:
            return None
        try:
            video_id, source_frame_idx = canonical_key(item)
            return self.repository.get_frame(batch_id, video_id, source_frame_idx)
        except (KeyError, TypeError, ValueError):
            return None

    @staticmethod
    def _best_box(
        constraint: ColorConstraint | NegationConstraint,
        evidence: ObjectEvidence,
        graph_match: SpatialGraphMatch | None = None,
    ) -> tuple[float, float, float, float] | None:
        node_id = getattr(constraint, "node_id", None)
        assigned = graph_match.detection_for(node_id) if graph_match is not None else None
        if assigned is not None:
            return assigned.box
        if constraint.subject is None or evidence.state != "ready":
            return None
        matching = [
            value
            for value in evidence.detections
            if labels_compatible(constraint.subject, value.label)
        ]
        return max(matching, key=lambda value: value.confidence).box if matching else None

    def _needs_fallback(
        self,
        colors: Sequence[ColorConstraint],
        instances: Mapping[str, ObjectInstance],
        evidence: ObjectEvidence,
        graph_match: SpatialGraphMatch | None,
    ) -> bool:
        """An unrelated detection alone cannot localize the requested subject."""
        if not evidence.detections:
            return True
        for constraint in colors:
            instance = instances.get(constraint.node_id or "")
            if instance is None:
                if self._best_box(constraint, evidence, graph_match) is None:
                    return True
            elif not any(
                labels_positive_compatible(instance.canonical_label, detection.label)
                for detection in evidence.detections
            ):
                return True
        # Potentially matched detections still require the normal assignment
        # and exact ROI verification. A partial assignment can fall back later.
        return False

    def _assign_instance_detections(
        self,
        constraints: Sequence[ColorConstraint],
        instances: Sequence[ObjectInstance],
        evidence: ObjectEvidence,
        graph_match: SpatialGraphMatch | None,
    ) -> dict[str, tuple[ObjectDetection, bool]]:
        """Return a bounded maximum-cardinality one-to-one instance assignment."""

        if evidence.state != "ready":
            return {}
        instance_by_id = {value.instance_id: value for value in instances}
        node_ids = tuple(
            dict.fromkeys(
                value.node_id
                for value in constraints
                if value.bound and value.node_id and value.node_id in instance_by_id
            )
        )
        if not node_ids:
            return {}

        candidates: dict[str, tuple[tuple[int, ObjectDetection, bool], ...]] = {}
        for node_id in node_ids:
            instance = instance_by_id[node_id]
            assigned = graph_match.detection_for(node_id) if graph_match is not None else None
            matches: list[tuple[int, ObjectDetection, bool]] = []
            for index, detection in enumerate(evidence.detections):
                if assigned is not None and detection.box != assigned.box:
                    continue
                if not labels_positive_compatible(
                    instance.canonical_label,
                    detection.label,
                ):
                    continue
                matches.append(
                    (
                        index,
                        detection,
                        labels_compatible(instance.label, detection.label),
                    )
                )
            matches.sort(
                key=lambda value: (
                    not value[2],
                    -float(value[1].confidence),
                    value[1].label.casefold(),
                    value[1].box,
                    value[0],
                )
            )
            candidates[node_id] = tuple(
                matches[: self.spatial_ontology.max_detections_per_node]
            )

        states: list[
            tuple[dict[str, tuple[int, ObjectDetection, bool]], frozenset[int]]
        ] = [({}, frozenset())]
        for node_id in node_ids:
            expanded = list(states)
            for selected, used in states:
                for detection_index, detection, exact in candidates[node_id]:
                    if detection_index in used:
                        continue
                    if any(
                        iou(detection.box, previous[1].box)
                        > self.spatial_ontology.nms_iou_threshold
                        for previous in selected.values()
                    ):
                        continue
                    updated = dict(selected)
                    updated[node_id] = (detection_index, detection, exact)
                    expanded.append((updated, used | {detection_index}))

            def state_key(
                value: tuple[
                    dict[str, tuple[int, ObjectDetection, bool]],
                    frozenset[int],
                ],
            ) -> tuple[object, ...]:
                selected = value[0]
                return (
                    -len(selected),
                    -sum(item[2] for item in selected.values()),
                    -sum(float(item[1].confidence) for item in selected.values()),
                    tuple(
                        (
                            key,
                            item[1].label.casefold(),
                            item[1].box,
                        )
                        for key, item in sorted(selected.items())
                    ),
                )

            expanded.sort(key=state_key)
            states = expanded[: self.spatial_ontology.beam_width]

        best = states[0][0] if states else {}
        return {
            node_id: (value[1], value[2])
            for node_id, value in best.items()
        }

    @staticmethod
    def _sort(values: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
        return sorted(
            values,
            key=lambda item: (
                -float(item.get("score", 0.0)),
                str(item.get("video_id", "")),
                int(item.get("source_frame_idx", 0)),
            ),
        )

    def _prefetch_positions(
        self,
        head: list[dict[str, Any]],
        identities: Sequence[tuple[str | None, str, int]],
        *,
        color_requested: bool,
    ) -> list[int]:
        """Keep every possible source of object and color evidence."""
        if type(self.object_archive) is not OrganizerObjectArchive:
            # Custom providers may implement cross-batch lookups.
            return list(range(len(head)))
        positions = []
        fixed = []
        for index, item in enumerate(head):
            if identities[index][0] == self.object_archive.batch_id:
                positions.append(index)
            elif color_requested:
                fixed.append(item)
        if fixed:
            # Other batches cannot gain or lose points before the color pass.
            # Even if every object-backed row falls below them, only their
            # best color_depth rows can reach it. Use the same tie-breaker.
            selected = {id(item) for item in self._sort(fixed)[: self.color_depth]}
            positions.extend(i for i, item in enumerate(head) if id(item) in selected)
        return positions

    @staticmethod
    def _apply_penalty(
        output: dict[str, Any],
        multiplier: float,
        *,
        field: str,
    ) -> None:
        if output.get(field):
            return
        output["score"] = float(output.get("score", 0.0)) * multiplier
        output[field] = True

    @staticmethod
    def _apply_rank_calibrated_delta(
        output: dict[str, Any],
        delta_ratio: float,
        *,
        field: str,
    ) -> None:
        """Blend bounded evidence additively relative to the Stage-1 score."""

        if output.get(field):
            return
        base_score = float(output.get("score", 0.0))
        delta = base_score * float(delta_ratio)
        output["score"] = max(0.0, base_score + delta)
        output[field] = True
        output[f"{field}_delta"] = delta

    def _deadline_fallback(
        self,
        stage1: list[dict[str, Any]],
        *,
        started: float,
        phase: str,
        processed_candidates: int,
    ) -> list[dict[str, Any]]:
        """Discard partial Tier-2 mutations and return the untouched Stage-1 order."""

        self._state.diagnostics = {
            "state": "deadline_exceeded",
            "verification_latency_ms": self._verification_elapsed(),
            "stage_timings_ms": dict(getattr(self._state, "stage_timings_ms", {})),
            "precision_profile": "automatic",
            "deadline_budget_ms": self.verification_budget_ms,
            "deadline_phase": phase,
            "processed_candidate_count": processed_candidates,
            "prefetch_latency_ms": round(
                float(getattr(self._state, "prefetch_latency_ms", 0.0)),
                3,
            ),
            "spatial_candidates": 0,
            "relation_candidates": 0,
            "negation_candidates": 0,
            "color_candidates": 0,
            "total_latency_ms": round(
                max(0.0, (time.perf_counter() - started) * 1_000),
                3,
            ),
        }
        if isinstance(self.color_verifier, HSVColorVerifier) and self.color_verifier.index_stats:
            self._state.diagnostics["color_cache"] = self.color_verifier.index_stats
        return stage1

    def _verification_elapsed(self) -> float:
        """Report only the interval covered by the cooperative deadline."""
        return round((time.perf_counter() - self._state.verification_started) * 1000, 3)

    def _verify_colors(
        self,
        item: dict[str, Any],
        frame: FrameRecord | None,
        evidence: ObjectEvidence,
        constraints: Sequence[ColorConstraint],
        instances: Sequence[ObjectInstance],
        negations: Sequence[NegationConstraint],
        *,
        graph_match: SpatialGraphMatch | None,
        strict: bool,
        deadline: float,
    ) -> dict[str, Any] | None:
        output = dict(item)
        if frame is None:
            output["color_rerank_state"] = "inconclusive"
            return output

        states: list[dict[str, Any]] = []
        verified_positive_ratios: list[float] = []
        verified_mismatch = False
        forbidden_color_present = False
        fallback_box = CENTER_BOX
        instance_by_id = {value.instance_id: value for value in instances}
        assignments = self._assign_instance_detections(
            constraints,
            instances,
            evidence,
            graph_match,
        )
        required_nodes = {
            value.node_id
            for value in constraints
            if value.bound and value.node_id and value.node_id in instance_by_id
        }
        complete_exact_assignment = bool(required_nodes) and all(
            node_id in assignments and assignments[node_id][1]
            for node_id in required_nodes
        )

        for constraint in constraints:
            if time.perf_counter() > deadline:
                return None
            if not constraint.bound:
                states.append({"color": constraint.color, "state": "unbound"})
                continue
            assigned = assignments.get(constraint.node_id or "")
            matched_detection = assigned[0] if assigned is not None else None
            exact_class = assigned[1] if assigned is not None else False
            if matched_detection is not None:
                box = matched_detection.box
            elif constraint.node_id and constraint.node_id in instance_by_id:
                box = None
            else:
                box = self._best_box(constraint, evidence, graph_match)
                exact_class = box is not None
            if box is None and constraint.color in {"black", "white"}:
                states.append(
                    {
                        "color": constraint.color,
                        "subject": constraint.subject or "",
                        "state": "unlocalized",
                        "reason": "fallback_background_color_unsafe",
                    }
                )
                continue
            if box is None:
                try:
                    full_ratio, full_cache_hit = self.color_verifier.ratio(
                        frame,
                        constraint.color,
                        box=None,
                    )
                    if time.perf_counter() > deadline:
                        return None
                    center_ratio, center_cache_hit = self.color_verifier.ratio(
                        frame,
                        constraint.color,
                        box=fallback_box,
                    )
                except _ColorWaitError:
                    return None
                except Exception:
                    states.append(
                        {
                            "color": constraint.color,
                            "subject": constraint.subject or "",
                            "state": "unlocalized",
                            "reason": "fallback_color_unavailable",
                        }
                    )
                    continue
                ratio = max(full_ratio, center_ratio)
                present = ratio >= self.strict_color_threshold
                if present:
                    verified_positive_ratios.append(ratio)
                states.append(
                    {
                        "color": constraint.color,
                        "subject": constraint.subject or "",
                        "state": "present_fallback" if present else "unlocalized",
                        "scope": (
                            "center_3x3" if center_ratio >= full_ratio else "full_frame"
                        ),
                        "ratio": round(ratio, 5),
                        "full_frame_ratio": round(full_ratio, 5),
                        "center_3x3_ratio": round(center_ratio, 5),
                        "cache_hit": full_cache_hit and center_cache_hit,
                        "positive_only": True,
                        "reason": None if present else "fallback_mismatch_is_neutral",
                    }
                )
                continue
            try:
                ratio, cache_hit = self.color_verifier.ratio(
                    frame,
                    constraint.color,
                    box=box,
                )
            except _ColorWaitError:
                return None
            except Exception:
                states.append({"color": constraint.color, "state": "inconclusive"})
                continue
            threshold = self.strict_color_threshold if strict else 0.03
            present = ratio >= threshold
            mismatch_is_conclusive = (
                not required_nodes
                or (complete_exact_assignment and exact_class)
            )
            verified_mismatch = verified_mismatch or (
                not present and mismatch_is_conclusive
            )
            if present:
                verified_positive_ratios.append(ratio)
            states.append(
                {
                    "color": constraint.color,
                    "subject": constraint.subject or "",
                    "instance_id": constraint.node_id,
                    "state": (
                        "present"
                        if present
                        else "absent"
                        if mismatch_is_conclusive
                        else "inconclusive_mismatch"
                    ),
                    "scope": "roi" if box is not None else "full_frame",
                    "ratio": round(ratio, 5),
                    "cache_hit": cache_hit,
                    "matched_label": (
                        matched_detection.label if matched_detection is not None else None
                    ),
                    "exact_class": exact_class,
                    "positive_only": not mismatch_is_conclusive,
                    "reason": (
                        None
                        if present or mismatch_is_conclusive
                        else "broad_or_partial_assignment_mismatch_is_neutral"
                    ),
                }
            )

        if strict:
            for constraint in negations:
                if time.perf_counter() > deadline:
                    return None
                if not constraint.bound or constraint.color is None:
                    continue
                box = self._best_box(constraint, evidence, graph_match)
                if box is None:
                    states.append(
                        {
                            "color": constraint.color,
                            "subject": constraint.subject or "",
                            "state": "inconclusive",
                            "negated": True,
                        }
                    )
                    continue
                try:
                    ratio, cache_hit = self.color_verifier.ratio(
                        frame,
                        constraint.color,
                        box=box,
                    )
                except _ColorWaitError:
                    return None
                except Exception:
                    states.append(
                        {
                            "color": constraint.color,
                            "subject": constraint.subject or "",
                            "state": "inconclusive",
                            "negated": True,
                        }
                    )
                    continue
                present = ratio >= self.strict_color_threshold
                forbidden_color_present = forbidden_color_present or present
                states.append(
                    {
                        "color": constraint.color,
                        "subject": constraint.subject or "",
                        "state": "forbidden_present" if present else "forbidden_absent",
                        "scope": "roi",
                        "ratio": round(ratio, 5),
                        "cache_hit": cache_hit,
                        "negated": True,
                    }
                )

        if verified_mismatch or forbidden_color_present:
            multiplier = (
                self.strict_mismatch_multiplier if strict else self.color_absent_multiplier
            )
            self._apply_rank_calibrated_delta(
                output,
                multiplier - 1.0,
                field="color_penalty_applied",
            )
        elif strict and verified_positive_ratios:
            color_score = float(sum(verified_positive_ratios) / len(verified_positive_ratios))
            self._apply_rank_calibrated_delta(
                output,
                self.strict_color_beta * color_score,
                field="color_reward_applied",
            )
            output["color_score"] = color_score

        output["color_rerank_state"] = (
            "verified"
            if any(
                value["state"]
                in {
                    "present",
                    "absent",
                    "present_fallback",
                    "forbidden_present",
                    "forbidden_absent",
                }
                for value in states
            )
            else "inconclusive"
        )
        if output["color_rerank_state"] == "inconclusive":
            output["verification_inconclusive_reason"] = "object_or_roi_unlocalized"
        if states:
            evidence_items = list(output.get("evidence", ()))
            evidence_items.append(
                {
                    "channel": "hsv_color",
                    "constraints": states,
                    "instance_assignment_complete_exact": complete_exact_assignment,
                    "assigned_instance_count": len(assignments),
                }
            )
            output["evidence"] = evidence_items
        return output

    def __call__(
        self,
        processing: QueryProcessing,
        candidates: list[dict[str, Any]],
        *,
        precision_profile: str = "automatic",
    ) -> list[dict[str, Any]]:
        if precision_profile not in {
            "automatic", "standard", "advanced", "experimental_cross_modal"
        }:
            raise ValueError("unsupported KIS precision profile")
        stage1 = [dict(item) for item in candidates]
        strict = True
        started = time.perf_counter()
        self._state.prefetch_latency_ms = 0.0
        self._state.stage_timings_ms = {}
        begin_colors = getattr(self.color_verifier, "begin_request", None)
        if callable(begin_colors):
            begin_colors()
        decomposition = processing.decomposition
        requested = bool(decomposition and decomposition.bound_constraint_count)
        if not requested or decomposition is None:
            self._state.diagnostics = {
                "state": "not_requested",
                "precision_profile": "automatic",
                "spatial_candidates": 0,
                "relation_candidates": 0,
                "negation_candidates": 0,
                "color_candidates": 0,
            }
            return stage1

        identities = [(self._batch_id(item), *canonical_key(item)) for item in stage1]
        initial_ranks = {key: rank for rank, key in enumerate(identities, start=1)}
        rank_by_object = {
            id(item): initial_ranks[key] for item, key in zip(stage1, identities, strict=True)
        }
        spatial_started = time.perf_counter()
        evidence_by_key: dict[tuple[str | None, str, int], ObjectEvidence] = {}
        frame_by_key: dict[tuple[str | None, str, int], FrameRecord | None] = {}
        graph_by_key: dict[tuple[str | None, str, int], SpatialGraphMatch] = {}
        object_states: set[str] = set()
        reranked: list[dict[str, Any]] = []
        verified_spatial = verified_relations = verified_negations = 0
        relation_elapsed_ms = 0.0
        geometry_elapsed_ms = 0.0
        negation_elapsed_ms = 0.0

        prefetch_started = time.perf_counter()
        color_requested = bool(
            decomposition.color_constraints
            or any(value.color is not None for value in decomposition.negation_constraints)
        )
        positions = self._prefetch_positions(
            stage1[: self.spatial_depth], identities, color_requested=color_requested
        )
        frame_snapshot: dict[tuple[str, str, int], FrameRecord | None] = {}
        evidence_snapshot: dict[tuple[str | None, str, int], ObjectEvidence] = {}
        get_frames = getattr(self.repository, "get_frames", None)
        metadata_started = time.perf_counter()
        if callable(get_frames):
            identities_by_batch: dict[str, list[tuple[str, int]]] = {}
            for position in positions:
                batch_id, video_id, source_frame_idx = identities[position]
                if batch_id is None:
                    continue
                identities_by_batch.setdefault(batch_id, []).append(
                    (video_id, source_frame_idx)
                )
            try:
                for batch_id, frame_ids in identities_by_batch.items():
                    for key, frame in get_frames(batch_id, frame_ids).items():
                        frame_snapshot[(batch_id, key[0], key[1])] = frame
            except (KeyError, TypeError, ValueError):
                frame_snapshot = {}

        self._state.stage_timings_ms["metadata"] = (time.perf_counter()-metadata_started)*1000
        object_started = time.perf_counter()
        for position in positions:
            raw = stage1[position]
            batch_id, *key = identities[position]
            frame = (
                frame_snapshot.get((batch_id, key[0], key[1]))
                if batch_id is not None
                else None
            )
            if frame is None:
                frame = self._frame(raw)
            evidence_snapshot[(batch_id, *key)] = (
                self.object_archive.get(frame)
                if frame is not None
                else ObjectEvidence("not_applicable")
            )
            if batch_id is not None:
                frame_snapshot[(batch_id, key[0], key[1])] = frame

        self._state.stage_timings_ms["object_prefetch"] = (time.perf_counter()-object_started)*1000
        prefetch_ms = (time.perf_counter() - prefetch_started) * 1_000
        self._state.prefetch_latency_ms = prefetch_ms
        # perf_counter is monotonic and high-resolution on Python 3.11 Windows;
        # monotonic's ~15 ms ticks are unsuitable for this 20 ms budget.
        self._state.verification_started = time.perf_counter()
        deadline = self._state.verification_started + self.verification_budget_ms / 1_000
        deadline_exceeded = False

        def fallback_if_expired(
            phase: str,
            processed_candidates: int,
        ) -> list[dict[str, Any]] | None:
            if time.perf_counter() <= deadline:
                return None
            return self._deadline_fallback(
                stage1,
                started=started,
                phase=phase,
                processed_candidates=processed_candidates,
            )

        unavailable = ObjectEvidence("not_applicable")
        for index, raw in enumerate(stage1[: self.spatial_depth]):
            if time.perf_counter() > deadline:
                deadline_exceeded = True
                break
            item = dict(raw)
            rank_by_object[id(item)] = rank_by_object[id(raw)]
            batch_id, *key = identities[index]
            frame = (
                frame_snapshot.get((batch_id, key[0], key[1]))
                if batch_id is not None
                else None
            )
            fallback = fallback_if_expired("frame_resolution", index)
            if fallback is not None:
                return fallback
            scoped_key = (batch_id, *key)
            frame_by_key[scoped_key] = frame
            evidence = evidence_snapshot.get(scoped_key, unavailable)
            if strict and evidence.state == "ready":
                evidence = ObjectEvidence(
                    "ready",
                    class_aware_nms(
                        evidence.detections,
                        iou_threshold=self.spatial_ontology.nms_iou_threshold,
                    ),
                    evidence.cache_hit,
                    evidence.read_ms,
                )
            evidence_by_key[scoped_key] = evidence
            object_states.add(evidence.state)
            fallback = fallback_if_expired("object_evidence", index)
            if fallback is not None:
                return fallback

            scores: list[float] = []
            matches: list[dict[str, Any]] = []
            for constraint in decomposition.spatial_constraints:
                score, detections = spatial_constraint_score(constraint, evidence.detections)
                if score is None:
                    continue
                scores.append(score)
                matches.append(
                    {
                        "subject": constraint.subject,
                        "zone": constraint.zone,
                        "score": round(score, 5),
                        "matched_labels": sorted({value.label for value in detections}),
                        "perspective_proxy": constraint.perspective_proxy,
                    }
                )
            if scores:
                spatial_score = sum(scores) / len(scores)
                item["score"] = float(item.get("score", 0.0)) * (
                    1.0 + self.spatial_beta * spatial_score
                )
                item["spatial_score"] = spatial_score
                item["spatial_rerank_state"] = "verified"
                verified_spatial += 1
                evidence_items = list(item.get("evidence", ()))
                evidence_items.append(
                    {
                        "channel": "spatial_7x7",
                        "score": round(spatial_score, 5),
                        "constraints": matches,
                    }
                )
                item["evidence"] = evidence_items
            else:
                item["spatial_rerank_state"] = (
                    "inconclusive" if evidence.state == "ready" else evidence.state
                )

            fallback = fallback_if_expired("absolute_spatial", index)
            if fallback is not None:
                return fallback
            if strict and decomposition.relative_constraints:
                relation_started = time.perf_counter()
                graph_match = match_spatial_graph(
                    decomposition.relative_constraints,
                    evidence.detections,
                    config=self.spatial_ontology,
                    detections_are_nms=True,
                )
                graph_by_key[scoped_key] = graph_match
                item["relation_rerank_state"] = graph_match.state
                if graph_match.state == "verified" and graph_match.score is not None:
                    item["score"] = float(item.get("score", 0.0)) * (
                        1.0 + self.relation_beta * graph_match.score
                    )
                    item["relation_score"] = graph_match.score
                    item["_object_assignments"] = {
                        value.node_id: value.detection.box
                        for value in graph_match.assignments
                    }
                    verified_relations += 1
                    evidence_items = list(item.get("evidence", ()))
                    evidence_items.append(
                        {
                            "channel": "spatial_relation",
                            "score": round(graph_match.score, 5),
                            "constraints": list(graph_match.relation_states),
                        }
                    )
                    item["evidence"] = evidence_items
                geometry_elapsed_ms += graph_match.geometry_latency_ms
                relation_elapsed_ms += (time.perf_counter() - relation_started) * 1_000
                fallback = fallback_if_expired("relative_spatial", index)
                if fallback is not None:
                    return fallback

            if strict and evidence.state == "ready":
                negation_started = time.perf_counter()
                forbidden_states: list[dict[str, Any]] = []
                forbidden_present = False
                for constraint in decomposition.negation_constraints:
                    if (
                        not constraint.bound
                        or constraint.subject is None
                        or constraint.color is not None
                    ):
                        continue
                    detections = forbidden_object_matches(
                        constraint.subject,
                        evidence.detections,
                        confidence_threshold=self.negation_confidence_threshold,
                    )
                    present = bool(detections)
                    forbidden_present = forbidden_present or present
                    forbidden_states.append(
                        {
                            "subject": constraint.subject,
                            "state": (
                                "forbidden_present"
                                if present
                                else "inconclusive_unlocalized"
                            ),
                            "matched_labels": sorted({value.label for value in detections}),
                            "reason": None if present else "detector_absence_is_not_proof",
                        }
                    )
                if forbidden_states:
                    if forbidden_present:
                        verified_negations += 1
                    item["negation_rerank_state"] = (
                        "verified" if forbidden_present else "inconclusive"
                    )
                    if forbidden_present:
                        self._apply_penalty(
                            item,
                            self.negation_multiplier,
                            field="negation_penalty_applied",
                        )
                    evidence_items = list(item.get("evidence", ()))
                    evidence_items.append(
                        {"channel": "negative_object", "constraints": forbidden_states}
                    )
                    item["evidence"] = evidence_items
                negation_elapsed_ms += (time.perf_counter() - negation_started) * 1_000
                fallback = fallback_if_expired("negation", index)
                if fallback is not None:
                    return fallback
            reranked.append(item)
            fallback = fallback_if_expired("candidate_complete", index + 1)
            if fallback is not None:
                return fallback


        if deadline_exceeded:
            return self._deadline_fallback(
                stage1,
                started=started,
                phase="candidate_start",
                processed_candidates=len(reranked),
            )
        # These candidates have no Tier-2 work; keep all of them and their scores.
        reranked.extend(stage1[self.spatial_depth :])
        fallback = fallback_if_expired("candidate_loop", len(stage1))
        if fallback is not None:
            return fallback
        reranked = self._sort(reranked)
        fallback = fallback_if_expired("spatial_sort", len(stage1))
        if fallback is not None:
            return fallback
        spatial_ms = (time.perf_counter() - spatial_started) * 1_000
        self._state.stage_timings_ms["geometry"] = geometry_elapsed_ms

        color_started = time.perf_counter()
        head = reranked[: self.color_depth]
        tail = reranked[self.color_depth :]
        if color_requested and head:
            if isinstance(self.color_verifier, HSVColorVerifier):
                verifier = self.color_verifier
                frames = []
                chromatic = [
                    c for c in decomposition.color_constraints
                    if c.bound and c.color not in {"black", "white"}
                ]
                if chromatic:
                    instances = {v.instance_id: v for v in decomposition.object_instances}
                    # A detection can belong to an unrelated class. The optional
                    # index looks up the whole head. For local reads, schedule
                    # only known fallbacks and resolve other ROIs on demand.
                    for item in head:
                        key = (self._batch_id(item), *canonical_key(item))
                        frame = frame_by_key.get(key)
                        if frame is None or frame.batch_id not in VBS_BATCHES:
                            continue
                        if verifier.index is not None or (
                            "://" not in frame.image_uri
                            and self._needs_fallback(
                                chromatic, instances, evidence_by_key[key], graph_by_key.get(key)
                            )
                        ):
                            frames.append(frame)
                if verifier.index is None:
                    verifier.prepare_local(
                        frames, deadline=deadline, workers=self.color_workers,
                        capacity=self.color_depth,
                    )
                    self._state.stage_timings_ms["color"] = (time.perf_counter() - color_started) * 1000
                elif frames:
                    verifier.prefetch(frames, deadline=deadline)
                    elapsed = (time.perf_counter() - color_started) * 1_000
                    self._state.stage_timings_ms.update(color_index=elapsed, color=elapsed)
                    fallback = fallback_if_expired("color_index", len(stage1))
                    if fallback is not None:
                        return fallback
            verified_head: list[dict[str, Any]] = []
            for color_index, item in enumerate(head):
                fallback = fallback_if_expired("color_start", len(stage1) + color_index)
                if fallback is not None:
                    return fallback
                key = (self._batch_id(item), *canonical_key(item))
                color_item_started = time.perf_counter()
                verified_item = self._verify_colors(
                    item,
                    frame_by_key[key] if key in frame_by_key else self._frame(item),
                    evidence_by_key.get(key, ObjectEvidence("not_applicable")),
                    decomposition.color_constraints,
                    decomposition.object_instances,
                    decomposition.negation_constraints,
                    graph_match=graph_by_key.get(key),
                    strict=strict,
                    deadline=deadline,
                )
                self._state.stage_timings_ms["color"] = (
                    self._state.stage_timings_ms.get("color", 0.0)
                    + (time.perf_counter() - color_item_started) * 1_000
                )
                if isinstance(self.color_verifier, HSVColorVerifier):
                    # This duration is included in "color", not an extra stage.
                    self._state.stage_timings_ms["color_resolve"] = (
                        self.color_verifier.request_resolve_ms
                    )
                if verified_item is None:
                    if isinstance(self.color_verifier, HSVColorVerifier) and self.color_verifier.busy:
                        self._state.diagnostics = {
                            "state": "degraded",
                            "reason_code": "color_busy",
                            "verification_latency_ms": self._verification_elapsed(),
                            "stage_timings_ms": dict(self._state.stage_timings_ms),
                            "total_latency_ms": round((time.perf_counter() - started) * 1_000, 3),
                            "prefetch_latency_ms": round(prefetch_ms, 3),
                            "deadline_budget_ms": self.verification_budget_ms,
                        }
                        return stage1
                    return self._deadline_fallback(
                        stage1,
                        started=started,
                        phase="color_verification",
                        processed_candidates=len(stage1) + color_index,
                    )
                rank_by_object[id(verified_item)] = rank_by_object[id(item)]
                verified_head.append(verified_item)
                fallback = fallback_if_expired(
                    "color_verification",
                    len(stage1) + color_index + 1,
                )
                if fallback is not None:
                    return fallback
            head = verified_head
        fallback = fallback_if_expired("color_complete", len(stage1) + len(head))
        if fallback is not None:
            return fallback
        fusion_started = time.perf_counter()
        output = self._sort([*head, *tail]) if color_requested else reranked
        finalized: list[dict[str, Any]] = []
        for rank, item in enumerate(output, start=1):
            fallback = fallback_if_expired("rank_delta", len(stage1) + rank - 1)
            if fallback is not None:
                return fallback
            initial_rank = rank_by_object[id(item)]
            # The untouched tail shares the fallback snapshot. Never add rank
            # diagnostics to it until the complete operation has succeeded.
            item = dict(item)
            item["advanced_rank_delta"] = initial_rank - rank
            finalized.append(item)
        self._state.stage_timings_ms["fusion"] = (time.perf_counter()-fusion_started)*1000
        color_ms = (time.perf_counter() - color_started) * 1_000
        color_verified = sum(
            value.get("color_rerank_state") == "verified" for value in head
        )
        object_evidence_degraded = bool(
            object_states & {"archive_missing", "member_missing", "invalid"}
        )
        self._state.diagnostics = {
            "state": "degraded" if object_evidence_degraded else "ready",
            "stage_timings_ms": dict(self._state.stage_timings_ms),
            "reason_code": (
                "object_evidence_unavailable" if object_evidence_degraded else "query_completed"
            ),
            "precision_profile": "automatic",
            "spatial_candidates": min(len(stage1), self.spatial_depth),
            "spatial_verified": verified_spatial,
            "relation_candidates": (
                min(len(stage1), self.spatial_depth)
                if strict and decomposition.relative_constraints
                else 0
            ),
            "relation_verified": verified_relations,
            "negation_candidates": (
                min(len(stage1), self.spatial_depth)
                if strict and decomposition.negation_constraints
                else 0
            ),
            "negation_verified": verified_negations,
            "spatial_latency_ms": round(spatial_ms, 3),
            "relation_latency_ms": round(relation_elapsed_ms, 3),
            "geometry_latency_ms": round(geometry_elapsed_ms, 3),
            "negation_latency_ms": round(negation_elapsed_ms, 3),
            "color_candidates": min(len(stage1), self.color_depth),
            "color_verified": color_verified,
            "color_latency_ms": round(color_ms, 3),
            "prefetch_latency_ms": round(prefetch_ms, 3),
            "deadline_budget_ms": self.verification_budget_ms,
            "total_latency_ms": round((time.perf_counter() - started) * 1_000, 3),
            "object_cache": self.object_archive.diagnostics,
            "metadata_candidates": len(positions),
            "object_states": sorted(object_states),
            "color_cache": self.color_verifier.diagnostics,
        }
        # Fetching cache diagnostics can block on another request's lock.
        fallback = fallback_if_expired("finalize", len(stage1) + len(finalized))
        if fallback is not None:
            return fallback
        self._state.diagnostics["verification_latency_ms"] = self._verification_elapsed()
        return finalized


__all__ = ["AdvancedKISReranker", "HSVColorVerifier"]
