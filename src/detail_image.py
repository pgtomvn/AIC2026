"""Browser-only JPEG rendition at the stored frame's resolution, up to UHD."""

from __future__ import annotations

from threading import Lock

from src.contracts import FrameRecord, RefinedFrameRecord
from src.ingest.frame_identity import image_identity
from src.retrieval.qa_media import CanonicalImageResolver, ResolvedCanonicalImage
from src.v3c_detail import upgrade


class DetailImageBusy(Exception):
    """A detail decode is already in progress. The preview remains available."""


class DetailImageResolver:
    """Keep large images out of QA's cache and allow one large decode at a time."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._resolver: CanonicalImageResolver | None = None

    def resolve(
        self,
        source: CanonicalImageResolver,
        frame: FrameRecord | RefinedFrameRecord,
        identity: tuple[str, str, int],
    ) -> ResolvedCanonicalImage:
        """Re-use the runtime's media access policy, never a client-supplied path."""
        if image_identity(frame) != identity:
            raise ValueError("canonical image identity mismatch")
        # A custom backend may impose extra media restrictions which we cannot clone.
        if type(source) is not CanonicalImageResolver:
            raise ValueError("unsupported image resolver")
        if not self._lock.acquire(blocking=False):
            raise DetailImageBusy
        try:
            if (
                self._resolver is None
                or self._resolver.allowed_roots != source.allowed_roots
                or self._resolver.max_input_bytes != source.max_input_bytes
                or self._resolver.max_pixels != source.max_pixels
            ):
                self._close()
                detail = CanonicalImageResolver(
                    source.allowed_roots,
                    max_input_bytes=source.max_input_bytes,
                    max_pixels=source.max_pixels,
                    max_dimension=3840,
                    jpeg_quality=95,
                    max_open_archives=min(2, source.max_open_archives),
                    normalized_cache_entries=16,
                    normalized_cache_bytes=32 * 1024 * 1024,
                )
                if detail.allowed_roots != source.allowed_roots:
                    raise ValueError("canonical image roots changed")
                self._resolver = detail
            return upgrade(frame, self._resolver.resolve(frame), source)
        finally:
            self._lock.release()

    def _close(self) -> None:
        if self._resolver is not None:
            self._resolver.close()
            self._resolver = None

    def close(self) -> None:
        """Release only the browser's cache and archive handles on app shutdown."""
        with self._lock:
            self._close()
