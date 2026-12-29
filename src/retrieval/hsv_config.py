"""Shared normalization settings for VBS colour indexing and search."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from src import PROJECT_ROOT
from src.retrieval.hsv_index import HSVIndex
from src.retrieval.qa_media import CanonicalImageResolver
from src.utils.io_helpers import configured_media_roots


def color_resolver(settings: Mapping[str, Any]) -> CanonicalImageResolver:
    """Use the same canonical JPEG normalization for online and offline HSV."""
    options = settings.get("retrieval", {}).get("advanced_kis", {})
    return CanonicalImageResolver(
        configured_media_roots(settings, project_root=PROJECT_ROOT),
        max_input_bytes=int(options.get("color_max_source_bytes", 16 * 1024 * 1024)),
        max_dimension=int(options.get("color_image_dimension", 224)),
        normalized_cache_entries=int(options.get("color_cache_entries", 512)),
        normalized_cache_bytes=int(options.get("color_cache_bytes", 16 * 1024 * 1024)),
    )


def configured_hsv_index(settings: Mapping[str, Any], *, for_write: bool = False) -> HSVIndex | None:
    """Writers opt in explicitly. A reader never creates or initializes the database."""
    options = settings.get("retrieval", {}).get("advanced_kis", {}).get("vbs_hsv_index", {})
    if not for_write and options.get("enabled") is not True:
        return None
    path = Path(options.get("path", "data/cache/vbs-hsv.sqlite3"))
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return HSVIndex(path, max_bytes=options.get("max_bytes", 1_073_741_824))
