"""Idempotent VBS importer for pre-extracted V3C, MVK, LHE and Whisper ASR."""

from __future__ import annotations

import csv
import hashlib
import html
import io
import json
import re
import tarfile
import zipfile
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path, PurePosixPath
from typing import Any, Literal

from PIL import Image, UnidentifiedImageError

from src import PROJECT_ROOT
from src.contracts import FrameRecord, TextSegment
from src.ingest.artifacts import ArtifactConflictError, ArtifactRepository
from src.ingest.ledger import ArtifactSpec, JobLedger, StageState
from src.ingest.mvk_small import short_frame
from src.retrieval.query_plan import accent_fold, normalize_nfc
from src.utils.io_helpers import validate_batch_identifier

VbsDataset = Literal["v3c", "mvk1", "mvk2", "lhe"]
V3cPart = Literal["V3C1", "V3C2", "V3C3"]

DEFAULT_BATCH_BY_DATASET: dict[str, str] = {
    "v3c": "vbs-v3c",
    "mvk1": "vbs-mvk1",
    "mvk2": "vbs-mvk2",
    "lhe": "vbs-lhe",
}

_LHE_ID = re.compile(r"LHE(?:0[1-9]|[1-6][0-9]|7[0-5])")

TEXT_FALLBACK_ENCODINGS: tuple[str, ...] = ("utf-8", "utf-8-sig", "cp1252", "latin-1")

_SRT_TIMING_RE = re.compile(
    r"^\s*(\d{1,2}):(\d{2}):(\d{2})[,.](\d{1,3})\s*-->\s*"
    r"(\d{1,2}):(\d{2}):(\d{2})[,.](\d{1,3})"
)
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_WHITESPACE_RE = re.compile(r"\s+")

_COMMON_FPS_RATIONALS: tuple[tuple[float, Fraction], ...] = (
    (24000 / 1001, Fraction(24000, 1001)),
    (24.0, Fraction(24, 1)),
    (25.0, Fraction(25, 1)),
    (30000 / 1001, Fraction(30000, 1001)),
    (30.0, Fraction(30, 1)),
    (50.0, Fraction(50, 1)),
    (60000 / 1001, Fraction(60000, 1001)),
    (60.0, Fraction(60, 1)),
)


@dataclass(frozen=True)
class VideoFailure:
    """One skipped corrupt or incomplete video encountered during import."""

    video_id: str
    source_path: str
    reason: str

    def to_dict(self) -> dict[str, str]:
        return {
            "video_id": self.video_id,
            "source_path": self.source_path,
            "reason": self.reason,
        }


@dataclass
class VbsKeyframeImportReport:
    """Summary of one VBS keyframe/catalog import pass."""

    dataset: str
    batch_id: str
    dry_run: bool
    discovered_videos: int = 0
    selected_videos: int = 0
    imported_videos: int = 0
    skipped_videos: int = 0
    imported_frames: int = 0
    metadata_documents: int = 0
    info_encodings: dict[str, int] = field(default_factory=dict)
    failed_videos: list[VideoFailure] = field(default_factory=list)
    imported_video_ids: list[str] = field(default_factory=list)
    ready_video_ids: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "dataset": self.dataset,
            "batch_id": self.batch_id,
            "dry_run": self.dry_run,
            "discovered_videos": self.discovered_videos,
            "selected_videos": self.selected_videos,
            "imported_videos": self.imported_videos,
            "skipped_videos": self.skipped_videos,
            "imported_frames": self.imported_frames,
            "metadata_documents": self.metadata_documents,
            "info_encodings": dict(self.info_encodings),
            "failed_count": len(self.failed_videos),
            "failed_videos": [item.to_dict() for item in self.failed_videos],
        }


@dataclass
class WhisperAsrImportReport:
    """Summary of Whisper .srt archive parsing and canonical/Meili indexing."""

    batch_id: str
    dry_run: bool
    archives_scanned: int = 0
    total_srt_files: int = 0
    empty_srt_files: int = 0
    files_with_replacement_chars: int = 0
    imported_videos: int = 0
    skipped_videos: int = 0
    total_segments: int = 0
    meili_indexed_documents: int = 0
    encodings: dict[str, int] = field(default_factory=dict)
    failed_files: list[dict[str, str]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "batch_id": self.batch_id,
            "dry_run": self.dry_run,
            "archives_scanned": self.archives_scanned,
            "total_srt_files": self.total_srt_files,
            "empty_srt_files": self.empty_srt_files,
            "files_with_replacement_chars": self.files_with_replacement_chars,
            "imported_videos": self.imported_videos,
            "skipped_videos": self.skipped_videos,
            "total_segments": self.total_segments,
            "meili_indexed_documents": self.meili_indexed_documents,
            "encodings": dict(self.encodings),
            "failed_count": len(self.failed_files),
            "failed_files": list(self.failed_files),
        }


def decode_bytes_with_fallback(
    raw: bytes,
    encodings: Sequence[str] = TEXT_FALLBACK_ENCODINGS,
) -> tuple[str, str]:
    """Decode bytes trying ``utf-8`` -> ``utf-8-sig`` -> ``cp1252`` -> ``latin-1``.

    A leading UTF-8 BOM (``\\xef\\xbb\\xbf``) is attributed to ``utf-8-sig`` and stripped
    cleanly so cue indices at byte 0 never retain ``\\ufeff``.
    """

    if raw.startswith(b"\xef\xbb\xbf") and "utf-8-sig" in encodings:
        try:
            return raw.decode("utf-8-sig"), "utf-8-sig"
        except UnicodeDecodeError:
            pass
    last_error: UnicodeDecodeError | None = None
    for encoding in encodings:
        try:
            return raw.decode(encoding), encoding
        except UnicodeDecodeError as exc:
            last_error = exc
    if last_error is not None:
        raise last_error
    return raw.decode("latin-1"), "latin-1"


def v3c_part_for_video_id(video_id: str) -> V3cPart:
    """Return the V3C collection part for a 5-digit V3C video ID."""

    number = int(video_id)
    if 1 <= number <= 7475:
        return "V3C1"
    if 7476 <= number <= 17235:
        return "V3C2"
    if 17236 <= number <= 28450:
        return "V3C3"
    raise ValueError(f"V3C video_id out of range 00001..28450: {video_id!r}")


def rational_fps(value: float | str | None, *, default: float = 25.0) -> Fraction:
    """Snap floating-point frame rates to canonical video rationals."""

    rate = default
    if value is not None:
        try:
            parsed = float(value)
            if parsed > 0:
                rate = parsed
        except (TypeError, ValueError):
            pass
    for target, fraction in _COMMON_FPS_RATIONALS:
        if abs(rate - target) <= 0.03:
            return fraction
    return Fraction(str(round(rate, 6))).limit_denominator(100_000)


def parse_duration_seconds(raw_value: Any) -> float:
    """Parse MVK/V3C duration values such as ``'10.47 s'``, ``'0:00:32 s'``, or ``287``."""

    if raw_value is None:
        return 0.0
    if isinstance(raw_value, (int, float)):
        return max(0.0, float(raw_value))
    cleaned = str(raw_value).strip()
    if cleaned.casefold().endswith("s"):
        cleaned = cleaned[:-1].strip()
    if not cleaned:
        return 0.0
    if ":" in cleaned:
        parts = [float(item) for item in cleaned.split(":")]
        if len(parts) == 3:
            return max(0.0, parts[0] * 3600.0 + parts[1] * 60.0 + parts[2])
        if len(parts) == 2:
            return max(0.0, parts[0] * 60.0 + parts[1])
    return max(0.0, float(cleaned))


def mvk1_frame_timestamp_ms(ordinal: int, *, duration_s: float | None = None) -> int:
    """Return empirically verified 1 fps bucket-center timestamp for MVK 1.0 ``selected_frames``.

    Verified against both VISIONE ``msb.tar.gz`` (``middletime = 0.5, 1.5, ...``) and
    decoded MVK 1.0 MP4 frames (MSE ~1.35 at ``(k - 0.5) * 1000`` ms vs MSE > 60 at
    ``(k - 1) * 1000`` and ``k * 1000``).
    """

    if ordinal < 1:
        raise ValueError("ordinal must be >= 1")
    center_ms = (ordinal - 1) * 1000 + 500
    if duration_s is not None and duration_s > 0:
        duration_ms = int(round(duration_s * 1000.0))
        if duration_ms > 0 and center_ms >= duration_ms:
            return max(0, duration_ms - 1)
    return center_ms


def _to_ms(hours: str, minutes: str, seconds: str, millis: str) -> int:
    ms_clean = millis.ljust(3, "0")[:3]
    return (
        int(hours) * 3_600_000
        + int(minutes) * 60_000
        + int(seconds) * 1_000
        + int(ms_clean)
    )


def parse_srt_segments(
    text: str,
    *,
    batch_id: str,
    video_id: str,
    model_version: str = "whisper-zenodo-7383303-v1",
) -> list[TextSegment]:
    """Parse SRT subtitle text into canonical :class:`TextSegment` records."""

    normalized_lines = text.replace("\r\n", "\n").replace("\r", "\n")
    blocks = re.split(r"\n\s*\n", normalized_lines.strip()) if normalized_lines.strip() else []
    segments: list[TextSegment] = []
    cue_number = 0
    for block in blocks:
        lines = [line.strip() for line in block.split("\n") if line.strip()]
        if not lines:
            continue
        timing_index = -1
        match: re.Match[str] | None = None
        for idx, line in enumerate(lines[:3]):
            candidate = _SRT_TIMING_RE.match(line)
            if candidate is not None:
                timing_index = idx
                match = candidate
                break
        if match is None:
            continue
        payload_lines = lines[timing_index + 1 :]
        if not payload_lines:
            continue
        raw_caption = " ".join(payload_lines)
        raw_caption = _HTML_TAG_RE.sub(" ", html.unescape(raw_caption))
        cleaned = _WHITESPACE_RE.sub(" ", raw_caption).strip()
        if not cleaned:
            continue
        text_nfc = normalize_nfc(cleaned).strip()
        if not text_nfc:
            continue
        folded = accent_fold(text_nfc).strip() or text_nfc
        start_ms = _to_ms(match.group(1), match.group(2), match.group(3), match.group(4))
        end_ms = _to_ms(match.group(5), match.group(6), match.group(7), match.group(8))
        if end_ms < start_ms:
            end_ms = start_ms
        cue_number += 1
        segments.append(
            TextSegment(
                segment_id=f"asr:{batch_id}:{video_id}:{cue_number:05d}",
                batch_id=batch_id,
                video_id=video_id,
                kind="asr",
                start_ms=start_ms,
                end_ms=end_ms,
                source_frame_idx=None,
                text_raw=cleaned,
                text_nfc=text_nfc,
                text_accent_folded=folded,
                confidence=1.0,
                model_version=model_version,
            )
        )
    return segments


def _image_path(root: Path, relative: str) -> Path:
    """Reject absolute paths, traversal and symlinks leaving the video's image tree."""
    path = Path(relative)
    if path.anchor or ".." in path.parts:
        raise ValueError(f"invalid relative image path: {relative}")
    resolved = (root / path).resolve()
    if not resolved.is_relative_to(root.resolve()):
        raise ValueError(f"image outside the expected directory: {relative}")
    return resolved


def _verify_mvk2_receipts(video_id: str, path: Path, payload: Mapping[str, Any]) -> None:
    """Verify prepared MVK2 image bytes even when reusing the frame ledger."""
    if "video_id" in payload and payload["video_id"] != video_id:
        raise ValueError("MVK2 manifest and video ID disagree")
    frames = payload.get("frames")
    if not isinstance(frames, list) or not frames:
        if payload.get("source_variant") == "small":
            raise ValueError("missing MVK2 small frames")
        return
    small = payload.get("source_variant") == "small" or any(
        isinstance(row, Mapping) and "_small_" in str(row.get("file")) for row in frames
    )
    if small and (
        payload.get("video_id") != video_id
        or payload.get("source_variant") != "small"
        or payload.get("source_file") != f"{video_id}.mp4"
        or video_id != f"{path.parent.name}_{path.stem}"
        or path.resolve() != path.absolute()
    ):
        raise ValueError("MVK2 small manifest has mismatched source or location")
    for ordinal, row in enumerate(frames, 1):
        if not isinstance(row, Mapping):
            raise ValueError("invalid MVK2 frame")
        if not small and "sha256" not in row:
            continue  # Legacy HD manifests carry no per-image receipts.
        name = row.get("file")
        if small and (
            row.get("id") != f"{ordinal:05d}" or name != f"{path.stem}_small_{ordinal:05d}.jpg"
        ):
            raise ValueError("MVK2 small frame ID or filename mismatch")
        if not isinstance(name, str) or not name or Path(name).name != name:
            raise ValueError("expected a local MVK2 frame filename")
        image = path.parent / name
        if image.resolve() != image.absolute() or not 0 < image.stat().st_size <= 32 << 20:
            raise ValueError("expected a direct non-empty MVK2 image up to 32 MiB")
        if hashlib.sha256(image.read_bytes()).hexdigest() != row.get("sha256"):
            raise ValueError(f"MVK2 image SHA-256 mismatch at {name}")


def _nonnegative_int(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"expected a non-negative integer, got {value!r}")
    return value


def _batch_for(dataset: VbsDataset, override: str | None) -> str:
    default = DEFAULT_BATCH_BY_DATASET[dataset]
    batch = validate_batch_identifier(override or default)
    if batch != default and not batch.startswith(f"{default}-"):
        raise ValueError(f"batch_id for {dataset} must be {default} or {default}-<suffix>")
    return batch


def _verify_image_file(path: Path) -> str | None:
    """Return None when ``path`` is a valid non-empty readable image, else an error reason."""

    try:
        if not path.is_file():
            return f"missing image: {path.name}"
        if path.stat().st_size <= 0:
            return f"empty image: {path.name}"
        with Image.open(path) as img:
            # JPEG verify() may succeed even if the scan is truncated.
            img.load()
        return None
    except (OSError, ValueError, UnidentifiedImageError, SyntaxError, Image.DecompressionBombError) as exc:
        return f"corrupt image {path.name}: {exc}"


def _verify_images(paths: Sequence[Path], *, workers: int = 1) -> str | None:
    if not paths:
        return "video has zero keyframes"
    if workers <= 1 or len(paths) < 16:
        for path in paths:
            err = _verify_image_file(path)
            if err is not None:
                return err
        return None
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for err in pool.map(_verify_image_file, paths):
            if err is not None:
                return err
    return None


def resolve_vbs_data_root(
    config: Mapping[str, Any] | None = None,
    explicit_root: str | Path | None = None,
) -> Path:
    """Resolve the VBS data root without side effects."""

    if explicit_root is not None and str(explicit_root).strip():
        candidate = Path(explicit_root)
        return candidate if candidate.is_absolute() else (PROJECT_ROOT / candidate)
    if isinstance(config, Mapping):
        data_cfg = config.get("data")
        if isinstance(data_cfg, Mapping):
            configured = data_cfg.get("vbs_data_root")
            if isinstance(configured, str) and configured.strip():
                candidate = Path(configured.strip())
                return candidate if candidate.is_absolute() else (PROJECT_ROOT / candidate)
    return PROJECT_ROOT / "data"


class VbsImporter:
    """Side-effect-free importer for V3C, MVK, LHE and Whisper ASR zips."""

    def __init__(
        self,
        *,
        data_root: str | Path,
        v3c_metadata_root: str | Path | None = None,
        whisper_dir: str | Path | None = None,
        verify_workers: int = 4,
    ) -> None:
        self.data_root = Path(data_root)
        self.v3c_metadata_root = (
            Path(v3c_metadata_root)
            if v3c_metadata_root is not None
            else PROJECT_ROOT / "data" / "v3c"
        )
        self.whisper_dir = (
            Path(whisper_dir)
            if whisper_dir is not None
            else self.data_root / "whisper_transcripts"
        )
        self.verify_workers = max(1, int(verify_workers))
        self._v3c1_info_tar_cache: dict[str, bytes] | None = None
        self._v3c1_msb_tar_cache: dict[str, bytes] | None = None
        self._mvk1_msb_cache: dict[tuple[str, str], tuple[int, int]] | None = None

    def _load_v3c1_tar_cache(self, kind: Literal["info", "msb"]) -> dict[str, bytes]:
        cache = self._v3c1_info_tar_cache if kind == "info" else self._v3c1_msb_tar_cache
        if cache is not None:
            return cache
        loaded: dict[str, bytes] = {}
        tar_path = self.v3c_metadata_root / "V3C1" / f"{kind}.tar.gz"
        if not tar_path.is_file():
            tar_path = self.data_root / "v3c" / "V3C1" / f"{kind}.tar.gz"
        if tar_path.is_file():
            with tarfile.open(tar_path, "r:gz") as archive:
                for member in archive:
                    if not member.isfile():
                        continue
                    stem = PurePosixPath(member.name).stem
                    extracted = archive.extractfile(member)
                    if extracted is not None:
                        loaded[stem] = extracted.read()
        if kind == "info":
            self._v3c1_info_tar_cache = loaded
        else:
            self._v3c1_msb_tar_cache = loaded
        return loaded

    def _read_v3c_info(self, video_id: str) -> tuple[dict[str, Any] | None, str | None]:
        part = v3c_part_for_video_id(video_id)
        raw: bytes | None = None
        for root in (self.v3c_metadata_root, self.data_root / "v3c"):
            loose = root / part / "info" / f"{video_id}.json"
            if loose.is_file():
                raw = loose.read_bytes()
                break
        if raw is None and part == "V3C1":
            raw = self._load_v3c1_tar_cache("info").get(video_id)
        if raw is None:
            return None, None
        decoded, encoding = decode_bytes_with_fallback(raw)
        try:
            payload = json.loads(decoded)
            return (payload if isinstance(payload, dict) else None), encoding
        except json.JSONDecodeError:
            return None, encoding

    def _msb_rows(self, video_id: str) -> list[dict[str, str]]:
        part = v3c_part_for_video_id(video_id)
        raw: bytes | None = None
        for root in (self.v3c_metadata_root, self.data_root / "v3c"):
            loose = root / part / "msb" / f"{video_id}.tsv"
            if loose.is_file():
                raw = loose.read_bytes()
                break
        if raw is None and part == "V3C1":
            raw = self._load_v3c1_tar_cache("msb").get(video_id)
        if raw is None:
            return []
        decoded, _ = decode_bytes_with_fallback(raw)
        return list(csv.DictReader(io.StringIO(decoded), delimiter="\t"))

    def _read_v3c_msb_fps(self, video_id: str) -> float | None:
        for row in reversed(self._msb_rows(video_id)):
            try:
                endframe = float(row["endframe"])
                endtime = float(row["endtime"])
                if endframe > 0 and endtime > 0.1:
                    return (endframe + 1.0) / endtime
            except (KeyError, TypeError, ValueError):
                continue
        return None

    def _load_mvk1_msb(self) -> dict[tuple[str, str], tuple[int, int]]:
        if self._mvk1_msb_cache is not None:
            return self._mvk1_msb_cache
        mapping: dict[tuple[str, str], tuple[int, int]] = {}
        tar_path = self.data_root / "mvk" / "visione_mvk1" / "msb.tar.gz"
        if tar_path.is_file():
            with tarfile.open(tar_path, "r:gz") as archive:
                for member in archive.getmembers():
                    if not member.isfile() or not member.name.endswith(".tsv"):
                        continue
                    video_id = PurePosixPath(member.name).stem
                    extracted = archive.extractfile(member)
                    if extracted is None:
                        continue
                    text, _ = decode_bytes_with_fallback(extracted.read())
                    for row in csv.DictReader(io.StringIO(text), delimiter="\t"):
                        try:
                            frame_id = str(row.get("id") or row.get("id_visione") or "").strip()
                            mid_frame = int(float(row["middleframe"]))
                            mid_time_ms = int(round(float(row["middletime"]) * 1000.0))
                            if frame_id and mid_frame >= 0 and mid_time_ms >= 0:
                                mapping[(video_id, frame_id)] = (mid_frame, mid_time_ms)
                        except (KeyError, TypeError, ValueError):
                            continue
        self._mvk1_msb_cache = mapping
        return mapping

    @staticmethod
    def _completed_stage_fingerprints(
        ledger: JobLedger | None,
        *,
        batch_id: str,
        stage_name: str,
        video_ids: Sequence[str] | set[str] | None = None,
    ) -> dict[str, str]:
        if ledger is None:
            return {}
        return {
            str(row["video_id"]): str(row["fingerprint"])
            for row in ledger.stage_records(batch_id, stage_name, video_ids=video_ids)
            if row.get("state") == StageState.COMPLETED.value
        }

    @staticmethod
    def _record_video_ledger(
        ledger: JobLedger,
        *,
        batch_id: str,
        video_id: str,
        source_sha256: str,
        frame_fingerprint: str,
        frame_count: int,
    ) -> None:
        source_uri = f"reference://{batch_id}/{video_id}"
        ledger.register_video(batch_id, video_id, source_uri, source_sha256=source_sha256)
        stage = ledger.start_stage(batch_id, video_id, "vbs_frames", frame_fingerprint)
        if stage.changed or stage.state is StageState.RUNNING:
            ledger.complete_stage(
                batch_id,
                video_id,
                "vbs_frames",
                artifacts=(
                    ArtifactSpec(
                        "vbs_frames",
                        f"sqlite://canonical/{batch_id}/{video_id}",
                        frame_fingerprint,
                        source_sha256,
                        frame_count,
                    ),
                ),
            )

    def import_keyframes(
        self,
        *,
        dataset: VbsDataset,
        repository: ArtifactRepository | None = None,
        ledger: JobLedger | None = None,
        metadata_store: Any | None = None,
        batch_id: str | None = None,
        part: V3cPart | None = None,
        location: str | None = None,
        limit: int | None = None,
        videos: Sequence[str] | None = None,
        resume_stages: Sequence[str] = (),
        resume_prefixes: Mapping[str, str] | None = None,
        resume_ready: Callable[[str], bool] | None = None,
        dry_run: bool = False,
        force: bool = False,
    ) -> VbsKeyframeImportReport:
        """Validate and import completed VBS keyframe JSONs idempotently.

        With a limit or explicit IDs, resume_ready can check downstream files
        before a receipt is trusted. False queues that video without rewriting frames.
        """

        if dataset not in DEFAULT_BATCH_BY_DATASET:
            raise ValueError(f"unsupported VBS dataset: {dataset!r}")
        if part is not None and dataset != "v3c":
            raise ValueError("--part only applies to --dataset v3c")
        if limit is not None and limit < 1:
            raise ValueError("--limit must be positive")
        if not dry_run and repository is None:
            raise ValueError("repository is required unless dry_run=True")

        if location is not None and (
            dataset not in {"mvk1", "mvk2"} or not location
            or Path(location).name != location or location == ".."
        ):
            raise ValueError("location must be a single MVK directory name")
        resolved_batch = _batch_for(dataset, batch_id)
        report = VbsKeyframeImportReport(
            dataset=dataset,
            batch_id=resolved_batch,
            dry_run=dry_run,
        )
        if not dry_run and ledger is not None:
            ledger.register_batch(
                resolved_batch,
                "vbs2027",
                source_label=f"vbs2027:{dataset}:{self.data_root}",
            )

        if dataset == "v3c":
            candidates = self._discover_v3c(part=part, videos=videos)
        elif dataset == "lhe":
            folder = self.data_root / "lhe" / "keyframes"
            names = sorted(set(videos)) if videos else sorted(
                p.stem for p in folder.glob("LHE??.json") if _LHE_ID.fullmatch(p.stem)
            )
            if not names or any(not _LHE_ID.fullmatch(name) for name in names):
                raise ValueError("expected LHE01 to LHE75 manifests under lhe/keyframes")
            candidates = [(name, folder / f"{name}.json") for name in names]
        else:
            candidates = self._discover_mvk(dataset=dataset, location=location, videos=videos)

        report.discovered_videos = len(candidates)
        # Discovery expands MVK stems into the location-qualified ledger keys.
        selected_ids = [vid for vid, _ in candidates] if videos else None
        completed_fps = (
            {}
            if (force or dry_run)
            else self._completed_stage_fingerprints(
                ledger,
                batch_id=resolved_batch,
                stage_name="vbs_frames",
                video_ids=selected_ids,
            )
        )
        completed_meta_fps = (
            {}
            if (force or dry_run or metadata_store is None)
            else self._completed_stage_fingerprints(
                ledger,
                batch_id=resolved_batch,
                stage_name="vbs_metadata",
                video_ids=selected_ids,
            )
        )
        # Explicit IDs without a callback still pass through to the indexer for verification.
        scoped_resume = limit is not None or (bool(videos) and resume_ready is not None)
        downstream: list[set[str]] = []
        if scoped_resume and not dry_run:
            for name in resume_stages:
                prefix = (resume_prefixes or {}).get(name, "")
                receipts = self._completed_stage_fingerprints(
                    ledger, batch_id=resolved_batch, stage_name=name, video_ids=selected_ids
                )
                downstream.append({vid for vid, fp in receipts.items() if fp.startswith(prefix)})

        def retry_downstream(vid: str) -> bool:
            return (
                not scoped_resume
                or any(vid not in done for done in downstream)
                or (resume_ready is not None and not resume_ready(vid))
            )

        info_enc_counter: Counter[str] = Counter()
        metadata_docs: list[dict[str, Any]] = []
        metadata_ledger_entries: list[tuple[str, str, str]] = []

        for video_id, json_path in candidates:
            if limit is not None and len(report.ready_video_ids) >= limit:
                break
            try:
                if dataset == "lhe" and (
                    json_path.stat().st_size > 16 << 20
                    or json_path.resolve() != json_path.absolute()
                ):
                    raise ValueError("expected a direct LHE manifest up to 16 MiB")
                raw_json = json_path.read_bytes()
                source_sha256 = hashlib.sha256(raw_json).hexdigest()
                frame_version = f"vbs-{dataset}-keyframes-v1"
                midpoint = None
                if dataset == "mvk1":
                    decoded_json, _ = decode_bytes_with_fallback(raw_json)
                    payload = json.loads(decoded_json)
                    if isinstance(payload, dict) and payload.get("selected_frames") == [{"id": [], "path": []}]:
                        midpoint = short_frame(
                            self.data_root / "mvk", resolved_batch, video_id, payload, source_sha256
                        )
                        if midpoint is not None:
                            frame_version = midpoint.extractor_version
                            records = (midpoint,)
                frame_fingerprint = f"{frame_version}:{source_sha256[:24]}"
                previous = completed_fps.get(video_id)
                if previous is not None and previous != frame_fingerprint:
                    raise ValueError("manifest changed after import; review canonical coordinates")
                if dataset == "lhe":
                    # Recheck image receipts even when resuming an interrupted embedding pass.
                    payload = json.loads(raw_json)
                    records = self._lhe_frames(
                        resolved_batch, video_id, json_path, payload, frame_version
                    )
                metadata_ready = (
                    metadata_store is None or completed_meta_fps.get(video_id) == frame_fingerprint
                )
                if previous and metadata_ready and not retry_downstream(video_id):
                    report.skipped_videos += 1
                    continue

                if dataset not in {"lhe", "mvk1"}:
                    decoded_json, _ = decode_bytes_with_fallback(raw_json)
                    payload = json.loads(decoded_json)
                if not isinstance(payload, dict):
                    raise ValueError("JSON root must be an object")
                if previous:
                    if dataset == "mvk2":
                        _verify_mvk2_receipts(video_id, json_path, payload)
                    if metadata_ready:
                        report.ready_video_ids.append(video_id)
                        report.skipped_videos += 1
                        continue
                    assert repository is not None
                    first = next(repository.iter_frames(
                        batch_id=resolved_batch, video_id=video_id, index_ready_only=True
                    ), None)
                    if first is None:
                        raise ValueError("completed stage has no canonical frame")
                    meta_doc, info_enc = self._build_metadata_only(
                        dataset=dataset, batch_id=resolved_batch, video_id=video_id,
                        json_path=json_path, payload=payload, first_frame=first,
                    )
                    report.skipped_videos += 1
                else:
                    report.selected_videos += 1
                    kwargs = dict(
                        batch_id=resolved_batch, video_id=video_id, json_path=json_path,
                        payload=payload, source_sha256=source_sha256, extractor_version=frame_version,
                    )
                    info_enc = None
                    if dataset == "v3c":
                        records, meta_doc, info_enc, failure = self._build_v3c_video(**kwargs)
                    elif dataset == "lhe" or midpoint is not None:
                        failure = None
                        meta_doc, _ = self._build_metadata_only(
                            dataset=dataset, batch_id=resolved_batch, video_id=video_id,
                            json_path=json_path, payload=payload, first_frame=records[0],
                        )
                    elif dataset == "mvk1":
                        records, meta_doc, failure = self._build_mvk1_video(**kwargs)
                    else:
                        records, meta_doc, failure = self._build_mvk2_video(**kwargs)
                    if failure is not None:
                        report.failed_videos.append(failure)
                        continue
                    if not dry_run:
                        assert repository is not None
                        # upsert_frames writes ordinal mappings in the same transaction.
                        repository.upsert_frames(records, fingerprint=frame_fingerprint, index_ready=True)
                        if ledger is not None:
                            self._record_video_ledger(
                                ledger, batch_id=resolved_batch, video_id=video_id,
                                source_sha256=source_sha256, frame_fingerprint=frame_fingerprint,
                                frame_count=len(records),
                            )
                    report.imported_videos += 1
                    report.imported_frames += len(records)
                    report.imported_video_ids.append(video_id)
                if not previous or meta_doc is not None or retry_downstream(video_id):
                    report.ready_video_ids.append(video_id)
                if info_enc:
                    info_enc_counter[info_enc] += 1
                if meta_doc is not None:
                    metadata_docs.append(meta_doc)
                    metadata_ledger_entries.append((video_id, source_sha256, frame_fingerprint))
            except (OSError, ValueError, TypeError, OverflowError, ArtifactConflictError) as exc:
                report.failed_videos.append(VideoFailure(video_id, str(json_path), str(exc)))

        report.info_encodings = dict(info_enc_counter)
        report.metadata_documents = len(metadata_docs)

        if not dry_run and metadata_store is not None:
            if metadata_docs:
                metadata_store.create_index()
                metadata_store.add_documents(metadata_docs)
            if ledger is not None:
                for vid, src_sha, fp in metadata_ledger_entries:
                    ledger.register_video(resolved_batch, vid, f"reference://{resolved_batch}/{vid}")
                    mstage = ledger.start_stage(resolved_batch, vid, "vbs_metadata", fp)
                    if mstage.changed or mstage.state is StageState.RUNNING:
                        ledger.complete_stage(
                            resolved_batch,
                            vid,
                            "vbs_metadata",
                            artifacts=(
                                ArtifactSpec(
                                    "vbs_metadata",
                                    f"meili://metadata/{resolved_batch}/{vid}",
                                    fp,
                                    src_sha,
                                    1,
                                ),
                            ),
                        )
        if not dry_run and ledger is not None and (report.imported_videos > 0 or metadata_docs):
            ledger.bump_retrieval_generation(resolved_batch)
        return report

    def _build_metadata_only(
        self,
        *,
        dataset: VbsDataset,
        batch_id: str,
        video_id: str,
        json_path: Path,
        payload: Mapping[str, Any],
        first_frame: FrameRecord,
        v3c_info: Mapping[str, Any] | None = None,
    ) -> tuple[dict[str, Any] | None, str | None]:
        if dataset == "v3c":
            info, info_enc = (
                self._read_v3c_info(video_id) if v3c_info is None else (v3c_info, None)
            )
            if not isinstance(info, Mapping):
                return None, info_enc
            title = str(info.get("title") or "").strip()
            description = str(info.get("description") or "").strip()
            tags_raw = info.get("tags") or ()
            tags = [str(t).strip() for t in tags_raw] if isinstance(tags_raw, list) else []
            cats_raw = info.get("categories") or ()
            cats = [str(c).strip() for c in cats_raw] if isinstance(cats_raw, list) else []
            channel = str(info.get("channel") or "").strip()
            combined = normalize_nfc(
                " ".join(part for part in (title, description, channel, *tags, *cats) if part)
            ).strip()
            if not combined:
                return None, info_enc
            return (
                {
                    "id": f"metadata:{batch_id}:{video_id}",
                    "batch_id": batch_id,
                    "video_id": video_id,
                    "keyframe_ordinal": first_frame.keyframe_ordinal,
                    "source_frame_idx": first_frame.source_frame_idx,
                    "timestamp_ms": first_frame.timestamp_ms,
                    "shot_id": first_frame.shot_id,
                    "kind": "metadata",
                    "text": combined,
                    "text_raw": combined,
                    "text_nfc": combined,
                    "text_accent_folded": accent_fold(combined).strip() or combined,
                    "title": normalize_nfc(title),
                    "description": normalize_nfc(description),
                },
                info_enc,
            )
        if dataset == "mvk1":
            captions_raw = payload.get("captions")
            unique_captions: list[str] = []
            if isinstance(captions_raw, list) and captions_raw and isinstance(captions_raw[0], Mapping):
                clip_caps = captions_raw[0].get("ClipCapCaption") or []
                if isinstance(clip_caps, list):
                    for cap in clip_caps:
                        cleaned = str(cap).strip()
                        if cleaned and cleaned not in unique_captions:
                            unique_captions.append(cleaned)
            location_label = json_path.parent.name.replace("_", " ")
            camera = str(payload.get("camera_model") or "").strip()
            combined = normalize_nfc(
                " ".join(part for part in (video_id, location_label, camera, *unique_captions) if part)
            ).strip()
            if not combined:
                return None, None
            return (
                {
                    "id": f"metadata:{batch_id}:{video_id}",
                    "batch_id": batch_id,
                    "video_id": video_id,
                    "keyframe_ordinal": first_frame.keyframe_ordinal,
                    "source_frame_idx": first_frame.source_frame_idx,
                    "timestamp_ms": first_frame.timestamp_ms,
                    "shot_id": first_frame.shot_id,
                    "kind": "metadata",
                    "text": combined,
                    "text_raw": combined,
                    "text_nfc": combined,
                    "text_accent_folded": accent_fold(combined).strip() or combined,
                    "title": video_id,
                    "description": normalize_nfc(" ".join(unique_captions)),
                },
                None,
            )
        location_label = "" if dataset == "lhe" else json_path.parent.name.replace("_", " ")
        combined = normalize_nfc(f"{video_id} {location_label}".strip())
        return (
            {
                "id": f"metadata:{batch_id}:{video_id}",
                "batch_id": batch_id,
                "video_id": video_id,
                "keyframe_ordinal": first_frame.keyframe_ordinal,
                "source_frame_idx": first_frame.source_frame_idx,
                "timestamp_ms": first_frame.timestamp_ms,
                "shot_id": first_frame.shot_id,
                "kind": "metadata",
                "text": combined,
                "text_raw": combined,
                "text_nfc": combined,
                "text_accent_folded": accent_fold(combined).strip() or combined,
                "title": video_id,
                "description": location_label,
            },
            None,
        )

    def _lhe_frames(
        self, batch_id: str, video_id: str, path: Path, manifest: Any, version: str
    ) -> tuple[FrameRecord, ...]:
        """Verify LHE small receipts and preserve the decoded frame index and PTS."""
        if not isinstance(manifest, dict) or manifest.get("video_id") != video_id:
            raise ValueError("LHE manifest and video ID disagree")
        checksum_path = self.data_root / "lhe" / "small" / "LHE" / "vbslhe-SHA256.txt"
        checks = [line.split() for line in checksum_path.read_text(encoding="utf-8-sig").splitlines()]
        source = manifest.get("source_sha256")
        target = f"{video_id}.mp4"
        if (
            not isinstance(source, str)
            or not re.fullmatch("[0-9a-f]{64}", source)
            or [row for row in checks if row and row[0] == target] != [[target, source]]
        ):
            raise ValueError("LHE small source SHA-256 does not match the dataset receipt")
        base = manifest.get("time_base")
        if not isinstance(base, str) or not re.fullmatch(r"[1-9][0-9]{0,9}/[1-9][0-9]{0,9}", base):
            raise ValueError("LHE requires a positive rational time_base")
        clock = Fraction(base)
        numerator = _nonnegative_int(manifest.get("fps_num"))
        denominator = _nonnegative_int(manifest.get("fps_den"))
        if not numerator or not denominator:
            raise ValueError("LHE requires a positive source frame rate")
        # prepare_lhe_keyframes validates every packet on a zero-based CFR grid.
        # Check the manifest against that grid, but derive times only from PTS.
        step = Fraction(denominator, numerator) / clock
        if step.denominator != 1:
            raise ValueError("LHE clock must have an integral number of ticks per frame")
        frames = manifest.get("frames")
        if not isinstance(frames, list) or not 1 <= len(frames) <= 16_384:
            raise ValueError("expected 1 to 16384 LHE frames")
        records: list[FrameRecord] = []
        images: set[Path] = set()
        for ordinal, row in enumerate(frames, 1):
            if not isinstance(row, dict):
                raise ValueError(f"invalid LHE frame {ordinal}")
            pts = _nonnegative_int(row.get("pts"))
            index = _nonnegative_int(row.get("source_frame_idx"))
            if pts != index * step.numerator:
                raise ValueError("LHE source frame index and PTS disagree")
            ms = round(pts * clock * 1000)
            if records and (index <= records[-1].source_frame_idx or ms <= records[-1].timestamp_ms):
                raise ValueError("LHE frame index and millisecond clock must both increase")
            if "timestamp_ms" in row and _nonnegative_int(row["timestamp_ms"]) != ms:
                raise ValueError("LHE timestamp and PTS disagree")
            name = row.get("file")
            if not isinstance(name, str) or not re.fullmatch(r"[a-zA-Z0-9_-]{1,128}\.webp", name):
                raise ValueError("expected a local LHE WebP filename")
            image = path.parent / video_id / name
            if image.resolve() != image.absolute() or image in images:
                raise ValueError("expected a distinct direct LHE image path")
            images.add(image)
            if not 0 < image.stat().st_size <= 32 << 20:
                raise ValueError("invalid LHE image size")
            if hashlib.sha256(image.read_bytes()).hexdigest() != row.get("sha256"):
                raise ValueError(f"LHE image SHA-256 mismatch at {name}")
            records.append(FrameRecord(
                batch_id=batch_id, video_id=video_id, keyframe_ordinal=ordinal,
                source_frame_idx=index, pts=pts, time_base=base, timestamp_ms=ms,
                fps_num=numerator, fps_den=denominator, shot_id=f"lhe:{pts}",
                sampling_reasons=("lhe_small_pts",), image_uri=str(image.absolute()),
                video_uri=f"reference://{batch_id}/{video_id}", source_sha256=source,
                extractor_version=version,
            ))
        if error := _verify_images(list(images), workers=self.verify_workers):
            raise ValueError(error)
        return tuple(records)

    def _discover_v3c(
        self,
        *,
        part: V3cPart | None,
        videos: Sequence[str] | None,
    ) -> list[tuple[str, Path]]:
        keyframes_dir = self.data_root / "v3c" / "keyframes"
        if not keyframes_dir.is_dir():
            return []
        wanted = {item.strip() for item in videos if item.strip()} if videos else None
        results: list[tuple[str, Path]] = []
        # Explicit small batches should not stat every unrelated manifest on the drive.
        # Validate IDs before constructing paths and never pick up partial downloads.
        paths = (
            sorted(keyframes_dir.glob("*.json"))
            if wanted is None
            else [
                keyframes_dir / f"{item}.json"
                for item in sorted(wanted)
                if re.fullmatch(r"[0-9]{5}", item)
            ]
        )
        for json_path in paths:
            video_id = json_path.stem
            if not re.fullmatch(r"[0-9]{5}", video_id) or not json_path.is_file():
                continue
            try:
                vid_part = v3c_part_for_video_id(video_id)
            except ValueError:
                continue
            if part is not None and vid_part != part:
                continue
            results.append((video_id, json_path))
        return results

    def _discover_mvk(
        self,
        *,
        dataset: VbsDataset,
        location: str | None,
        videos: Sequence[str] | None,
    ) -> list[tuple[str, Path]]:
        meta_root = self.data_root / "mvk" / (
            "information/metadata" if dataset == "mvk1" else "mvk2"
        )
        if not meta_root.is_dir():
            return []
        wanted = {item.strip() for item in videos if item.strip()} if videos else None
        results: list[tuple[str, Path]] = []
        if wanted is not None and location is None:
            for video_id in sorted(wanted):
                loc, _, stem = video_id.rpartition("_")
                if not re.fullmatch(r"[\w -]+", loc) or not re.fullmatch(r"[0-9]{4}", stem):
                    continue
                path = meta_root / loc / f"{stem}.json"
                if path.is_file():
                    results.append((video_id, path))
            return results
        loc_dirs = (
            [meta_root / location]
            if location is not None
            else sorted(p for p in meta_root.iterdir() if p.is_dir())
        )
        for loc_dir in loc_dirs:
            if not loc_dir.is_dir():
                continue
            loc_name = loc_dir.name
            for json_path in sorted(loc_dir.glob("*.json")):
                if not json_path.is_file():
                    continue
                stem = json_path.stem
                if not re.fullmatch(r"[0-9]{4}", stem):
                    continue
                video_id = f"{loc_name}_{stem}"
                if wanted is not None and video_id not in wanted and not (location and stem in wanted):
                    continue
                results.append((video_id, json_path))
        return results

    def _build_v3c_video(
        self,
        *,
        batch_id: str,
        video_id: str,
        json_path: Path,
        payload: Mapping[str, Any],
        source_sha256: str,
        extractor_version: str,
    ) -> tuple[tuple[FrameRecord, ...], dict[str, Any] | None, str | None, VideoFailure | None]:
        shots = payload.get("shots")
        if not isinstance(shots, list) or not shots:
            return (), None, None, VideoFailure(video_id, str(json_path), "empty or invalid shots")

        if payload.get("video_id", video_id) != video_id:
            raise ValueError("video_id does not match the five-digit manifest name")
        if payload.get("n_msb", len(shots)) != len(shots):
            raise ValueError("shot count does not match n_msb")
        info, info_enc = self._read_v3c_info(video_id)
        fps_value: float | str | None = info.get("fps") if isinstance(info, Mapping) else None
        if fps_value is None:
            fps_value = self._read_v3c_msb_fps(video_id)
        fps = rational_fps(fps_value, default=25.0)
        fps_float = float(fps)

        video_dir = json_path.parent / video_id
        image_paths: list[Path] = []
        parsed_shots: list[tuple[int, int, int, int, int, Path]] = []
        source_bounds = None
        for idx, shot in enumerate(shots, 1):
            if not isinstance(shot, Mapping):
                return (
                    (),
                    None,
                    info_enc,
                    VideoFailure(video_id, str(json_path), f"invalid shot entry at {idx}"),
                )
            file_name = str(shot.get("file") or "").strip()
            if not file_name:
                return (
                    (),
                    None,
                    info_enc,
                    VideoFailure(video_id, str(json_path), f"missing shot file at {idx}"),
                )
            try:
                shot_num = int(shot.get("shot", idx))
                start_ms = shot["start_ms"]
                end_ms = _nonnegative_int(shot["end_ms"])
                frame_ms = _nonnegative_int(shot["frame_ms"])
                if type(start_ms) is int and start_ms < 0:
                    # Some MSB files start at frame zero before the playback clock.
                    # Preserve the source boundary in the shot ID and the actual frame time.
                    source_bounds = self._msb_rows(video_id)
                    if not (
                        idx == shot_num == 1
                        and shot.get("inside") is True
                        and len(source_bounds) == len(shots)
                        and source_bounds[0]["startframe"] == "0"
                        and round(Fraction(source_bounds[0]["starttime"]) * 1000) == start_ms
                        and round(Fraction(source_bounds[0]["endtime"]) * 1000) == end_ms
                    ):
                        raise ValueError("unverified negative MSB start")
                else:
                    start_ms = _nonnegative_int(start_ms)
                if not start_ms <= frame_ms <= end_ms:
                    # T-11 permits one millisecond of MSB timestamp quantization.
                    # Check the original row, never clamp the selected frame's time.
                    if source_bounds is None:
                        source_bounds = self._msb_rows(video_id)
                    if not (
                        start_ms <= end_ms
                        and shot.get("inside") is True
                        and shot_num == idx
                        and len(source_bounds) == len(shots)
                        and start_ms - 1 <= frame_ms <= end_ms + 1
                        and round(Fraction(source_bounds[idx - 1]["starttime"]) * 1000) == start_ms
                        and round(Fraction(source_bounds[idx - 1]["endtime"]) * 1000) == end_ms
                    ):
                        raise ValueError(f"frame_ms={frame_ms} outside [{start_ms}, {end_ms}]")
            except (KeyError, TypeError, ValueError, ZeroDivisionError) as exc:
                return (
                    (),
                    None,
                    info_enc,
                    VideoFailure(video_id, str(json_path), f"bad shot timing at {idx}: {exc}"),
                )
            img_path = _image_path(video_dir, file_name)
            image_paths.append(img_path)
            parsed_shots.append((idx, shot_num, start_ms, end_ms, frame_ms, img_path))

        img_err = _verify_images(image_paths, workers=self.verify_workers)
        if img_err is not None:
            return (), None, info_enc, VideoFailure(video_id, str(json_path), img_err)

        records: list[FrameRecord] = []
        prev_source_idx = -1
        for ordinal, shot_num, start_ms, end_ms, frame_ms, img_path in parsed_shots:
            est_idx = max(0, int(round(frame_ms * fps_float / 1000.0)))
            if est_idx <= prev_source_idx:
                est_idx = prev_source_idx + 1
            prev_source_idx = est_idx
            records.append(
                FrameRecord(
                    batch_id=batch_id,
                    video_id=video_id,
                    keyframe_ordinal=ordinal,
                    source_frame_idx=est_idx,
                    pts=frame_ms,
                    time_base="1/1000",
                    timestamp_ms=frame_ms,
                    fps_num=fps.numerator,
                    fps_den=fps.denominator,
                    shot_id=f"shot:{shot_num}:{start_ms}-{end_ms}",
                    sampling_reasons=("vbs_msb_midpoint",) if start_ms <= frame_ms <= end_ms
                    else ("vbs_msb_midpoint", "verified_msb_rounding_1ms"),
                    image_uri=str(img_path),
                    video_uri=f"reference://{batch_id}/{video_id}",
                    source_sha256=source_sha256,
                    extractor_version=extractor_version,
                )
            )

        meta_doc, _ = self._build_metadata_only(
            dataset="v3c", batch_id=batch_id, video_id=video_id, json_path=json_path,
            payload=payload, first_frame=records[0], v3c_info=info or {},
        )
        return tuple(records), meta_doc, info_enc, None

    def _build_mvk1_video(
        self,
        *,
        batch_id: str,
        video_id: str,
        json_path: Path,
        payload: Mapping[str, Any],
        source_sha256: str,
        extractor_version: str,
    ) -> tuple[tuple[FrameRecord, ...], dict[str, Any] | None, VideoFailure | None]:
        selected_raw = payload.get("selected_frames")
        frame_entries: list[tuple[str, str]] = []
        if (
            isinstance(selected_raw, list)
            and selected_raw
            and isinstance(selected_raw[0], Mapping)
            and isinstance(selected_raw[0].get("id"), list)
        ):
            ids = selected_raw[0].get("id") or []
            paths = selected_raw[0].get("path") or []
            if len(ids) != len(paths):
                return (
                    (),
                    None,
                    VideoFailure(video_id, str(json_path), "misaligned selected_frames arrays"),
                )
            frame_entries = [(str(fid), str(rel)) for fid, rel in zip(ids, paths, strict=True)]
        elif isinstance(selected_raw, list):
            for item in selected_raw:
                if not isinstance(item, Mapping) or not item.get("id") or not item.get("path"):
                    raise ValueError("incomplete selected_frames entry")
                frame_entries.append((str(item["id"]), str(item["path"])))

        if not frame_entries:
            return (), None, VideoFailure(video_id, str(json_path), "empty selected_frames")

        fps = rational_fps(payload.get("fps"), default=30.0)
        fps_float = float(fps)
        duration_s = parse_duration_seconds(payload.get("duration"))
        mvk_root = self.data_root / "mvk"
        msb_lookup = self._load_mvk1_msb()

        image_paths: list[Path] = []
        resolved_rows: list[tuple[int, str, Path]] = []
        for ordinal, (frame_id, rel_path) in enumerate(frame_entries, 1):
            if not frame_id.isdecimal() or int(frame_id) != ordinal:
                raise ValueError("selected frame IDs must start at 1 and be consecutive")
            img_path = _image_path(mvk_root, rel_path)
            if (img_path.parent.name != json_path.parent.name
                    or img_path.stem != f"{json_path.stem}_{frame_id}"):
                raise ValueError("MVK1 image location, stem or frame ID does not match metadata")
            image_paths.append(img_path)
            resolved_rows.append((ordinal, frame_id, img_path))

        img_err = _verify_images(image_paths, workers=self.verify_workers)
        if img_err is not None:
            return (), None, VideoFailure(video_id, str(json_path), img_err)

        records: list[FrameRecord] = []
        prev_source_idx = -1
        for ordinal, frame_id, img_path in resolved_rows:
            msb_entry = msb_lookup.get((video_id, frame_id))
            if msb_entry is not None:
                est_idx, ts_ms = msb_entry
                if duration_s > 0:
                    dur_ms = int(round(duration_s * 1000.0))
                    if dur_ms > 0 and ts_ms >= dur_ms:
                        ts_ms = max(0, dur_ms - 1)
            else:
                ts_ms = mvk1_frame_timestamp_ms(ordinal, duration_s=duration_s)
                est_idx = max(0, int(round(ts_ms * fps_float / 1000.0)))
            if est_idx <= prev_source_idx:
                est_idx = prev_source_idx + 1
            prev_source_idx = est_idx
            records.append(
                FrameRecord(
                    batch_id=batch_id,
                    video_id=video_id,
                    keyframe_ordinal=ordinal,
                    source_frame_idx=est_idx,
                    pts=ts_ms,
                    time_base="1/1000",
                    timestamp_ms=ts_ms,
                    fps_num=fps.numerator,
                    fps_den=fps.denominator,
                    shot_id=f"mvk1:{frame_id}",
                    sampling_reasons=("mvk1_selected_1fps",),
                    image_uri=str(img_path),
                    video_uri=f"reference://{batch_id}/{video_id}",
                    source_sha256=source_sha256,
                    extractor_version=extractor_version,
                )
            )

        meta_doc, _ = self._build_metadata_only(
            dataset="mvk1", batch_id=batch_id, video_id=video_id, json_path=json_path,
            payload=payload, first_frame=records[0],
        )
        return tuple(records), meta_doc, None

    def _build_mvk2_video(
        self,
        *,
        batch_id: str,
        video_id: str,
        json_path: Path,
        payload: Mapping[str, Any],
        source_sha256: str,
        extractor_version: str,
    ) -> tuple[tuple[FrameRecord, ...], dict[str, Any] | None, VideoFailure | None]:
        _verify_mvk2_receipts(video_id, json_path, payload)
        frames_raw = payload.get("frames")
        if not isinstance(frames_raw, list) or not frames_raw:
            return (), None, VideoFailure(video_id, str(json_path), "empty or invalid frames")

        fps = rational_fps(payload.get("fps"), default=30.0)
        image_paths: list[Path] = []
        parsed_frames: list[tuple[int, str, int, int, Path]] = []
        for ordinal, entry in enumerate(frames_raw, 1):
            if not isinstance(entry, Mapping):
                return (
                    (),
                    None,
                    VideoFailure(video_id, str(json_path), f"invalid frame entry at {ordinal}"),
                )
            file_name = str(entry.get("file") or "").strip()
            if not file_name:
                return (
                    (),
                    None,
                    VideoFailure(video_id, str(json_path), f"missing frame file at {ordinal}"),
                )
            try:
                frame_id = str(entry.get("id") or f"{ordinal:05d}")
                time_ms = _nonnegative_int(entry["time_ms"])
                frame_idx = _nonnegative_int(entry["frame_idx"])
                if parsed_frames and (
                    frame_idx <= parsed_frames[-1][3] or time_ms < parsed_frames[-1][2]
                ):
                    raise ValueError("non-monotonic MVK2 frame_idx or time_ms")
            except (KeyError, TypeError, ValueError) as exc:
                return (
                    (),
                    None,
                    VideoFailure(video_id, str(json_path), f"bad frame timing at {ordinal}: {exc}"),
                )
            if not file_name.startswith(json_path.stem + "_"):
                raise ValueError("MVK2 image does not match manifest stem")
            img_path = _image_path(json_path.parent, file_name)
            image_paths.append(img_path)
            parsed_frames.append((ordinal, frame_id, time_ms, frame_idx, img_path))

        img_err = _verify_images(image_paths, workers=self.verify_workers)
        if img_err is not None:
            return (), None, VideoFailure(video_id, str(json_path), img_err)

        records: list[FrameRecord] = []
        for ordinal, frame_id, time_ms, frame_idx, img_path in parsed_frames:
            records.append(
                FrameRecord(
                    batch_id=batch_id,
                    video_id=video_id,
                    keyframe_ordinal=ordinal,
                    source_frame_idx=frame_idx,
                    pts=time_ms,
                    time_base="1/1000",
                    timestamp_ms=time_ms,
                    fps_num=fps.numerator,
                    fps_den=fps.denominator,
                    shot_id=f"mvk2:{frame_id}",
                    sampling_reasons=("mvk2_stream_1fps",),
                    image_uri=str(img_path),
                    video_uri=f"reference://{batch_id}/{video_id}",
                    source_sha256=source_sha256,
                    extractor_version=extractor_version,
                )
            )

        meta_doc, _ = self._build_metadata_only(
            dataset="mvk2", batch_id=batch_id, video_id=video_id, json_path=json_path,
            payload=payload, first_frame=records[0],
        )
        return tuple(records), meta_doc, None

    def import_whisper_asr(
        self,
        *,
        batch_id: str = "vbs-v3c",
        repository: ArtifactRepository | None = None,
        ledger: JobLedger | None = None,
        asr_store: Any | None = None,
        parts: Sequence[V3cPart] | None = None,
        archive_paths: Sequence[str | Path] | None = None,
        allowed_videos: set[str] | None = None,
        dry_run: bool = False,
        force: bool = False,
        chunk_size: int = 50_000,
    ) -> WhisperAsrImportReport:
        """Stream Whisper ``.srt`` transcripts directly from ZIPs without disk extraction."""

        batch_id = _batch_for("v3c", batch_id)
        if chunk_size < 1:
            raise ValueError("chunk_size must be positive")
        if not dry_run and repository is None and asr_store is None:
            raise ValueError("at least one of repository or asr_store is required unless dry_run")

        report = WhisperAsrImportReport(batch_id=batch_id, dry_run=dry_run)
        selected_parts = tuple(parts) if parts else ("V3C1", "V3C2", "V3C3")
        zips = (
            [Path(p) for p in archive_paths]
            if archive_paths is not None
            else [
                self.whisper_dir / f"{part_name}.zip"
                for part_name in selected_parts
            ]
        )

        if not dry_run and ledger is not None:
            ledger.register_batch(
                batch_id,
                "vbs2027",
                source_label=f"vbs2027:whisper:{self.whisper_dir}",
            )
        enc_counter: Counter[str] = Counter()
        targets = {}
        if repository is not None:
            targets["vbs_asr"] = "sqlite://text"
        if asr_store is not None:
            targets["vbs_asr_meili"] = "meili://asr"
        completed = {
            name: self._completed_stage_fingerprints(
                ledger, batch_id=batch_id, stage_name=name, video_ids=allowed_videos
            )
            for name in targets
        } if not dry_run else {}
        index_ready = False
        seen: set[str] = set()
        pending_segments: list[TextSegment] = []
        pending_meili_docs: list[dict[str, Any]] = []
        pending_ledger_entries: list[tuple[str, str, str, int]] = []
        asr_fingerprint_prefix = "vbs-whisper-srt-v1"

        def flush_pending() -> None:
            nonlocal index_ready
            if repository is not None and pending_segments:
                repository.upsert_text_segments(
                    pending_segments, fingerprint=asr_fingerprint_prefix, index_ready=True
                )
            if asr_store is not None and pending_meili_docs:
                if not index_ready:
                    asr_store.create_index()
                    index_ready = True
                asr_store.add_documents(pending_meili_docs, batch_size=25_000)
                report.meili_indexed_documents += len(pending_meili_docs)
            if ledger is not None:
                for vid, src_sha, fp, seg_count in pending_ledger_entries:
                    ledger.register_vbs_transcript(batch_id, vid)
                    for name, uri in targets.items():
                        if completed[name].get(vid) == fp:
                            continue
                        ledger.start_stage(batch_id, vid, name, fp, transcript_only=True)
                        ledger.complete_stage(
                            batch_id, vid, name,
                            artifacts=(
                                ArtifactSpec(name, f"{uri}/{batch_id}/{vid}", fp, src_sha, seg_count),
                            ),
                        )
            pending_segments.clear()
            pending_meili_docs.clear()
            pending_ledger_entries.clear()

        for zip_path in zips:
            try:
                source = zipfile.ZipFile(zip_path)
            except (OSError, zipfile.BadZipFile) as exc:
                report.failed_files.append({"file": str(zip_path), "reason": str(exc)})
                continue
            report.archives_scanned += 1
            with source as archive:
                for info in archive.infolist():
                    member_path = PurePosixPath(info.filename.replace("\\", "/"))
                    if (
                        info.is_dir()
                        or member_path.is_absolute()
                        or ".." in member_path.parts
                        or member_path.suffix.casefold() != ".srt"
                    ):
                        continue
                    video_id = member_path.stem
                    if allowed_videos is not None and video_id not in allowed_videos:
                        continue
                    report.total_srt_files += 1
                    file_name = f"{zip_path.name}:{info.filename}"
                    try:
                        if not re.fullmatch(r"[0-9]{5}", video_id) or video_id in seen:
                            raise ValueError("invalid or duplicate V3C video ID")
                        v3c_part_for_video_id(video_id)
                        raw = archive.read(info)
                        src_sha = hashlib.sha256(raw).hexdigest()
                        video_fp = f"{asr_fingerprint_prefix}:{src_sha[:24]}"
                        decoded, used_enc = decode_bytes_with_fallback(raw)
                        enc_counter[used_enc] += 1
                        seen.add(video_id)
                        report.files_with_replacement_chars += int("\ufffd" in decoded)
                        if not decoded.strip():
                            report.empty_srt_files += 1
                        if any(done.get(video_id, video_fp) != video_fp for done in completed.values()):
                            raise ValueError("changed SRT needs review before replacing existing cues")
                        pending = {
                            name for name, done in completed.items()
                            if force or done.get(video_id) != video_fp
                        }
                        if not dry_run and not pending:
                            report.skipped_videos += 1
                            continue
                        segments = parse_srt_segments(decoded, batch_id=batch_id, video_id=video_id)
                        if decoded.strip() and not segments:
                            raise ValueError("non-empty SRT has no usable cues")
                    except (OSError, ValueError, zipfile.BadZipFile) as exc:
                        report.failed_files.append({"file": file_name, "reason": str(exc)})
                        continue

                    report.imported_videos += 1
                    report.total_segments += len(segments)
                    if dry_run:
                        continue
                    if "vbs_asr" in pending:
                        pending_segments.extend(segments)
                    if "vbs_asr_meili" in pending:
                        pending_meili_docs.extend(
                            {"id": seg.segment_id, **seg.to_dict(), "text": seg.text_nfc}
                            for seg in segments
                        )
                    pending_ledger_entries.append((video_id, src_sha, video_fp, len(segments)))
                    if (max(len(pending_segments), len(pending_meili_docs)) >= chunk_size
                            or len(pending_ledger_entries) >= 2_500):
                        flush_pending()

        flush_pending()
        report.encodings = dict(enc_counter)
        if not dry_run and ledger is not None and (report.imported_videos or report.skipped_videos):
            restored = ledger.restore_legacy_whisper_batch(batch_id)
            if report.imported_videos or restored:
                ledger.bump_retrieval_generation(batch_id)
        return report
