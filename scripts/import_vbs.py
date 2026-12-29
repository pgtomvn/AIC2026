"""Idempotent VBS 2027 keyframe, catalog, SigLIP2 embedding, Qdrant, and Whisper ASR CLI."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if not __package__:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.indexing.text_store import TextStore
from src.ingest.artifacts import ArtifactRepository
from src.ingest.ledger import JobLedger
from src.ingest.vbs_importer import (
    DEFAULT_BATCH_BY_DATASET,
    VbsImporter,
    resolve_vbs_data_root,
    v3c_part_for_video_id,
)
from src.ingest.vbs_state import vbs_embedding_root, vbs_state_config
from src.utils.io_helpers import load_config, validate_batch_identifier


def _project_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        choices=tuple(DEFAULT_BATCH_BY_DATASET),
        required=True,
        help="VBS dataset family to import",
    )
    parser.add_argument(
        "--part",
        choices=("V3C1", "V3C2", "V3C3"),
        help="Optional V3C part filter (only valid with --dataset v3c)",
    )
    parser.add_argument(
        "--location",
        help="Optional MVK location directory filter (for --dataset mvk1 or mvk2)",
    )
    parser.add_argument(
        "--full",
        action="store_true",
        help="Allow a dataset-wide import when no bounded selector is supplied",
    )
    parser.add_argument(
        "--limit",
        type=int,
        help="Maximum number of newly eligible videos to import in this pass",
    )
    parser.add_argument(
        "--videos",
        nargs="+",
        help="Explicit video IDs (e.g. 17236 or Ambon_Apr2012_0001) to import",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate JSON manifests, images, and optional SRT zips without writing state",
    )
    parser.add_argument(
        "--batch-id",
        help="Override target batch ID (default: vbs-v3c, vbs-mvk1, vbs-mvk2, or vbs-lhe)",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        help="Root containing v3c/keyframes, mvk/, lhe/ and whisper_transcripts/ (overrides AIC_VBS_DATA_ROOT)",
    )
    parser.add_argument(
        "--v3c-metadata-root",
        type=Path,
        help="Root containing V3C1/{info,msb}.tar.gz, V3C2/{info,msb}, V3C3/{info,msb}",
    )
    parser.add_argument(
        "--whisper-dir",
        type=Path,
        help="Directory containing V3C1.zip, V3C2.zip, V3C3.zip Whisper SRT archives",
    )
    parser.add_argument(
        "--verify-workers",
        type=int,
        default=4,
        help="Worker threads for full image decoding and validation",
    )
    parser.add_argument(
        "--skip-keyframes",
        action="store_true",
        help="Skip keyframe import (useful when running --import-asr standalone)",
    )
    parser.add_argument(
        "--import-asr",
        action="store_true",
        help="Import Whisper .srt segments directly from V3C{1,2,3}.zip (for --dataset v3c)",
    )
    parser.add_argument(
        "--asr-scope",
        choices=("all", "keyframes"),
        help="Select transcripts for imported keyframes or explicitly opt into all transcripts",
    )
    parser.add_argument(
        "--index-meili",
        action="store_true",
        help="Index catalog metadata (and ASR segments when --import-asr is set) into Meilisearch",
    )
    parser.add_argument(
        "--embed",
        action="store_true",
        help="Build or resume per-video float16 SigLIP2 embeddings on GPU",
    )
    parser.add_argument(
        "--embeddings-dir",
        type=Path,
        help="Override AIC_EMBEDDINGS_DIR for this command (default base: <data-root>/embeddings)",
    )
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-batch-size", type=int, default=128)
    parser.add_argument("--embed-workers", type=int, default=8)
    parser.add_argument(
        "--index-qdrant",
        action="store_true",
        help="Incrementally upsert per-video embeddings into Qdrant with int8 quantization",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-import / re-embed videos even when matching fingerprints already exist",
    )
    parser.add_argument(
        "--report-out",
        type=Path,
        help="Optional path to save the structured JSON import report",
    )
    return parser


def _ensure_loopback_no_proxy() -> None:
    existing = [item.strip() for item in os.environ.get("NO_PROXY", "").split(",") if item.strip()]
    for host in ("127.0.0.1", "localhost", "::1"):
        if host not in existing:
            existing.append(host)
    os.environ["NO_PROXY"] = ",".join(existing)
    os.environ["no_proxy"] = os.environ["NO_PROXY"]


def run_import(
    argv: list[str] | None = None, *, importer: VbsImporter | None = None, encoder: Any = None,
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run one bounded import. The caller owns any reusable importer and encoder."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.part is not None and args.dataset != "v3c":
        parser.error("--part is only valid with --dataset v3c")
    if args.location is not None and args.dataset not in {"mvk1", "mvk2"}:
        parser.error("--location is only valid with --dataset mvk1 or mvk2")
    if args.import_asr and args.dataset != "v3c":
        parser.error("--import-asr is only valid with --dataset v3c")
    if args.limit is not None and (args.limit < 1 or args.skip_keyframes):
        parser.error("--limit requires keyframe import and a positive number")
    transcripts_only = (
        args.skip_keyframes and args.import_asr and args.asr_scope == "all"
        and not (args.embed or args.index_qdrant)
    )
    if not (args.dry_run or args.full or args.limit or args.videos or args.part
            or args.location or transcripts_only):
        parser.error("select --limit, --videos, --part or --location, or explicitly pass --full")
    if args.location and (Path(args.location).name != args.location or args.location == ".."):
        parser.error("--location must name a single MVK directory")
    if args.skip_keyframes and args.dry_run and args.asr_scope == "keyframes":
        parser.error("omit --skip-keyframes to dry-run keyframe-scoped ASR")
    if args.dataset in {"mvk1", "mvk2"} and not args.location and any(
        v.isdigit() for v in args.videos or ()
    ):
        parser.error("MVK stems require --location or a full Location_0001 video ID")

    batch_id = validate_batch_identifier(args.batch_id or DEFAULT_BATCH_BY_DATASET[args.dataset])
    _ensure_loopback_no_proxy()
    config = load_config() if config is None else {**config, "data": dict(config["data"])}
    # A source-only validation never opens either SQLite store. Keep it portable.
    if not args.dry_run:
        config = vbs_state_config(config, batch_id, root=args.data_root)
    default = DEFAULT_BATCH_BY_DATASET[args.dataset]
    if batch_id != default and not batch_id.startswith(default + "-"):
        parser.error(f"--batch-id must be {default} or {default}-<suffix>")
    data_root = resolve_vbs_data_root(config, args.data_root)
    if not data_root.is_dir():
        parser.error(f"VBS data root is missing: {data_root}")
    config.setdefault("data", {})["vbs_data_root"] = str(data_root)

    if importer is not None and importer.data_root.resolve() != data_root.resolve():
        raise ValueError("importer and requested roots differ")
    importer = importer or VbsImporter(
        data_root=data_root,
        v3c_metadata_root=args.v3c_metadata_root,
        whisper_dir=args.whisper_dir,
        verify_workers=args.verify_workers,
    )

    repository: ArtifactRepository | None = None
    ledger: JobLedger | None = None
    metadata_store: TextStore | None = None
    asr_store: TextStore | None = None

    if not args.dry_run:
        repository = ArtifactRepository(_project_path(config["data"]["artifact_db"]))
        repository.initialize()
        ledger = JobLedger(_project_path(config["data"]["catalog_db"]))
        ledger.initialize()
        if args.index_meili:
            meili = config["services"]["meilisearch"]
            metadata_store = TextStore(
                url=meili["url"],
                api_key=meili.get("api_key"),
                index_name=meili["indexes"]["metadata"],
                task_timeout_ms=900_000,
            )
            asr_store = TextStore(
                url=meili["url"],
                api_key=meili.get("api_key"),
                index_name=meili["indexes"]["asr"],
                task_timeout_ms=900_000,
            )

    summary: dict[str, Any] = {
        "dataset": args.dataset,
        "batch_id": batch_id,
        "data_root": str(data_root),
        "dry_run": args.dry_run,
    }

    probe_encoder = encoder
    target_emb_dir = None
    if not args.dry_run and (args.embed or args.index_qdrant):
        from src.embedding.siglip_encoder import SigLIP2Encoder

        visual = config["models"]["visual"]
        probe_encoder = encoder or SigLIP2Encoder(
            visual["model_name"],
            revision=visual.get("revision"),
            device=visual["device"],
            batch_size=max(1, int(args.batch_size)),
            max_batch_size=max(int(args.batch_size), int(args.max_batch_size)),
            cache_dir=_project_path(visual["cache_dir"]),
            local_files_only=bool(visual.get("local_files_only", True)),
        )
        base = args.embeddings_dir or vbs_embedding_root(config, data_root)
        target_emb_dir = (
            base if args.embeddings_dir is not None and base.name == probe_encoder.fingerprint
            else base / batch_id / probe_encoder.fingerprint
        )

    vector_probe = None
    collection_ready = False
    active_videos: set[str] | None = None

    def resume_ready(vid: str) -> bool:
        """A bounded retry must check downstream files even after frame commit."""
        nonlocal vector_probe, collection_ready, active_videos
        from scripts.build_embeddings import _existing_output_is_compatible

        assert repository is not None and target_emb_dir is not None
        frames = list(repository.iter_frames(batch_id=batch_id, video_id=vid, index_ready_only=True))
        if not frames:
            raise ValueError("completed stage has no canonical frame")
        check_receipt = None
        if args.index_qdrant:
            from scripts.index_vectors import _mapping_fingerprint, vbs_vector_probe

            assert ledger is not None
            if active_videos is None:
                active_videos = set(ledger.list_video_ids(batch_id, active_only=True))
            if vid not in active_videos:
                return False
            if vector_probe is None:
                vector_probe = vbs_vector_probe(config, batch_id)
                collection_ready = vector_probe.is_available()
            if not collection_ready:
                return False
            record = ledger.get_stage(batch_id, vid, "qdrant_vectors")

            def verify_receipt(mapping: dict, matrix: Any) -> bool:
                return record is not None and record["fingerprint"] == _mapping_fingerprint(
                    mapping, matrix, vector_probe.collection_name, resume_prefixes["qdrant_vectors"]
                )

            check_receipt = verify_receipt

        if not _existing_output_is_compatible(
            target_emb_dir / f"{vid}.npy", target_emb_dir / f"{vid}.json",
            frames=frames, model_fingerprint=probe_encoder.fingerprint,
            vector_dimension=int(visual["embedding_dim"]), verify_receipt=check_receipt,
        ):
            return False
        return not args.index_qdrant or vector_probe.has_points(
            [f"{batch_id}:{vid}:{frame.source_frame_idx}" for frame in frames]
        )

    video_ids: set[str] | None = None
    if not args.skip_keyframes:
        resume_stages = []
        resume_prefixes = {}
        if args.index_qdrant:
            from scripts.index_vectors import vector_receipt_prefix

            resume_stages.append("qdrant_vectors")
            resume_prefixes["qdrant_vectors"] = vector_receipt_prefix(
                config["services"]["qdrant"], batch_id
            )
        if args.import_asr:
            resume_stages.append("vbs_asr_meili" if args.index_meili else "vbs_asr")
        kf_report = importer.import_keyframes(
            dataset=args.dataset,
            repository=repository,
            ledger=ledger,
            metadata_store=metadata_store,
            batch_id=batch_id,
            part=args.part,
            location=args.location,
            limit=args.limit,
            videos=args.videos,
            resume_stages=resume_stages,
            resume_prefixes=resume_prefixes,
            resume_ready=resume_ready if args.limit and target_emb_dir is not None else None,
            dry_run=args.dry_run,
            force=args.force,
        )
        summary["keyframes"] = kf_report.to_dict()
        video_ids = set(kf_report.ready_video_ids)
    elif repository is not None and (
        args.embed or args.index_qdrant or args.asr_scope == "keyframes"
    ):
        video_ids = set(repository.video_frame_counts(batch_id))
        if args.part:
            video_ids = {v for v in video_ids if v3c_part_for_video_id(v) == args.part}
        if args.location:
            video_ids = {v for v in video_ids if v.rsplit("_", 1)[0] == args.location}
        if args.videos:
            requested = {
                f"{args.location}_{v}" if args.location and v.isdigit() else v
                for v in args.videos
            }
            video_ids &= requested

    if args.import_asr:
        scope = args.asr_scope or ("all" if args.skip_keyframes else "keyframes")
        allowed_asr_videos = video_ids if scope == "keyframes" else (
            set(args.videos) if args.videos else None
        )
        asr_parts = (args.part,) if args.part is not None else None
        asr_report = importer.import_whisper_asr(
            batch_id=batch_id,
            repository=repository,
            ledger=ledger,
            asr_store=asr_store,
            parts=asr_parts,
            allowed_videos=allowed_asr_videos,
            dry_run=args.dry_run,
            force=args.force,
        )
        summary["asr"] = asr_report.to_dict()

    if target_emb_dir is not None and video_ids:
        from scripts.build_embeddings import build_embeddings_for_batch
        from scripts.index_vectors import index_embeddings_directory

        if args.embed:
            log_path = _project_path(f"logs/vbs_embed_{args.dataset}.log")
            embed_summary = build_embeddings_for_batch(
                batch_id=batch_id,
                video_ids=video_ids,
                config=config,
                output_dir=target_emb_dir,
                force=args.force,
                batch_size=args.batch_size,
                max_batch_size=args.max_batch_size,
                workers=args.embed_workers,
                log_file=log_path,
                encoder=probe_encoder,
            )
            if encoder is None:
                probe_encoder.unload()
            summary["embeddings"] = embed_summary
            video_ids.difference_update(embed_summary["failed_videos"])

        if args.index_qdrant and video_ids:
            qdrant_summary = index_embeddings_directory(
                embeddings_dir=target_emb_dir,
                collection="native_frames",
                batch_id=batch_id,
                video_ids=video_ids,
                recreate=False,
                skip_indexed=True,
                force=args.force,
                config=config,
            )
            if ledger is not None:
                ledger.activate_batch_if_ready(batch_id)
            summary["qdrant"] = qdrant_summary

    if args.report_out is not None:
        args.report_out.parent.mkdir(parents=True, exist_ok=True)
        args.report_out.write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    return summary


def main(argv: list[str] | None = None) -> int:
    summary = run_import(argv)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return int(any(summary.get(section, {}).get("failed_count", 0)
                   for section in ("keyframes", "asr", "embeddings")))


if __name__ == "__main__":
    raise SystemExit(main())
