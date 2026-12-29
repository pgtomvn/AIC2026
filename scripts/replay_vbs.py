"""Run an offline VBS-Archive replay or search manually with successive hints."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import asdict
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from src.embedding.siglip_encoder import SigLIP2Encoder
from src.evaluation.vbs_actions import read_actions, score_actions
from src.evaluation.vbs_archive import load_archive
from src.evaluation.vbs_replay import compare, evaluate, query_texts, reveals
from src.evaluation.vbs_search import interleave_visual, visual_rankings, whisper_rankings
from src.evaluation.vbs_visione import VisioneTextEncoder
from src.query.vbs_decomposition import VERSION, context_id, decode_choice
from src.retrieval.vbs_hints import plan_hints


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="VBS-Archive root containing 2025 and 2026")
    parser.add_argument("--hint", action="append", help="Repeat for successive local search clues")
    parser.add_argument(
        "--include-unused", action="store_true", help="Report unused templates separately"
    )
    parser.add_argument(
        "--limit", type=int, default=100, help="Number of distinct videos per ranking"
    )
    parser.add_argument(
        "--out", type=Path, help="Write a new JSON report, otherwise print to stdout"
    )
    parser.add_argument(
        "--decompositions", type=Path, help="Frozen local choices from decompose_vbs.py"
    )
    parser.add_argument("--kist-only", action="store_true", help="Restrict archive replay to KIST")
    parser.add_argument(
        "--action-labels", type=Path, help="Reviewed action anchors for KIST final reveals"
    )
    parser.add_argument(
        "--visione-model", type=Path, help="Use local CLIP H/14 for a VISIONE panel"
    )
    parser.add_argument(
        "--visione-panel",
        type=Path,
        help="Interleave this CLIP panel with --matrices SigLIP2 by rank only",
    )
    backend = parser.add_mutually_exclusive_group(required=True)
    backend.add_argument(
        "--whisper", type=Path, help="Directory containing V3C1.zip through V3C3.zip"
    )
    backend.add_argument(
        "--matrices", type=Path, nargs="+", help="Local V3C matrix directories in a single space"
    )
    args = parser.parse_args(argv)
    if bool(args.archive) == bool(args.hint) or (args.hint and args.include_unused):
        parser.error("choose --archive [--include-unused] or one or more --hint values")
    if not 10 <= args.limit <= 28450:
        parser.error("--limit must be between 10 and 28450")
    if args.out and args.out.exists():
        parser.error("--out already exists, choose a new file")
    if args.decompositions and args.whisper:
        parser.error("ordered decomposition requires timestamped visual matrices")
    if args.visione_model and not args.matrices:
        parser.error("--visione-model requires --matrices")
    if args.visione_panel and not args.visione_model:
        parser.error("--visione-panel requires --visione-model")
    if args.kist_only and not args.archive:
        parser.error("--kist-only requires --archive")
    if args.action_labels and not (args.archive and args.matrices):
        parser.error("--action-labels requires --archive and --matrices")

    metadata = {}
    cases = []
    if args.archive:
        tasks = [
            task
            for year in (2025, 2026)
            for task in load_archive(args.archive, year)
            if (args.include_unused or task.played) and (not args.kist_only or task.kind == "KIST")
        ]
        queries = query_texts(tasks)
        if args.action_labels:
            raw = args.action_labels.read_bytes()
            cases = read_actions(json.loads(raw), tasks)
            metadata["action_labels_sha256"] = hashlib.sha256(raw).hexdigest()
        sources = [args.archive / str(y) / f"VBS{y}_run_filtered.json" for y in (2025, 2026)]
        chat = args.archive / "2025" / "vbs_zoom_logs.txt"
        if chat.is_file():
            sources.append(chat)
        metadata["source_sha256"] = {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sources
        }
    else:
        plan = plan_hints(args.hint)
        queries = list(dict.fromkeys((plan.latest, *plan.queries)))
    if not queries:
        parser.error("no usable queries")

    if args.whisper:
        metadata["backend"] = "whisper_txt_fts5_bm25"
        rankings = whisper_rankings(args.whisper, queries, args.limit)
    else:
        settings = yaml.safe_load((ROOT / "config/settings.yaml").read_text(encoding="utf-8"))
        visual = settings["models"]["visual"]
        plans = {}
        if args.decompositions:
            raw = args.decompositions.read_bytes()
            receipt = json.loads(raw)
            model = settings["assistant"]["vbs_decomposition"]
            if (receipt.get("version"), receipt.get("model"), receipt.get("digest")) != (
                VERSION,
                model["model"],
                model["digest"],
            ):
                parser.error("incompatible decomposition version or model")
            contexts = (
                {p.context for t in tasks if t.kind == "KIST" for _, p in reveals(t)}
                if args.archive
                else {plan.context}
            )
            for text in sorted(contexts):
                key = context_id(text)
                if key not in receipt["choices"]:
                    parser.error("missing decomposition for a requested reveal")
                plans[text] = decode_choice(text, receipt["choices"][key])
            metadata["decomposition"] = {
                "sha256": hashlib.sha256(raw).hexdigest(),
                "contexts": len(plans),
                "model": model["model"],
                "version": VERSION,
            }
        if args.visione_model and not args.visione_panel:
            encoder = VisioneTextEncoder(args.visione_model)
            metadata["backend"] = "visione_clip_h14_cpu"
        else:
            encoder = SigLIP2Encoder(
                visual["model_name"],
                revision=visual["revision"],
                device="cpu",
                cache_dir=ROOT / visual["cache_dir"],
                local_files_only=True,
            )
            metadata["backend"] = "siglip2_cpu"
        metadata["model_fingerprint"] = encoder.fingerprint
        rankings = visual_rankings(
            args.matrices,
            queries,
            args.limit,
            encoder,
            decompositions=plans,
            action_steps=[case.phrases for case in cases],
        )
        if args.visione_panel:
            encoder.unload()
            clip = VisioneTextEncoder(args.visione_model)
            panel = visual_rankings(
                [args.visione_panel],
                queries,
                args.limit,
                clip,
                decompositions=plans,
                action_steps=[case.phrases for case in cases],
            )
            metadata["backend"] = "siglip2_then_visione_by_rank"
            metadata["panels"] = [
                {"fingerprint": encoder.fingerprint, "videos": len(rankings.available)},
                {"fingerprint": clip.fingerprint, "videos": len(panel.available)},
            ]
            del metadata["model_fingerprint"]
            rankings = interleave_visual(rankings, panel, args.limit)
    if args.archive:
        report = evaluate(tasks, rankings, args.limit)
        if cases:
            report["action_localization"] = score_actions(cases, rankings)
    else:
        report = {
            "videos": len(rankings.available),
            "results": {
                method: [asdict(match) for match in matches]
                for method, matches in compare(plan, rankings, args.limit).items()
            },
        }
    report.update(metadata)
    output = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("x", encoding="utf-8") as stream:
            stream.write(output + "\n")
        print(
            json.dumps(
                {
                    k: v
                    for k, v in report.items()
                    if k not in {"tasks", "results", "action_localization"}
                }
            )
        )
    else:
        print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
