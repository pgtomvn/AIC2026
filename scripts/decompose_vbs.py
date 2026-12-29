"""Freeze local LLM decisions for English KIST replay, without sending targets to the model."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from src.evaluation.vbs_archive import load_archive
from src.evaluation.vbs_replay import reveals
from src.query.vbs_decomposition import (
    VERSION,
    DecompositionUnavailable,
    LocalDecomposer,
    context_id,
    decode_choice,
    excerpts,
)
from src.retrieval.vbs_hints import plan_hints


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--archive", type=Path)
    source.add_argument("--hint", action="append")
    parser.add_argument("--include-unused", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.out.exists():
        parser.error("choose a new output path")
    if args.archive:
        queries = list(
            dict.fromkeys(
                plan.context
                for year in (2025, 2026)
                for t in load_archive(args.archive, year)
                if t.kind == "KIST" and (t.played or args.include_unused)
                for _, plan in reveals(t)
            )
        )
    else:
        queries = [plan_hints(args.hint).context]
    if not queries:
        parser.error("no KIST queries")
    settings = yaml.safe_load((ROOT / "config/settings.yaml").read_text(encoding="utf-8"))
    model = LocalDecomposer(settings["assistant"]["vbs_decomposition"])
    choices = {}
    modes: Counter[str] = Counter()
    calls = 0
    for i, text in enumerate(queries, 1):
        try:
            choice = model.choose(text)
            decision = decode_choice(text, choice)
        except (ValueError, DecompositionUnavailable) as exc:
            parser.error(f"query {i}: {exc}")
        choices[context_id(text)] = choice
        calls += int(len(excerpts(text)) > 1)
        modes[decision.mode] += 1
        if args.hint:
            print(json.dumps({"mode": decision.mode, "parts": decision.parts}, ensure_ascii=False))
        elif i % 5 == 0:
            print(f"processed {i}/{len(queries)}", flush=True)
    receipt = {
        "version": VERSION,
        "model": model.model,
        "digest": model.digest,
        "calls": calls,
        "modes": dict(modes),
        "choices": choices,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(receipt, f, indent=2)
        f.write("\n")
    print(f"{len(choices)} contexts, {calls} model calls, {dict(modes)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
