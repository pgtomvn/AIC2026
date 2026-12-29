<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/banner-dark.svg">
  <img src="docs/assets/banner-light.svg" width="100%" alt="EviBind. Many clues. One exact frame. Four streams of pictures, speech, on-screen text and objects meet at a single highlighted video frame.">
</picture>

# EviBind Browser — AIC 2026 Multimodal Video Retrieval

[![CI](https://github.com/pgtomvn/EviBind/actions/workflows/ci.yml/badge.svg)](https://github.com/pgtomvn/EviBind/actions/workflows/ci.yml)
![Python 3.11](https://img.shields.io/badge/python-3.11-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

A multimodal video search system for the **Ho Chi Minh City AI Challenge 2026** (AIC 2026).
Given a natural-language description (Vietnamese or English), it finds the exact video moment,
answers questions about a frame, and aligns multi-step events across a video timeline.
**EviBind Browser: Interactive Multimodal Video Retrieval with Query Refinement and Temporal
Browsing** provides a local browser interface served by the existing FastAPI runtime.

## Features

The system supports three competition workflows over a shared runtime:

| Workflow | What it does |
|---|---|
| **Textual KIS** (Known-Item Search) | Hybrid search over visual embeddings, OCR, ASR, objects, and metadata; fuses channels with weighted Reciprocal Rank Fusion, aggregates by shot/time window, and refines the top windows against the raw video to recover an exact frame index. Supports interactive refinement (positive/negative feedback, pinning, neighbouring frames). |
| **Visual Q&A** | Two-stage *retrieve-then-reason*: retrieve five candidate frames for an event description, let the operator pick one, then ask a vision-language model about exactly that frame. Gemini is the primary provider (with explicit per-session consent); a local Qwen2.5-VL model served by Ollama is the offline fallback. |
| **TRAKE** (temporal alignment) | Takes a global description plus 2–20 ordered stages and finds the videos where those stages occur in order, using a dynamic-programming alignment over full-timeline trajectories. Returns up to 100 distinct videos with per-stage frames. For short actions, enter `step one >> step two` in the browser and optionally limit the time from the first step to the last to 6, 12 or 30 seconds. |

Other highlights:

- **Local browser UI** — HTML, CSS, and JavaScript served on the API's localhost port, with
  no frontend build step. Browser interactions update the relevant view without rerunning
  the Python UI. Retrieval and model inference still take time; instant search is not guaranteed.
- **Fused frame search** — conventional multimodal retrieval can use an ASR topic graph
  and a frame object graph when the selected batches have these artifacts. **Graph evidence**
  shows which frames moved up or entered the results. Select a frame to compare its original
  and final ranks and check the evidence. **Speech map** opens linked transcript excerpts
  when available. Ordered TRAKE searches use their own alignment pipeline. Visual Q&A uses
  Gemini on the selected frame.
- **[Video review](docs/guides/evibind_browser.md#reviewing-scenes-in-one-video)** — browse
  saved keyframes in Details, zoom into the best available image (up to 3840 pixels on
  the long edge), read time-aligned ASR and see a local video overview. **Full video**
  lets you step through saved frames, play a slideshow or find scenes in that video.
  Browsing and ranking run locally. Multi-image
  Gemini review has a separate permission check and is disabled by default.
- **DRES submission** — submit KIS / Q&A answers to a DRES evaluation server (VBS, HCMC AI
  Challenge) from the browser, with a confirmation preview and canonical frame times.
- **[Competition shortcuts](docs/guides/evibind_browser.md#competition-shortcuts)** — bookmark
  frames directly in Results. Search with Ctrl+Enter, navigate with the arrows, use Space
  to select and Z to compare enlarged results. D opens a KIS preview for the focused frame.
- **[Race mode and timed KIS practice](docs/guides/evibind_browser.md#race-mode-and-timed-practice)** —
  press **M** outside text fields to toggle Race mode, compare searches with **B**,
  and inspect search timings. Import a local
  question set for 30-second practice rounds with DRES submission and logging disabled.
  Compare Normal and Race on alternating pairs of questions and save the results locally.
- **Vietnamese-first querying** — choose automatic detection, Vietnamese or English.
  Review the offline translation and supply an English correction for one text search.
  Use Vietnamese diacritics for best results.
- **Cross-batch search** — query Batch 1, Batch 2, or both at once with rank-level fusion.
- **[VBS 2027 ingestion](docs/guides/evibind_browser.md#vbs-2027-batches-and-incremental-ingestion)** —
  search all indexed VBS collections or narrow a query to V3C, MVK or
  [sampled LHE videos](docs/guides/evibind_browser.md#optional-lhe-search).
  Scene search uses SigLIP2 and V3C Whisper transcripts. In a standard top-50
  search, up to two later V3C results can show a different moment from the
  same video. [Show early frames](docs/guides/evibind_browser.md#early-frames)
  lets you inspect existing frames while the final ranking runs. Reopen up to
  eight result lists from **Recent searches** in the current tab.
  [Paste a full KIST description](docs/guides/evibind_browser.md#automatic-kist-search)
  to search the whole scene and its clues in parallel. Weighted
  reciprocal rank fusion reranks a shortlist of 50 frames. Expand
  **Combined** to check the queries and their weights. Pasting another description
  can reuse unchanged queries for 60 seconds in the same tab. Press **Ctrl+Enter**
  to refresh from the indexes. Uncheck
  **Auto-search pasted descriptions** for a single search.
  [Search in one field](docs/guides/evibind_browser.md#searching-text-attached-to-frames)
  by typing a scene description, `"on-screen words"` (processed V3C frames),
  `'spoken words'` (indexed V3C speech) or `[caption]` (V3C, MVK1, MVK2 and LHE).
  Try `"Guatemala" 'My name is' [a woman looking at the camera]` to require
  all three clues at the same moment. Check the image and use ⓘ beside
  the result count to inspect index coverage.
  Captions include original MVK1 ClipCap text and automatic SigLIP2 suggestions
  from a limited vocabulary. V3C can use an expanded set of 248 templates
  once its separate index covers the original. [Extend the local indexes in batches](docs/guides/evibind_browser.md#extending-ocr-and-captions-in-batches).
  [VBS performance controls](docs/guides/evibind_browser.md#vbs-kis-performance-controls)
  include an optional pre-round Qdrant read.
  Use the [VBS competition preflight](docs/guides/evibind_browser.md#vbs-competition-preflight)
  to check all four local stores and the DRES profile before launching.
  The [resumable corpus queue](docs/guides/evibind_browser.md#resumable-vbs-corpus-queue)
  checks Qdrant frame IDs on restart, verifies every new video and builds a local
  overview with timed chapters. [Incremental imports](docs/guides/evibind_browser.md#incremental-ingestion)
  require a scope or explicit full-corpus selection.
  **Video map** links results to surrounding chapters for navigation.
  MVK1 also supports [local object evidence](docs/guides/evibind_browser.md#mvk1-object-evidence)
  from prepared VISIONE detections.
  [Optional VBS colour descriptors](docs/guides/evibind_browser.md#optional-vbs-colour-descriptors)
  can reduce image decoding on a first search. They are disabled by default.
  VBS uses a [separate local Qdrant instance](docs/guides/evibind_browser.md#dedicated-vbs-storage)
  on ports 6343 and 6344 by default. The AIC ports remain 6333 and 6334.
- **[VBS search and offline replay](docs/guides/evibind_browser.md#vbs-clues-and-offline-replay)** —
  combine successive clues, browse results by video and [split Vietnamese or English descriptions](docs/guides/evibind_browser.md#optional-local-query-decomposition).
  Search an individual clue, one scene or an ordered sequence without a running language model.
  [Follow a frame through KIS](docs/guides/evibind_browser.md#tracing-kis-candidates-offline)
  or [evaluate spatial relations](docs/guides/evibind_browser.md#evaluating-mvk1-spatial-relations)
  on a fixed set of labelled images or frozen SigLIP2 candidates.
  [Inspect LHE time windows](docs/guides/evibind_browser.md#searching-one-lhe-video-offline)
  with peak and time-spaced frames. Replay VBS-Archive tasks on Whisper transcripts or SigLIP2 matrices and
  compare ordered events with the same events reversed. For a single description,
  [rank separate moments across VBS videos](docs/guides/evibind_browser.md#comparing-vbs-moments-offline)
  or [inspect gaps between V3C keyframes](docs/guides/evibind_browser.md#inspecting-v3c-keyframe-gaps).
  The optional
  [KIST action check](docs/guides/evibind_browser.md#checking-kist-actions) scores each
  event against reviewed keyframe times and reports unobservable steps separately.
  To inspect short actions between keyframes, [review a selected local V3C video](docs/guides/evibind_browser.md#reviewing-short-actions-in-one-v3c-video)
  with samples at one-second intervals or use `--sampling gap-fill` to supplement
  gaps longer than two seconds. Use `--sampling compare --candidates 3` to review both
  sets of timings side by side. Use `--sampling local-compare --candidates 3` to
  examine the strongest local windows. Add `--compact` to try a shorter action
  sequence and `--review-html outputs/review.html` to compare the actual frames
  and their neighbors offline. Add `--fine-review-sha256 <digest>` to verify the MP4
  and adjust each step independently. Use `--seek` for selective decoding in local modes.
  To [inspect a local LHE interval](docs/guides/evibind_browser.md#checking-an-lhe-interval-offline),
  select a time and review the original presentation timestamps around it.
  You can also [search a selected LHE video](docs/guides/evibind_browser.md#searching-one-lhe-video-offline)
  by text or image. Add `--refine --expand-regions 3` to inspect up to three
  separate time ranges while keeping the original matches.
  For known repeats in a chosen interval, try `--sampling local --candidates 3
  --repeat-ms 20000 30000`. For dialogue, [check two spoken phrases
  in order](docs/guides/evibind_browser.md#reviewing-two-spoken-phrases-in-v3c)
  against the indexed Whisper transcripts offline. For time-limited VBS searches,
  the browser also lets you compare up to three separate moments per video.
- **Strict frame identity** — every result carries a canonical decoded `source_frame_idx`;
  incompatible embedding spaces (organizer OpenCLIP 512-D vs. SigLIP2 768-D) are never mixed.
- **Validated submission export** — CSV exports for KIS, Q&A, and TRAKE are checked for IDs,
  ranks, duplicates, and limits before download.
- **Resumable ingestion** — ZIP-streamed extraction with a SQLite job ledger, so archives are
  never fully expanded and interrupted runs resume safely.
- **Laptop-friendly** — the default profile targets a 4 GiB GPU / 16 GiB RAM machine; an
  accelerated profile is available for 12–24 GiB GPUs.

## Architecture

```text
 Keyframe/video ZIPs ──► catalog + resumable SQLite ledger
                               │
          ┌────────────────────┼─────────────────────┐
          ▼                    ▼                     ▼
   visual embeddings      OCR / ASR text      objects / metadata
   (SigLIP2, OpenCLIP)    (PaddleOCR, VietOCR, Whisper)
          │                    │                     │
          ▼                    └──────────┬──────────┘
       Qdrant                         Meilisearch
          └──────────────┬───────────────┘
                         ▼
            weighted RRF fusion + shot/window aggregation
                         │
      ┌──────────────────┼──────────────────────┐
      ▼                  ▼                      ▼
 Textual KIS        Visual Q&A               TRAKE
 (exact-frame       (1 frame → Gemini /      (ordered-stage
  refinement)        local Qwen2.5-VL)        DP alignment)
      └──────────────────┼──────────────────────┘
                         ▼
          FastAPI runtime ◄── EviBind Browser
                         │
                validated CSV export
```

See the [operations guide](docs/guides/operations.md) for detailed per-workflow diagrams,
canonical data contracts, and the full HTTP API.

## Tech stack

Python 3.11 · FastAPI · HTML/CSS/JavaScript · Qdrant · Meilisearch · PyTorch · SigLIP2 / OpenCLIP ·
PaddleOCR / VietOCR · Faster-Whisper · Ollama (Qwen2.5-VL) · Google Gemini · uv · Docker Compose

Streamlit remains available as an explicit legacy UI during browser feature-parity review.

## Repository layout

```text
app/          Browser UI (web/) and legacy Streamlit competition console/components
config/       settings.yaml (models, indexes, retrieval policy, limits) and organizer baselines
src/
  contracts.py  Canonical records and versioned competition specifications
  api.py        FastAPI transport over the shared retrieval runtime
  ingest/       Archive catalog, SQLite ledger/artifacts, reference and native pipelines
  extraction/   Media probing, adaptive keyframes, OCR, ASR
  embedding/    SigLIP2, Vietnamese text, and OpenCLIP adapters
  indexing/     Qdrant and Meilisearch adapters
  query/        Query decomposition, translation routing, binding plans
  retrieval/    Textual KIS, Visual Q&A, TRAKE, fusion, reranking, interactive search
  vlm/          Gemini / Ollama / Florence-2 providers and GPU coordination
  evaluation/   KIS, Q&A, and TRAKE evaluators
  submission/   Competition export adapters (see also export/)
scripts/      Bootstrap, catalog, ingest, evaluate, serve, drill, and export CLIs
notebooks/    Colab/Kaggle workers for cloud feature extraction, ASR and OCR
tests/        CPU-only, offline test suite
checksums/    Expected hashes for archives and prepared runtime assets
docs/         Guides, design notes, and batch release notes
```

Imports and constructors are side-effect free: they never create data, load models, download
assets, or connect to services.

## Getting started

The supported workflow is **Windows PowerShell** with Python 3.11 managed by a pinned, project-local
[uv](https://github.com/astral-sh/uv). CI also runs the checks on Ubuntu.

```powershell
git clone https://github.com/pgtomvn/EviBind.git
cd EviBind

# Read-only environment inventory
.\scripts\preflight.ps1 -SkipArchiveHash

# Install uv/Python locally, create .env with fresh local service keys, sync the lockfile
.\scripts\bootstrap.ps1

# Lint + CPU/offline test suite
.\scripts\check.ps1
```

### Running the full stack

Searching real data additionally requires the competition dataset (keyframe/video archives and
the organizer reference packs, obtained from the official AIC source), local services, and
prepared models:

```powershell
# Start Qdrant (6333/6334) and Meilisearch (7700), bound to localhost
docker compose up -d

# Install the competition runtime (PyTorch, OCR, ASR, ...) into its own environment
.\scripts\bootstrap_runtime.ps1 -Profile laptop

# Start EviBind Browser and FastAPI together on localhost:8080
.\scripts\run_app.ps1 -Profile laptop -BatchId aic25-b1-reference -ApiPort 8080
```

Open [EviBind Browser](http://127.0.0.1:8080/) and keep the launcher terminal open.
Each search workflow opens as its dependencies become ready. For multi-collection
search, KIS starts across all collections before TRAKE builds its timelines.
See the [VBS readiness guide](docs/guides/evibind_browser.md#vbs-readiness-and-recovery).
`Ctrl+C` stops the API and any Ollama process started by this launcher.
Pre-existing services keep running.

Use the legacy console when a specialized control has not yet been migrated:

```powershell
.\scripts\run_app.ps1 -Profile laptop -BatchId aic25-b1-reference -LegacyStreamlit -ApiPort 8080 -Port 8504
```

In browser mode, `-ApiPort` selects both UI and API ports. `-Port` is retained for legacy
Streamlit only. See the [browser migration guide](docs/guides/evibind_browser.md) for current
scope, graph-evidence limits, and verification steps.

Model preparation, reference-pack import, and native ingestion are explicit steps described in:

- [Operations guide](docs/guides/operations.md) — models, data operations, API, acceptance gates
- [Hướng dẫn cài đặt cho thành viên (Tiếng Việt)](docs/guides/team_setup_vi.md) — step-by-step setup
- [Cloud feature extraction](docs/guides/cloud_feature_extraction.md) — Colab/Kaggle workers

### Configuration

Non-secret defaults live in [`config/settings.yaml`](config/settings.yaml). Credentials and local
overrides go in an untracked `.env` (see [`.env.example`](.env.example)):

| Variable | Purpose |
|---|---|
| `QDRANT_API_KEY`, `MEILISEARCH_MASTER_KEY` | Local service keys (generated by `bootstrap.ps1`) |
| `GEMINI_API_KEY` | Optional cloud Visual Q&A provider; kept server-side |
| `OLLAMA_URL` | Local vision-language model endpoint (loopback only) |
| `AIC_PROFILE` | `laptop` (default) or `accelerated` |
| `AIC_BATCH_ID` | Default competition batch for the launcher and UI |

## Testing

```powershell
.\scripts\check.ps1                                    # lint + offline unit tests
.\scripts\check.ps1 -IncludeCompose -IncludeServices   # also check Docker services
.\scripts\check.ps1 -IncludeLocalVLM                   # explicit local-model integration
```

The default suite is CPU-only and offline. Tests that need Docker, a GPU, a model, the dataset,
or network access are opt-in integration checks.

## Documentation

All documentation is indexed in [docs/README.md](docs/README.md).

## AI assistance

This project was built with the help of AI assistants. **Claude** (Anthropic) were used to discuss ideas and design options, and to help write, review, and debug
code and documentation. All AI-assisted output was reviewed, tested, and integrated by the
project team, who remain responsible for the final code.

## Acknowledgements

Built for the Ho Chi Minh City AI Challenge 2026.
Competition data and baseline material belong to the organizers and are not redistributed here.
Bundled UI fonts are distributed under the SIL Open Font License (see `app/static/fonts/`).

## License

Released under the [MIT License](LICENSE).
