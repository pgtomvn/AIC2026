# EviBind Browser

EviBind Browser is the local HTML/CSS/JavaScript interface for **Interactive Multimodal Video
Retrieval with Query Refinement and Temporal Browsing**. FastAPI serves the page and handles
search in the same process and on the same loopback port. No Node installation, frontend build,
CDN, or separate UI server is required.

## Launch

Prepare the existing runtime, models, indexes, and local services as described in the
[operations guide](operations.md) or [Vietnamese setup guide](team_setup_vi.md). Then run:

```powershell
.\scripts\run_app.ps1 -Profile laptop -BatchId aic25-b1-reference -ApiPort 8080
```

Open [EviBind Browser](http://127.0.0.1:8080/). Keep the terminal open. `Ctrl+C` cleans up only
the API and Ollama processes owned by this launcher. Existing Ollama and Docker services remain
under the operator's control. `-StartServices` remains an explicit option for starting the two
database containers; the launcher never imports data or downloads models.

If AIC image records still reference a missing project-root keyframe ZIP, you can
explicitly name its trusted relocated copy for the current PowerShell session
before launch. Check the archive name and digest against your inventory first.

```powershell
$env:AIC_MEDIA_ROOTS = "X:\archives\Keyframes_L21.zip;X:\archives\Keyframes_M01.zip"
```

The canonical image reader uses the original when present. It accepts only a
single, explicitly listed copy of the same AIC keyframe ZIP name. A directory
entry alone never triggers a search for missing files. ZIP member and image
checks still apply. This setting leaves catalogue paths and video archives intact.
It applies to reading images, not importing a dataset or restoring a search index.

`-ApiPort` now selects the shared browser/API port. The old `-Port` option is accepted for
compatibility but applies only with `-LegacyStreamlit`:

```powershell
.\scripts\run_app.ps1 -Profile laptop -BatchId aic25-b1-reference -LegacyStreamlit -ApiPort 8080 -Port 8504
```

This opens the legacy UI at port 8504 while the API remains on 8080. Existing runtime stamps,
profile/batch resolution, loopback binding, port ownership checks, startup doctor, and search
readiness gates still apply to both modes. Streamlit remains in the lockfile and its regression
checks remain available during migration.

For API development, `python scripts/serve.py --port 8080` also serves the browser. It bypasses
launcher provisioning checks; it is not a replacement for the canonical competition launch.

### VBS 2027 batches and incremental ingestion

`aic25-b1-reference` remains the default. The external root holds `v3c/keyframes`,
`mvk/information`, `mvk/mvk2` and `whisper_transcripts`. Set `AIC_VBS_DATA_ROOT` for both
the importer and the browser. A CLI `--data-root` override lasts for one invocation.
Use `--v3c-metadata-root` if the separate V3C info/MSB files are outside `data/v3c`.

| Batch | DRES media item name | Canonical point time |
|---|---|---|
| `vbs-v3c` (V3C1–3) | Five digits, e.g. `04318` | `frame_ms` within the shot |
| `vbs-mvk1` | `Jeju_Jul2022_0039` | MSB midpoint, falling back to 500, 1500, … ms within duration |
| `vbs-mvk2` | `Tulamben_Jun2024_0028` | `time_ms` with the supplied `frame_idx` |
| `vbs-lhe` (opt-in) | `LHE01` to `LHE75` | Decoded presentation timestamp from a verified small MP4 |

### VBS competition preflight

Open PowerShell in the project root. Use the laptop competition environment
prepared with `scripts/bootstrap_runtime.ps1 -Profile laptop`, the selected
[VBS databases](#dedicated-vbs-databases), local SigLIP2 snapshot and running
loopback services. Run the check before opening the browser.

```powershell
.\scripts\run_vbs_competition.ps1
```

The default command only checks readiness. It selects `vbs2027`, V3C, MVK1,
MVK2 and LHE, validates the runtime stamp and model files, and checks the API
port. For one active video in each store it checks ingestion receipts, SQLite,
a keyframe, the timeline graph, Qdrant and Meilisearch. The V3C sample includes
speech. This sample does not certify the entire corpus, GPU capacity or live
inference. Check `reason_code` on failure. The check never logs in or submits.

Use `-Start` for local practice after a successful check. It delegates to
`run_app.ps1` using loopback port 8081 by default. Choose another free port
with `-ApiPort`. The launcher enables MVK1 object evidence and video review
and search, with the local VLM disabled. It leaves the caller's environment
unchanged on exit. Only start the browser when there is enough free memory.

For a competition requiring DRES, configure the event URL and credentials
privately, then run the stricter check.

```powershell
.\scripts\run_vbs_competition.ps1 -RequireDresConfig
```

Add `-Start` to the same command to launch only when that check passes.

The API answers only requests addressed to `127.0.0.1` or `localhost` and returns 400 for
any other host name. This stops a web page from reaching DRES submission by pointing its own
domain at this computer.
`local_ready` describes local search. `dres_configured` means the expected
configuration is present. `submission_ready` stays false during preflight.
Confirm the account, selected evaluation and running task in the browser
before making a submission. Keep training sessions separate from live events.

### Dedicated VBS storage

By default `vbs-*` batches use Qdrant on loopback ports 6343 (HTTP) and 6344 (gRPC).
The AIC service stays on 6333 and 6334. Both use the existing `QDRANT_API_KEY`.
Meilisearch and the SQLite catalog remain shared, with records scoped by batch.
Set `AIC_VBS_QDRANT_PORT` to override the HTTP port. The following port is reserved for
gRPC. To explicitly share the original instance, unset that variable and set
`services.qdrant.vbs_http_port` to `null` in the YAML. There is no automatic fallback.
The dedicated client allows up to 60 seconds per call for cold reads during extraction
(`services.qdrant.vbs_timeout_seconds`). AIC keeps its existing timeout.

On Windows, use a [WSL2 Linux disk](https://learn.microsoft.com/windows/wsl/use-custom-distro)
on the data drive. A direct Windows directory mount can cause data loss with Qdrant.
See [Qdrant storage requirements](https://qdrant.tech/documentation/operations/installation/).
The one-time install requires Docker Desktop with the pinned Compose image cached locally,
an existing parent directory, and a new target directory. It imports an empty filesystem
with the name `AIC2026-VBS`. The key is passed at launch through stdin. Windows drive
mounts and interop are disabled inside this distribution.

```powershell
$py = ".\.venv\Scripts\python.exe"
# First installation only
& $py scripts/start_vbs_qdrant.py --install-to E:/AIC2026/qdrant-vbs
# Subsequent launches, including after a reboot
& $py scripts/start_vbs_qdrant.py
```

The launcher verifies the protected endpoint and the gRPC listener. For a VBS batch
on Windows, `run_app.ps1 -StartServices` also calls it. Keep the drive connected while WSL is using
the disk. Other hosts can run a separate Qdrant service on the configured local ports.
Use the free space **on the host drive** when budgeting for the expanding virtual disk.
Starting an existing instance requires at least 5 GiB free on the project drive
and 26 GiB on a separate data drive. When the Linux disk sits on the project drive
(faster local SSD), 7 GiB is enough: the indexing worker stops before that drive
drops under its 5 GiB reserve. Move a stopped instance with
`wsl --manage AIC2026-VBS --move <new folder>`. The initial installation requires 11 GiB on the
project drive for scratch space and 27 GiB on the data drive. Allow additional
space for writes in progress.

When switching endpoints, repopulate the new collections from the existing matrices.
The command below indexes only videos already present in the local catalog. It leaves
the source collections intact. Check the size of the catalog before running on a large
installation. Run a single dataset first to verify the counts.

```powershell
$env:AIC_VBS_DATA_ROOT = "E:/AIC2026/data"
& $py scripts/import_vbs.py --dataset mvk1 --skip-keyframes --index-qdrant --full
```

Repeat for `mvk2` and `v3c`. Receipts include the endpoint and collection, so a receipt
for a different target cannot suppress indexing. Verify the collection count and a
second pass with zero new points. A missing matrix requires a separate embedding pass.

The SQLite pair selected by `data/state/vbs-corpus/active.json` normally lives in
`<data_root>/state/<folder>`. An optional absolute `state_root` keeps the media under
`data_root` while reading `<state_root>/state/<folder>`, for example the pair on a local
SSD and keyframes on a USB drive. Copy the pair with SQLite's backup API while no worker
writes, add the same `state_root` to the copy's `origin.json`, then update the marker.
A copy whose `origin.json` differs from the marker is rejected.

### Incremental ingestion

Start with a bounded pass. Check available space on the database and service volumes first.
The original vectors and HNSW live on disk. The int8 copy uses RAM. Each video gets a
float16 SigLIP2 matrix under `<root>/embeddings`. Set `AIC_EMBEDDINGS_DIR` to a base
directory shared by import, graph construction and in-video search. Each uses
`<base>/<batch>/<model-fingerprint>`. The `--embeddings-dir` flag only changes the
current import. Use the same base for later readers.

```powershell
$env:AIC_VBS_DATA_ROOT = "E:/AIC2026/data"
$py = ".\.venv-runtime\Scripts\python.exe"
& $py scripts/import_vbs.py --dataset v3c --videos 17236 --import-asr --dry-run
$steps = @("--limit", "10", "--index-meili", "--embed", "--index-qdrant")
& $py scripts/import_vbs.py --dataset v3c --import-asr --asr-scope keyframes @steps
& $py scripts/import_vbs.py --dataset mvk1 @steps
& $py scripts/import_vbs.py --dataset mvk2 @steps
```

Repeat to process the next completed manifests. Use `--part V3C3`, `--location` or full
`--videos` IDs to narrow the scope. A dry run validates the source without changing the
ledger. A real pass resumes completed stages. Invalid videos appear in the JSON report and
cause a nonzero exit after the remaining videos finish. Review changed manifests before
replacing canonical coordinates. Writes require a positive `--limit`, `--videos`,
`--part`, `--location` or an explicit `--full`. The limit counts eligible keyframe
videos. With `--embed`, retries check the manifest, model, dimensions, frame order
and finite float16 matrix. With `--index-qdrant`, retries also check the target
receipt and point IDs. Use `--videos` to recheck just one known video.

Whisper cues are read directly from ZIP. For a separate transcript pass use
`--dataset v3c --skip-keyframes --import-asr --asr-scope all --index-meili`.
That transcript-only command explicitly opts into all V3C archives. It can store
speech before frames exist without disabling already available visual QA. To keep
transcripts within a keyframe limit, use `--asr-scope keyframes`. Hits without a
canonical frame are omitted until keyframes arrive. Set
`AIC_VBS_ALL_BATCHES=1` for combined search when all three batches are indexed.

```powershell
$env:AIC_VBS_DATA_ROOT = "E:/AIC2026/data"
$env:DRES_PROFILE = "vbs2027"
.\scripts\run_app.ps1 -Profile laptop -BatchId vbs-v3c -ApiPort 8080
```

Use English directly in the search bar. Try `speech "Baby I swear that I did my best."`
to include Whisper matches. Ranking can return other videos before the quoted phrase.

The **Search in** selector appears in a VBS session. **All collections** searches
the indexed batches enabled for that session. **V3C**, **MVK** and **LHE** restrict
the search before ranking. MVK includes both available versions. Offline batches
outside the session are disabled. After changing the selector, press **Search**.
The current description stays in place. **Undo** and **First results** also restore
the collection. The scope applies to frame, similar-frame and ordered searches.
The **Full video** dialog always stays within the chosen video.

### Resumable VBS corpus queue

Use this opt-in workflow for a prepared local release with all four batch collections,
Meilisearch indexes, and the dedicated Qdrant service running on loopback. The targets
are 28,450 V3C IDs, 1,373 MVK1 metadata IDs, 1,819 MVK2 small MP4s and 75 LHE videos.
The unit of coverage is a prepared keyframe. LHE uses the existing 24 samples per
video. V3C uses one sample per shot. The importer accepts a timestamp 1 ms outside
a shot only when the source marks it inside and the original MSB row, row count,
ordinal and rounded bounds agree. It preserves that time and records the exception.

For missing MVK2 images, inspect one video first. The tool checks the release SHA-256,
decodes every frame to verify its clock, and samples at one-second intervals. Adding
`--write` publishes extra JPEGs under distinct names and writes the manifest last.
`--all-missing` selects every missing MVK2 manifest. For MVK1, a subsecond clip with
no selected frames can use a separate verified midpoint under `small-keyframes/MVK1`.
Existing metadata, partial JPEGs and high-resolution images stay in place.
For prepared MVK2 manifests the importer checks the location-qualified identity
and each JPEG digest before use. Older manifests without digests provide weaker
assurance.

```powershell
$py = ".\.venv-runtime\Scripts\python.exe"
$env:AIC_VBS_DATA_ROOT = "E:/AIC2026/data"
$env:AIC_VBS_QDRANT_PORT = "6343"
$env:AIC_BATCH_ID = "vbs-v3c"
$env:HF_HUB_OFFLINE = "1"
& $py scripts/prepare_mvk2_small.py --root "$env:AIC_VBS_DATA_ROOT/mvk" --videos Sydney_2023_0036
& $py scripts/prepare_mvk2_small.py --root "$env:AIC_VBS_DATA_ROOT/mvk" --mvk1-short NusaPenida_Jul2022_0100
& $py scripts/index_vbs_corpus.py
& $py scripts/index_vbs_corpus.py --full --limit-batches 3
& $py scripts/index_vbs_corpus.py --full
```

The default checks up to three pending batches without writing. A full run reuses
one local SigLIP2 encoder, interleaves sources and processes eight videos at a time
(`--videos-per-batch` accepts 1–32). Each batch checks the active ledger, per-video
metadata and V3C cue counts, Qdrant frame IDs and timestamps, then refreshes the
chapter graph. Empty SRT files contribute zero cues. Final verification also checks
exact service totals. Only one queue writer may run at a time. Avoid concurrent
imports into the same collections.

At the start of a write run, the queue looks up the expected Qdrant IDs in
groups of up to 512. This adds work proportional to the number of ready frames.
A missing point requeues its video even when extra points hide a loss in the
total count. A failed read stops the check. The ID check skips vector downloads
and cannot detect changed values under intact IDs. New writes get the separate
per-video payload and timestamp check. No collection is dropped during recovery.

Under `data/state/vbs-corpus`, read `status.json` for verified coverage, current
IDs, errors and PID. After acquiring the writer lock, a new run records
`state=starting` and its startup phase. If startup fails, it records `state=stopped`.
Counts marked `verified_source=previous_run` retain the earlier `verified_at` time.
Only a completed service audit promotes them to the current run.
Check the process as well after a power failure. Each successful
batch appends to `receipts.jsonl`. Create an empty file named `pause` to stop at
a batch boundary. Clear that marker and rerun the same command to resume. Repeated
service failures stop the run. Review the failing ID before retrying damaged data.
Disk checks require 28 GiB free on the source drive and 5 GiB on the project
drive at each batch boundary. A Windows worker waits below 1.5 GiB available commit.

#### Optional VBS colour descriptors

For a bounded pilot, replace the example ID with an indexed video. The first
command checks the frame records and source files. Only the second decodes
images and writes to the separate descriptor database.

```powershell
& $py scripts/build_vbs_hsv.py --dataset v3c --videos 18546
& $py scripts/build_vbs_hsv.py --dataset v3c --videos 18546 --write
```

Select 1–32 different IDs in one of `v3c`, `mvk1`, `mvk2` or `lhe`.
The writer requires indexed frames, checks disk space and commits groups of
up to 32 frames. On interruption, rerun the same command. Matching rows
are reused. To populate new batches during a planned queue run, append
`--precompute-hsv` to the `--full` command above. This runs after normal
verification and skips previously completed videos. Check the `hsv` field
in each receipt for errors and retry affected videos with the bounded tool.
Do not start a second queue. Descriptor errors leave the core index intact.

The reader is off by default. Set `retrieval.advanced_kis.vbs_hsv_index.enabled`
to `true` and restart the API to try it. Set it back to `false` and restart
to revert. The writer and reader use the same `path` and `max_bytes` settings.
The default main file is `data/cache/vbs-hsv.sqlite3`, capped at 1 GiB.
Allow additional space for transactions. A partial database is usable.

Only whole frames and the standard centre crop can reuse saved ratios.
Arbitrary boxes still use the original image. The reader checks the source
identity, file metadata, algorithm and record checksum. Rebuild into a fresh
path if source bytes were changed while preserving all file attributes.
Missing, stale or inaccessible descriptors fall back to live verification
within the same deadline. A timeout preserves the incoming ranking. Repeated
queries may be slower than the in-memory cache alone, and completing more
colour checks can change ranks. Compare first and repeated searches before
enabling this during a competition.

#### Dedicated VBS databases

The default SQLite locations are shared. For an installation with a verified
external VBS copy, the local selection in `data/state/vbs-corpus/active.json`
must match `<data-root>/state/vbs-YYYYMMDD/origin.json`. The four standard VBS
batches use the selected `jobs.sqlite3` and `artifacts.sqlite3` together. Explicit
custom stores and AIC batches keep their configured paths. The queue reports
both paths under `databases` in `status.json`. For offline tools with an explicit
`--ledger` or `--database` argument, use the artifact path that matches the
snapshot being evaluated.

Keep the active selection and both databases together across restarts. A missing
drive, mismatched origin or missing file blocks startup. Restore the drive before
retrying. Removing the selection may re-enable stale local receipts. Only switch
while writers are stopped and the old and new VBS rows, indexes, foreign keys,
service counts and chapter timelines have been checked. Previously shared files
remain in place for AIC. Chapters and progress logs stay on the project drive.

### VBS video chapters and evidence

To rebuild chapters separately for one ready video, run
`& $py scripts/build_vbs_graph.py --dataset v3c --data-root $env:AIC_VBS_DATA_ROOT --videos 17732`.
Replace the video argument with `--full` to process all ready videos in that batch.
Each `data/graphs/<batch>/timeline.sqlite3` stores representative frames from up to
24 consecutive groups, links to adjacent chapters and searchable excerpts. Within
a group the representative maximizes similarity to the mean visual vector. The
overview labels material taken from ASR, ClipCap captions and metadata. A chapter
with only an image keeps its timestamp without inventing a description.

**Video overview** opens a list of chapters with links to representative frames.
**Video map** shows context around the first hit for up to eight videos. These links
add no ranking points. Explicit topic searches at `/v1/graph/search` use indexed
excerpts. MVK1 spatial evidence can affect conventional results when all parsed
constraints match and a relation is present. Other VBS batches lack these boxes.
The MVK1 builder verifies VISIONE archives in `mvk/visione_mvk1` and prepares a
separate `data/graphs/vbs-mvk1/visione/objects.zip`. Set
`AIC_VBS_MVK1_VISIONE=1` before browser startup to use that archive in the spatial
verifier. The existing object archive remains available with the flag unset.

### Tracing KIS candidates offline

For a saved conventional KIS response, inspect the effect of per-video limits offline
with `scripts/replay_vbs_diversity.py --response <file> --ledger <artifacts.sqlite3>`.
This uses only the first 20 candidates recorded at each stage and requires a
matching local artifact database. It cannot recover all discarded frames.

For a complete trace, pass a fresh `FrameTrace` to an initialized
`TextualKISPipeline` in Python. Use the same request and limit as the search being
diagnosed. For example, with `pipeline` and `request` already prepared,

```python
import json
from src.retrieval.frame_trace import FrameTrace

trace = FrameTrace()
hits = pipeline.search(request, limit=50, frame_trace=trace)
with open("outputs/kis-trace.json", "x", encoding="utf-8") as f:
    json.dump(trace.export(), f, allow_nan=False)
```

This records resolved logical channels before frame-zero filtering, their
effective RRF ranks and contributions, and the rank and score after each active
stage. A retrieved frame with no RRF contribution was filtered before fusion.
Each diversity input has a decision. `limit` means the result list was already
full. `video_quota` records the active cap and `temporal_gap` records the conflicting
rank and distance. The full trace stays out of API responses. It describes
conventional KIS up to its returned hits, before any later Graph merge.

For VBS traces with timestamps and the standard policy, run
`python scripts/replay_vbs_diversity.py --frame-trace outputs/kis-trace.json`.
The command verifies the recorded decisions and ranks, then compares five lists
without accessing a service or changing search settings. The first **20 selected
results** allow two frames per video. Later slots allow five total. A rejected
frame is never reconsidered. The 3,000 ms minimum applies within a shot or if a
shot ID is missing. Exactly 3,000 ms is allowed. Two known different shots can be
closer. Replay also tries three early slots, a constant cap of two, no minimum,
and a minimum across all shots of each video. Video identity includes the VBS batch.

To compare two additional offline policies, record a complete 50-hit trace
and run the following command.

```powershell
& $py scripts/replay_vbs_diversity.py --frame-trace outputs/kis-trace.json --regions
```

Both preserve the first 20 results and the set of videos. They consider
the first 300 candidates in the input to diversity, requiring at least
eight seconds from every selected frame of the same video. `second_region`
uses up to two redundant tail slots for distant alternatives from videos
in the first twelve that have just one result. `retry_quota` places up to
two early quota rejections immediately after rank 20, replacing the final
later result of the same video. Both policies use at most one new result
per video. The optional comparison leaves live search unchanged.

### Evaluating MVK1 spatial relations

Run `python scripts/evaluate_object_relations.py --panel panel.json --judgments judgments.json
--images <MVK1-selected_frames> --output <new-report.json>` locally. The default
detector archive is `data/graphs/vbs-mvk1/visione/objects.zip`. The panel JSON
contains its `source_sha256` and a `candidates` list with `id`, `video_id`,
`keyframe_ordinal`, `source_frame_idx`, `timestamp_ms`, `image_sha256` and `object`
(`Person`, `Sea turtle`, `Jellyfish` or `Plant`). Use one image per video with
one confident detection per requested class including `Fish`. Judge images
without showing detector boxes or ranks. The judgments JSON includes the
exact panel file's `panel_sha256` and `labels` with one `id`, `x` (L, N, R) and
`y` (A, N, B) per image. Label the fish relative to the other object. N means
aligned. Use X on both axes for a missing pair or ? on both for uncertainty.

The comparison keeps the candidate set fixed, starts from mean class confidence
and adds spatial Graph evidence. It reports correct and opposite directions
in the first five results, top-one hits and average precision for queries with
positives. This isolates the effect of spatial relations within each candidate
pool.

For an offline comparison on candidates retrieved by SigLIP2, use
`scripts/evaluate_siglip_relations.py --directory <frozen-inputs> --output <new-cards.json>`.
The script's module docstring lists the required local inputs, including frame
identities, detections, query vectors, the cosine matrix and their SHA-256 lock.
It reranks the same 50 frames per query and creates a shuffled panel from the
union of the two top fives. Judge each card before viewing ranks. Repeat with
`--judgments <labels.json> --output <new-report.json>`. Bind the labels to the
card file using `cards_sha256`. Inspect opposite directions and ambiguous pairs
alongside correct hits. Several fish in one frame can support both directions.
This comparison leaves live ranking unchanged.

Use `scripts/evaluate_graph_policies.py` with the same frozen inputs to compare
four rankings. The two experimental variants suppress a vote when both directions
match, or require the largest instance of each class to support the direction.
Generate new blind cards before using `--judgments`. These variants can move new
images into the pool. Check unique videos as well as correct positions because
the same scene may appear several times. Neither experimental rule is enabled
in search.

### Optional LHE search

Use local, authorized LHE small files under `lhe/small/LHE`, including
`vbslhe-SHA256.txt`. Start with explicit IDs. With the runtime environment
and local weights prepared, verify the sources, then inspect a dry run.

```powershell
$py = ".\.venv-runtime\Scripts\python.exe"
$env:AIC_VBS_DATA_ROOT = "E:/AIC2026/data"
$ids = @("LHE01", "LHE02")
& $py scripts/prepare_lhe_keyframes.py --root "$env:AIC_VBS_DATA_ROOT/lhe" --videos @ids
& $py scripts/import_vbs.py --dataset lhe --videos @ids --dry-run
```

The sampler checks SHA-256, validates a constant presentation clock against
packet timestamps and seeks each selected frame. It saves 24 samples per video
by default under `lhe/keyframes`. Samples are centered in equal time intervals.
They can miss short actions. Repeating a run requires identical output files.
Do not use a new sample count over existing manifests.

After verification, index the sampled videos locally. Enable LHE alongside the
other three VBS batches only when the LHE index is ready.

```powershell
& $py scripts/import_vbs.py --dataset lhe --videos @ids --index-meili --embed --batch-size 4 --max-batch-size 4 --index-qdrant
$env:AIC_VBS_ALL_BATCHES = "1"
$env:AIC_VBS_INCLUDE_LHE = "1"
$env:DRES_PROFILE = "vbs2027"
.\scripts\run_app.ps1 -RuntimeProfile laptop -BatchId vbs-v3c -ApiPort 8080
```

To review finer timing in a known region, use the [local LHE interval tool](#checking-an-lhe-interval-offline).

#### Searching one LHE video offline

Start with one verified small MP4 and its 24 original samples as described above.
The competition environment needs PyAV and local SigLIP2 weights. For example,
run these commands from the repository root.

```powershell
$py = ".\.venv-runtime\Scripts\python.exe"
$lhe = "E:/AIC2026/data/lhe"
$dir = "outputs/lhe-review"
& $py scripts/sample_lhe_scenes.py --root $lhe --output $dir --videos LHE41
& $py scripts/search_lhe_scenes.py --root $lhe --samples $dir --video LHE41 `
  --query "a close view of two instruments" --strategy compare --refine
```

Use `--reference path/to/example.png` in place of `--query` to search by image.
Use `--device cuda` for local GPU inference. On slow storage, both commands accept
`--scratch` with an existing directory outside the input tree on a faster disk.
This option temporarily buffers one video during SHA-256 verification.

The sampler writes WebP files and a separate manifest for each requested video.
Keep these files private. It preserves all 24 original samples and adds 96 per
strategy, sharing identical timestamps. The uniform strategy divides each interval
into five parts. Scene sampling retains the first, middle and last centers, then
may replace the other two with a pair around a strong visual change. The detector
compares small RGB images at random-access frames and checks nearby images a
quarter second apart. Camera motion can displace a useful uniform sample.

Use `--strategy uniform` (default), `scene`, `base` (original 24) or `compare` (all three).
All modes verify both manifests, including the original 24 samples. Each search
encodes its selected images locally. With `--refine`, it adds up to
40 one-second offsets around the top match, then up to ten 100 ms offsets around
the updated peak. Each offset snaps independently to the nearest frame. A wrong
initial peak can leave the target outside both windows. Dense searches with
refinement also show the original 24-image ranking under `anchors` so a local
cluster cannot hide those matches. Compare the top ten
per stage in the JSON output. Use `pts * time_base` for exact seconds and
`timestamp_ms` for navigation. The commands leave the web index, frame ordinals
and submissions unchanged.

For an experimental refinement, add `--refine --regions 2`. When two peaks are
more than 40 seconds apart, this splits the coarse offsets into two ten-second
windows on either side of each peak. The fine pass follows the strongest result.
A single eligible peak retains the default twenty-second radius. A target near
the edge of the original window can fall outside both shorter windows.

To preserve that original search, use `--refine --expand-regions 3`. The original
`tenth.hits` stays intact. A separate `expanded.hits` list keeps the first match
and offers the best frame from each additional region, followed by distinct
coarse matches. This is a review order, so cosine scores can increase between
positions. The centers come from the initial samples, more than 40 seconds apart.
Each extra region samples up to 20 additional images at one-second intervals
within ten seconds of its center. `expanded.windows` includes the center, PTS
bounds and up to three local cosine matches in `hits`. Use `review_hits` as
an alternate three-frame view of that same region. It keeps the best match,
then maximizes the distance to the nearest selected time, breaking ties by
cosine and then earlier time. It reuses the existing scores. Three windows
can therefore show nine frames in either view. Check `actual_regions`,
`insufficient_regions` and `added` for actual coverage and cost per strategy.
Use 1 to diversify existing matches without extra inference or 2–5 for multiple
regions. The option is mutually exclusive with `--regions`.

To try a wider search, add `--offset-windows` to
`--strategy uniform --refine --expand-regions 3`. The first window stays intact.
The two extra regions each sample two groups of ten images near the midpoints
between the peak and adjacent coarse samples. This uses the same image budget
with extra seeks. Inspect `expanded.offset_windows.applied` and `blocks` for
the actual groups. If a group would overlap existing samples, run out of
video or lack a required peak, the tool keeps the original windows. Use the
standard windows for short actions close to the coarse peak. Images between
offset groups have not necessarily been examined.

#### Dense review of one LHE video

When the initial 24 frames are too sparse, run the offline search directly
on a verified small MP4. Use the local competition environment with PyAV,
the source checksums and cached SigLIP2 weights. Choose an unused JPEG name
in an existing directory outside the source tree. Omit `--sheet` for JSON only.

```powershell
& .\.venv-runtime\Scripts\python.exe scripts/search_lhe_dense.py `
  --root E:/AIC2026/data/lhe --video LHE41 --query "a close view of two instruments" `
  --samples 360 --regions 3 --sheet outputs/LHE41-review.jpg
```

Choose 120, 360, 600 or 1080 samples and one to five regions. The default
scores at most 510 distinct images. It picks three peaks more than 40 seconds
apart and refines each region at 0.5 s and 0.1 s intervals. Read `windows`,
`insufficient_regions` and the top ten `hits` together. Multiply `pts` by
`time_base` for seconds. A finer grid may change which regions win or miss a
brief action. This can take minutes on CPU. It leaves the live index untouched.

### MVK1 object evidence

For MVK1, the optional spatial verifier reads `retrieval.advanced_kis.vbs_mvk1_object_archive`
(default `data/graphs/vbs-mvk1/objects.zip`). Prepare the ZIP locally before startup.
Match each VISIONE detection ID to the video and one-based ordinal in the MVK1 shot
table, then verify the middle frame and timestamp against the canonical frame.
Each `objects/<video_id>/<ordinal:03d>.json` member contains parallel arrays of
`detection_class_entities` (readable class names), `detection_scores` and
`detection_boxes` (normalized ymin, xmin, ymax, xmax). Include empty arrays for
frames with no detections. The browser can also read a separately built object
graph in `data/graphs/vbs-mvk1/object/`.

Check `batches.vbs-mvk1.channels` in `GET /v1/runtime/warmup` for `object_evidence`.
V3C and MVK2 skip this archive. VBS searches never use AIC object indexes.

### VBS clues and offline replay

For a manual search with successive hints, put the first clue in *Describe the moment*.
Paste the expanded KIST description into *Narrow it down*, or add one KISC detail per line
in that field. Keep earlier lines visible if they still apply. Each request folds repeated
prefixes and duplicate lines into a single query. Undo restores the previous turn.
The server keeps no shared conversation state.

Switch from *Frames* to *Videos* to see one card per batch and video, in first-hit order.
Use the arrows below a card to browse its other matches by original rank. Click a frame
to inspect up to four neighboring keyframes on each side. This switch groups the results
already on screen and leaves search scores, selection and submission coordinates intact.

#### Automatic KIST search

In a VBS session, choose the collection and paste a complete English description into
an empty **Describe the moment** field, or select all its text and replace it. Leave
**Narrow it down** empty. With **Auto-search pasted descriptions** enabled, the browser
starts a local search after 100 ms. Editing cancels a pending automatic search. Press
**Ctrl+Enter** to search immediately. Clear the checkbox to use a single query.

The browser collapses repeated sentences and searches the full description,
the opening and a distinctive detail such as a color, object, label or position.
If the subject leaves the frame, the final view can pair what remains with the
stated backdrop. For longer descriptions, the browser can also search the later
hints together. This fourth query requires at least two later parts totaling
8–50 words. It skips repeated queries and scenes with a separate closing view.
Splitting uses local
text rules and requires at least 12 words and two useful parts. A long single sentence
can split at a clause boundary. Short prompts and unsplittable descriptions still
work with **Search**. Explicit phrase marks, Vietnamese translation, reference images,
manual refinements, practice rounds and ordered `>>` steps keep their own search paths.

With V3C alone, the browser sends the first two requests together. After 65 ms
it can start the remaining queries even if the first pair is still running.
Other scopes use two requests at a time. The server overlaps lexical reads
with visual retrieval on automatic VBS queries. It still fuses results in
channel order. Only the first request needs a timeline for display. On the
other requests the browser sends `X-EviBind-Context: omit` to skip that
timeline while retaining topic and object ranking. If a topic lookup was
busy during the V3C burst, the browser retries that branch once after the
others finish.

Each request uses the selected scope and returns up to 50 frames. A frame is identified by batch,
video and source frame. Each query votes once per frame, starting at rank 1.

1. The first three queries form the shortlist using reciprocal rank fusion
   (RRF), adding `1 / (10 + rank)` for each match. Keep up to 50 frames.
   A fourth query can fill empty slots but cannot displace any shortlisted frame.
2. Within the shortlist, add `weight / (k + rank)` for each match. The full
   description gets weight 2, the opening and detail get 1 each, and the
   combined later hints get 0.5. Use `k = 12` for longer prompts and `k = 1`
   when two individual sentences concatenate to the full prompt. Exact ties follow
   the order of the queries, then the rank within each query.
3. If only the runner-up lies less than 1% below the leading score, use the
   higher first-stage shortlist score to decide between the two. This can
   swap the top two results. **Combined** shows when a swap occurred. The
   weighted scores and all positions from third onward stay unchanged.

The final list forms a single history entry. Open the **Combined** summary
below Search to inspect the queries, weights and any failures.
Select a frame to see its ranks. If a query fails, surviving lists still contribute.
If all fail, the search shows an error.

Only the full description supplies early frames, graph context and server timing.
The overall search timer includes all requests and fusion. Automatic pastes skip
DRES logging. An explicit search uses the existing logging settings once for the
combined results. Neither path submits an answer.

When pasting a longer hint, the browser can reuse an unchanged query from
the same tab for 60 seconds. It keeps up to 16 successful, nonempty branch
responses in memory. Reuse requires the same collections, language, query
text, result limit and graph requirement. The **Combined** list marks these
branches **Cached**. To refresh after an index update, click **Search** or
press **Ctrl+Enter**. Clearing recent searches also clears this cache.

For an optional local benchmark, provide a UTF-8 JSON array with one object per
labelled query. Give each object an `id`, `query`, string `video_id`, inclusive
`start_ms` and `end_ms`, and `batch_filters` such as `["vbs-v3c"]`. The script skips
marked or unsplittable queries, uses the browser's planner and fusion, and calls
only the loopback search API. Keep the labels and new result files outside Git.

```powershell
node scripts/benchmark_multi_query.cjs outputs/cases.json outputs/paired.jsonl 8081
node scripts/benchmark_multi_query.cjs outputs/cases.json outputs/warm.jsonl 8081 18 --warm
node scripts/benchmark_multi_query.cjs outputs/cases.json outputs/compare.jsonl 8081 --baseline outputs/previous.jsonl
node scripts/benchmark_multi_query.cjs outputs/cases.json outputs/speed.jsonl 8081 --speed --baseline outputs/weighted.jsonl
node scripts/benchmark_multi_query.cjs outputs/cases.json outputs/once.jsonl 8081 --current --baseline outputs/weighted.jsonl
node scripts/benchmark_multi_query.cjs --summary outputs/paired.jsonl
```

The paired run alternates which method runs first. The warm run primes each
query and rotates single, concurrent and sequential searches. Latencies cover
request dispatch through final ranking, excluding the paste delay and rendering.
Use an earlier equal-weight run as `--baseline` to compare the same task IDs.
This reruns the original query lists with equal weights and `k = 10` alongside
the full description and the current planner, cycling through six execution
orders. A `split` field in each case adds a separate summary for each group.

For a latency comparison use `--speed` with a previous **weighted** run.
The script checks that every query matches, then alternates the original
two-request schedule with the optimized one against the same running server.
Both arms use the same weighted RRF and bypass the browser cache. The output
includes request timings, search attempts and counts under one second.
The first arm can warm the server for the second. Use `--current` in place
of `--speed` to run each prompt just once, without priming it with another
method. This does not flush existing OS or service caches. Server-Timing stages such
as lexical and vector search can overlap, so their durations are not additive.

#### Optional local query decomposition

In a VBS-only session, **Split query locally** opens an editable preview. Enter up to
1,200 characters of Vietnamese or English across both fields. The browser asks the
server for `strategy: "local"` at `POST /v1/search/decompose` when the runtime
advertises `browser.local_split`. This uses text rules, works without Ollama and sends
no search or submission. For a longer sequence, type 2–20 events separated by `>>`.

For example, “Người đàn ông mở cửa rồi bước vào, sau đó ngồi xuống” gives three
steps. Check the order, edit the suggested phrases and repeat the subject if needed.
The rules can miss implicit events. The preview leaves room to add a second clue
when the description looks like a single scene.

- **Search alone** searches one clue immediately, without the other clues or context.
- **Search sequence** runs TRAKE with all the displayed steps in order. The second
  field can supply shared context or extend the sequence with a cue such as “then”.
- **Search one scene** searches all displayed clues together. Expect similar results
  to the original text if it already describes a single scene.
- **Restore original query** restores both fields and the original time window.
  The previous results remain visible until the next search.

All three search actions keep the collection filter. These actions never submit an answer.

Local sequence search uses the visual index of each enabled VBS batch. Warm-up builds
a separate timeline cache for each batch under `data/cache/trake-trajectories` by
default. After adding videos, restart the application to refresh the resident timelines.
Check `/readyz?workflow=trake` before searching. Each match stays within a single
video and batch. Combined results interleave the independent rankings. The VBS 2027
DRES profile still blocks TRAKE submissions.

With a configured VBS data root, persistent trajectories and
`retrieval.trake.v3c_local_trajectory_pages` enabled, V3C uses local SigLIP
matrices. Each range of 64 video IDs has a separate checksum-verified snapshot.
The reader checks the active video receipts against the collection, encoder,
frame mapping and matrix bytes before packing a new range. It rechecks the
inventory, generation and Qdrant count before admitting the full timeline.
Unchanged ranges are memory mapped on subsequent starts. The first build needs
about 3,096 bytes per frame plus metadata and keeps 5 GiB free. Changed ranges
can leave prior versions on disk. Missing or mismatched inputs block TRAKE for
the affected scope. Verify the active ledger and embedding root before retrying.
Set the flag to false and restart to use the previous Qdrant scroll implementation.

The optional English replay model remains available to API clients using
`strategy: "model"` or omitting the strategy. It selects up to two numbered excerpts.
This model runs separately from Visual Q&A. In a separate PowerShell session at the
project root, start the project-local Ollama executable on CPU. Use the port and model
from `assistant.vbs_decomposition` in `config/settings.yaml`. Skip this step if the
service is already listening.

```powershell
$env:OLLAMA_HOST = "127.0.0.1:11439"
$env:OLLAMA_NO_CLOUD = "1"
$env:OLLAMA_NUM_PARALLEL = "1"
$env:OLLAMA_MAX_LOADED_MODELS = "1"
$env:OLLAMA_NOPRUNE = "1"
$env:CUDA_VISIBLE_DEVICES = "-1"
$env:OLLAMA_MODELS = Join-Path $PWD "models/ollama"
$env:HOME = $env:USERPROFILE = Join-Path $PWD "data/cache/query-ollama-home"
$env:LOCALAPPDATA = Join-Path $env:HOME "local"
$env:APPDATA = Join-Path $env:HOME "roaming"
$env:TEMP = $env:TMP = Join-Path $PWD "data/cache/scratch"
New-Item -ItemType Directory -Force -Path $env:OLLAMA_MODELS,$env:LOCALAPPDATA,$env:APPDATA,$env:TEMP | Out-Null
& .\.tools\Ollama\ollama.exe serve
```

For a first install only, set `$env:OLLAMA_HOST = "127.0.0.1:11439"` in a second
PowerShell session and run `& .\.tools\Ollama\ollama.exe pull qwen2.5:1.5b-instruct-q4_K_M`.
The application checks the configured model digest before sending text to loopback.
Missing or incompatible models leave manual search and `>>` available. No search
request downloads weights or calls a cloud model for decomposition.

##### Query language and translation

When the runtime advertises `browser.query_language`, select **Auto**, **VI** or
**EN** beside the first field. Use **EN** for English text that contains Vietnamese
names. Use Vietnamese diacritics. Selecting **VI** routes the text to the translator
but cannot supply missing accents. Warm-up prepares the local translator on VBS
when the visual index and the translation assets are available.

After text search, expand the translation under **Search** to inspect the English
version or a failure. The server keeps recognized names and labels outside the model
and reassembles the spans in order. Check signs, negatives and colors manually.
**Search with this English** sends the edited full description for one text search.
The original text stays available for retrieval. Ordinary **Search** returns to the
selected language setting. For a sequence, the count includes the overall description
and each step. Edit the individual steps in the search field.

`POST /v1/search` accepts `query_language` with values `auto`, `vi` or `en` and a
nonblank `english_text_override` of up to 4,096 characters for text queries. A
reference frame cannot be combined with this override. The optional `query_processing`
object reports the text retrieval route. Graph uses the original wording. For
Vietnamese speech searches that include V3C, ASR can try the English text if the
original variants find nothing. Quoted searches retain their exact wording.

#### Running the replay

For a reproducible comparison, point the replay tool at a local copy of
[VBS-Archive](https://github.com/lucaro/VBS-Archive) with the 2025 and 2026 filtered run
exports. Choose a new output path for each run. The text baseline uses the three Whisper
ZIP files in memory. The image baseline uses the local competition environment and existing
V3C matrices for the configured SigLIP2 revision. Both run offline on CPU without DRES,
Qdrant or Meilisearch.

```powershell
$data = "E:/AIC2026/data"
& .\.venv\Scripts\python.exe scripts/replay_vbs.py --archive "$data/vbs_archive" --whisper "$data/whisper_transcripts" --out outputs/evaluation/vbs-text.json
$matrices = "$data/embeddings/vbs-v3c/f0eb28f4eb20d306"
& .\.venv-runtime\Scripts\python.exe scripts/replay_vbs.py --archive "$data/vbs_archive" --matrices $matrices --out outputs/evaluation/vbs-visual.json
& .\.venv-runtime\Scripts\python.exe scripts/replay_vbs.py --matrices $matrices --hint "A woman walks." --hint "Then a man sits." --limit 10

# Freeze KIST choices with the local text server, then replay offline without it.
$choices = "outputs/evaluation/vbs-kist-choices.json"
& .\.venv\Scripts\python.exe scripts/decompose_vbs.py --archive "$data/vbs_archive" --out $choices
& .\.venv-runtime\Scripts\python.exe scripts/replay_vbs.py --archive "$data/vbs_archive" --matrices $matrices --decompositions $choices --out outputs/evaluation/vbs-order.json
```

The default report covers played rounds. `--include-unused` adds separate groups for unused
templates, which can share target videos with played tasks. The scorer reads KIST hints at
their release times. It uses the 2025 Zoom chat as approximate KISC evidence, matched to
round windows in CET after removing speaker labels, quoted questions and question-only lines.
It reports the first clue and the last change in each minute. Missing conversations remain
`no_hints`. QA measures localization of the displayed clip. AVS measures the first observed
correct video from the submissions pool. Unjudged templates and targets outside the index
are counted separately. Top-1 and top-10 are counts. MRR uses only scored tasks at their
final reveal, with a zero for misses beyond the cutoff. Check timestamps and neighborhood
diagnostics separately from video rank. The offline top five frames per video can include
frames outside a live result page.

The frozen file binds excerpt indices to the exact clues visible at each reveal, the
parser version and the model digest. To study unused templates, add `--include-unused`
to both commands. `llm_parts_rrf` combines the full query and selected details.
`llm_temporal_rrf` adds the aligned pair for ordered suggestions. `ordered_only` and
`reversed_only` use the identical two excerpts with opposite order and report their own
eligible counts. A correct video can still have one or both anchors outside the target
interval. The count `both_anchors_in_interval` requires both timestamps inside the
interval and does not establish that each action is visible. These experiments run
offline. The browser uses the existing search or TRAKE route after operator review.

The experiment compares the latest clue, cumulative text, and reciprocal rank fusion
of the full description with its distinct clues. The temporal variant uses the existing
TRAKE aligner on explicit English event pairs with a soft gap penalty beyond 120 seconds.
It falls back to clue fusion when no ordered evidence is available. Both fusion variants
are confined to the replay tool. The incremental task design follows the
[VBS 2025 results paper](https://arxiv.org/abs/2509.12000). The two-event experiment
draws on [VISIONE 5.0](https://iris.cnr.it/bitstream/20.500.14243/485001/1/2024_VBS2024_VISIONE_V_431.pdf)
and [NII-UIT at VBS 2025](https://link.springer.com/chapter/10.1007/978-981-96-2074-6_38).

#### Checking KIST actions

Use `--kist-only` to restrict a visual replay to KIST. The report distinguishes a target
video in the index from a target interval that actually contains a sampled frame.
For finer checks, prepare a private JSON file like the example below. Replace the example
values with the archive task name, five-digit video ID, distinct verbatim excerpts from
the last reveal in chronological order and reviewed keyframe times in milliseconds.

```json
{
  "cases": [{
    "task": "example",
    "video_id": "01234",
    "actions": [
      {"phrase": "a person opens the door", "times_ms": [10100, 10500]},
      {"phrase": "enters the room", "times_ms": []},
      {"phrase": "closes the door", "times_ms": [12700]}
    ]
  }]
}
```

Supply 2–20 actions per case. Each list must be increasing and contain only timestamps
in the official interval and the selected video's timeline. Use an empty list when the
action cannot be confirmed. The aligner still searches for that step. Only the phrases
go into the search, with the reference timestamps reserved for scoring.

```powershell
& .\.venv-runtime\Scripts\python.exe scripts/replay_vbs.py --archive "$data/vbs_archive" --matrices $matrices --kist-only --decompositions $choices --action-labels outputs/evaluation/actions.json --out outputs/evaluation/kist-actions.json
```

Check `action_localization` for independent searches, the full ordered sequence, its
reverse and any matching pair from frozen local choices. The reverse control maps times
back to the original action. A miss at the video cutoff counts against accuracy. Mean
and median errors cover returned targets only. An exact hit means the selected frame
matches a reviewed timestamp. The one-second tolerance is inclusive. The top-1 measure
also requires the right video first. Sequence counts separate success on all visible
steps from success on fully labelled sequences. Record how labels were selected and
reviewed. A single still may not establish motion or an action's true start or end.

#### Reviewing two spoken phrases in V3C

When two phrases are spoken in order, search the locally indexed V3C Whisper
segments directly. This CPU-only command reads the configured artifact database
in read-only mode. It can find speech in a video absent from TRAKE's first 100
results. Supply words likely to occur in the transcript, in its original language.

```powershell
& .\.venv\Scripts\python.exe scripts/review_vbs_speech.py `
  --first "curries and Portuguese dishes" --then "flavors are souvenirs of travel" `
  --max-span-ms 30000 --limit 5
```

Each phrase must match at least two distinct terms after removing common English
words and at least half its inverse-document-frequency weight in one segment.
The tool ranks one pair of distinct segments per video by mean coverage. The
second midpoint must be later and within the requested span (1–30,000 ms).
No matching pair yields an empty list. Missing ASR data is an error. To choose
a different artifact database, pass `--database` and its path.

The JSON includes cue intervals, text and `midpoint_ms`. For long cues it also
offers `estimated_term_times_ms` by dividing each cue evenly among words and
averaging the positions of matching words. An estimate that breaks order or
span is omitted as `null`. Pauses, repeated words, paraphrases and transcription
errors can invalidate these estimates. Verify by listening. These are playback
hints only. The command never changes browser results or creates submission IDs.

#### Reviewing short actions in one V3C video

When the right video is clear but an action falls between keyframes, use the
optional offline tool on a local MP4. Use the complete clip on the original clock,
named with the same five-digit ID as its V3C matrix. The filename identifies the
video, so check that the file belongs to that ID. The tool requires the competition
runtime, cached SigLIP2 weights and a matching matrix under
`<VBS data root>/embeddings/vbs-v3c/<model fingerprint>/`. For example, adapt these
paths and descriptions to a video already present on your machine.

```powershell
$env:AIC_VBS_DATA_ROOT = "E:/AIC2026/data"
& .\.venv-runtime\Scripts\python.exe scripts/refine_vbs_sequence.py `
  --video data/v3c/verysmall/17265.mp4 --max-span-ms 12000 `
  --stage "A distant skier descends a snowy slope from near a blue building" `
  --stage "A skier in red rides up a black rail next to blue flags" `
  --stage "The skier glides past advertising banners near a red arch"
```

Supply 2–20 short descriptions in order. The default is CPU with a 12 second
limit. Use `--device cuda` on a compatible GPU with free memory. This decodes the
entire file, so cost grows with duration. It selects the first decoded frame at or
after 0.5, 1.5, 2.5 seconds and so on, encodes up to four images at a time, and
aligns over both sources. An indexed frame wins a timestamp tie. The JSON shows
`timestamp_ms` and `source` for each step. Treat these as playback suggestions and
check the video, especially when a scene repeats. The command has no effect on the
browser ranking or indexes. It neither generates submission frame IDs nor submits
anything to DRES.

By default the tool returns one sequence using visual similarity. Add
`--candidates 3` to compare up to three separate sequences. The first sequence
is still in `steps`. The `candidates` list includes that same sequence at rank 1.
For English stages, `--trake-english` uses the TRAKE query variants with the
stage descriptions joined by commas as the global description. Additional
sampled frames can still change the suggested times relative to the browser.

Choose the frame set with `--sampling`. The default `uniform` keeps the
one-second grid. `indexed` uses just the shot frames. `gap-fill` keeps every
shot frame and adds samples near the midpoint of gaps longer than two seconds.
It repeats on each half and chooses the earlier frame on a tie. It also adds
the first or last sample if the corresponding end is uncovered by more than
one second. It checks actual presentation timestamps before encoding, so a
cold run may decode the MP4 twice. This can reduce model calls while increasing
decode time. Use `--cache-dir outputs/vbs-review-cache` to reuse the sampled
features across queries. The optional cache keys include the MP4 content,
model fingerprint, shot timestamps, sampling rule and motion setting. Keep it
local. A warm run still reads the MP4 to verify its hash.

To keep an indexed suggestion while inspecting alternative timings, add
`--sampling compare --candidates 3 --trake-english` to the example. This uses
the same cache as `gap-fill`. The `review_options` array alternates indexed
and gap-filled paths, removes identical timestamp sequences and keeps at most
three. Its first entry is also in `steps`. If the indexed timeline cannot
form a chain, the first available gap-filled option takes its place. These
options may cover the same occurrence. For separate occurrences on a single
timeline, select `indexed`, `uniform` or `gap-fill` instead.

Use `--sampling local` to keep all shot frames and sample at 1 Hz inside
up to three disjoint windows. Each center maximizes the weakest stage similarity
among the remaining indexed frames. The radius is the requested span capped at
12 seconds. `--sampling local-4hz` uses the same windows with a 250 ms grid.
The full video is still decoded. Only samples inside the windows are encoded.
The JSON lists the actual windows in `windows_ms`. Cache keys include the windows.

For quick review use `--sampling local-compare --candidates 3 --trake-english`.
This alternates indexed and local 1 Hz timings. If the steps appear too close
together, add `--spread` to try one alternative with gaps of at least the span
divided by the number of steps, rounded up in milliseconds. For example, three
steps in 12 seconds require four seconds between adjacent steps in this option.
When available, the first indexed and local suggestions take priority. Only
the option labelled `local-spaced` enforces this extra gap. A duplicate or
infeasible alternative takes no slot. Leave this flag off for rapid actions.

For rapid or repeated actions, try `--compact` with the three-option local
comparison. This looks for one complete sequence in half the requested
span, rounded down in milliseconds, using the same frames and windows. With
a 12-second span the `local-compact` option covers at most six seconds. The
first indexed and local matches keep priority. If you request both `--compact`
and `--spread`, the shorter option is considered before the spaced one.
Only three distinct timings fit, so compare separate runs for slow actions.

To cap the number of **extra** frames encoded in any local mode, add
`--sample-budget 48`. This skips timestamps already in the index and selects
up to 48 positions evenly across the remaining list in time order. Short
videos may have fewer. Check `sample_count` before comparing costs. The budget
is part of the cache key. An uncached run decodes twice to select actual
timestamps before encoding. This can take longer even with fewer model calls.

Add `--seek` to a local mode to scan compressed packet timestamps once per
pass and decode selected regions from preceding independent frames. This can
save decoding time on long H.264 MP4 files. The scan still reads the full
compressed stream and may cost more on short clips. Unsupported packet
layouts use sequential decoding. A truncated packet table or a mismatched
clock stops the review. Check the file first and omit `--seek` to compare
sequentially. The two modes use separate feature caches.

For a **known interval with repeated actions**, try `--sampling local
--candidates 3 --repeat-ms 20000 30000` with the default scoring argument.
Replace those values with inclusive start and end milliseconds on the original
MP4 clock. This experimental mode examines that interval at 1 Hz plus the
indexed shots inside it. It rewards a shift in visual similarity from one
step description to the next within 0.2 to 2 seconds. It cannot confirm object
identity or prove that a handover took place. The result reports `transition`
scoring. If every suggestion takes more than half the allowed duration, a
shorter alternative can replace overlapping suggestions. The output includes
up to three sequences at least one second apart. A review slot is a choice,
not a count of all occurrences. For an unknown interval or slow actions keep
the usual local comparison and check `--spread` separately.

To inspect results from any sampling mode, pass `--review-html outputs/review.html`
with a new filename in an existing folder. Open the resulting page locally.
The page embeds the descriptions and images, so keep it private and out of Git.
It needs no server or JavaScript. Use **Match** for the proposed frames or
compare all steps half a second or one second earlier or later. The image
shows the actual playback time and the caption preserves the original suggestion.
Each proposed time must exist on the MP4 clock rounded to milliseconds. Neighbor
previews use the first available frame within 125 ms after the requested time.
A missing neighbor is marked unavailable. Export adds a decoding pass, leaves
the JSON on standard output unchanged and never changes the live search or
submits a result.

For **independent adjustment**, add `--fine-review-sha256 <expected-digest>`
to the same command with a new `--review-html` filename. Supply a previously
verified SHA-256 for the selected MP4. The optional page uses local JavaScript
and embeds up to nine frames per step, at nominal 250 ms intervals from
−1 s to +1 s. It keeps exact centers, omits missing neighbors and applies the
same 125 ms allowance for the next actual frame. When using `--repeat-ms`,
frames outside that interval are excluded. Times printed under the frames
are actual MP4 times rounded to milliseconds. Pick one time per row. The
summary warns if the order or time limit is violated. **Restore original**
resets one option. This page neither writes nor submits a selection. Reloading
clears changes. Extra frames are decoded only for inspection. Rankings,
encoder sampling and the search index stay unchanged.

The experimental `--scoring state` adds a quarter of the difference between
correct and swapped frame assignments for each adjacent pair of stages.
It can favor a different occurrence when actions repeat. Compare the resulting
timestamps with the default on the same frame set. On the uniform grid,
`--scoring context` uses evidence for the previous step before each match and
the next step after it. `--scoring motion` also rewards movement after
compensating for camera translation. In local modes, motion contributes only
at sampled times and resets between windows. Context requires uniform sampling.
Cuts, camera rotation and small gestures can mislead the motion estimate.
Compare the full sequences with `--scoring visual` before relying on them.

#### Comparing VBS moments offline

To compare distinct points in a long video, run a single English description
against your local VBS SigLIP2 matrices. Supply one or more batch directories,
each containing the configured model fingerprint directory, or pass those
fingerprint directories directly. Each video needs its paired JSON and NPY
files. Use the competition runtime with local weights. The default device is
CPU. Use `--device cuda` if the GPU has enough free memory.

```powershell
$root = 'E:/AIC2026/data/embeddings'
.\.venv-runtime\Scripts\python.exe scripts/rank_vbs_moments.py `
  --query "A cyclist crosses a bridge. A river is visible below." `
  --matrices "$root/vbs-v3c" "$root/vbs-mvk1" "$root/vbs-mvk2"
```

The JSON field `groups` holds the ten highest-scoring videos and up to
three moments per video. The first moment is the highest cosine match
across all query chunks. Additional moments must be at least five seconds
apart. Selection combines agreement across query chunks within that video
with support from frames within 2.5 seconds. The separate `ranked` list
holds up to ten images across all groups, ordered by cosine. Short videos
can yield fewer choices. A video in `groups` can be absent from `ranked`.

Add `--adaptive` to try a sentence-based alternative. It looks for
agreement across sentences near the frame, then a distinctive detail.
The ten-image list follows video order. It includes additional moments only
for peaks above the upper quartile plus 1.5 times the interquartile range
of the shortlisted video peaks. Read `timestamp_ms` to inspect the moment
and use the batch, video and `source_frame_idx` to identify the frame.
The command supports up to 250,000 rows and 4,096 input characters.
Sentence-based modes accept up to 16 sentences. Each mode is experimental.
The command never changes browser ranking, updates the index or submits an answer.

Use `--events` to separate moments by changes between adjacent normalized
image vectors. A cut occurs above the video's median cosine distance, after
a gap over five seconds or at ten seconds from the current region start.
Within each region the method combines sentence agreement with the best
local match for each sentence. A third choice looks for a distinctive detail.
For a single sentence the ten-image list retains the original cosine order.
Groups are a separate view of the video and may omit some of these ten images.

Use `--preserve` instead to keep the cosine order for longer descriptions too,
reserving up to two final slots for unseen alternatives from the top video
when its peak is above the same quartile threshold. You can include the
`vbs-lhe` matrix directory in any mode when available.

#### Inspecting V3C keyframe gaps

Use a verified V3C small MP4 with its original five-digit filename.
Keep the T-11 manifest and its neighboring image directory together.
Use the SHA-256 digest from a trusted local receipt. This example assumes
the MP4 and its receipt have already been saved on the machine.

```powershell
$receipt = Get-Content 'D:/private/small/receipt.json' -Raw | ConvertFrom-Json
.\.venv-runtime\Scripts\python.exe scripts/review_v3c_gap.py `
  --video D:/private/small/15066.mp4 `
  --manifest E:/AIC2026/data/v3c/keyframes/15066.json `
  --sha256 $receipt.'15066'.sha256 --output outputs/gap-15066
```

The tool checks the MP4 hash and reproduces T-11 reference images before
accepting the source. For every gap longer than two seconds between
consecutive representatives, it selects frames closest to half-second
marks one second apart, starting at 0.5 s on the video clock. Ties favor
the earlier frame. Duplicate points and endpoints are excluded. No samples
are added before the first representative or after the last one.

Omit `--output` to inspect the JSON without saving images. With a new
output folder, the command also writes a private WebP set and manifest.
A repeat must match the saved outputs. Use PTS with the recorded time base
to recover the original timestamp. These images have no canonical frame
IDs in the index. Keep them local and out of submissions.

#### Checking an LHE interval offline

Use the competition runtime with PyAV and a local LHE small MP4. The file must
have its original name (`LHE01.mp4` through `LHE75.mp4`) and the trusted
`vbslhe-SHA256.txt` catalog in the same directory. The command verifies the
entire MP4 first. It prints a JSON list of frames with their presentation
timestamps (PTS) inside a report. To make a private contact sheet, include
`--review-html` with a new filename under an existing local directory.

```powershell
.\.venv-runtime\Scripts\python.exe scripts/review_lhe_window.py `
  --video E:/AIC2026/data/lhe/small/LHE/LHE41.mp4 `
  --window-ms 24000 27000 --focus-ms 25225 --radius-ms 250 `
  --review-html outputs/lhe41-review.html
```

Choose a window of at most 30 seconds. The overview takes the first frame at
or after each whole second. The fine view adds every frame within the chosen
radius (1–1,000 ms, default 250) around the focus, clipped to the window.
Focus defaults to the midpoint. Both endpoints are inclusive. Multiply PTS
by the reported time base for exact seconds. A narrow interval can contain
no frame. A misplaced focus can still miss a short event.

Open the HTML file locally, click a frame and use the arrow keys to compare
neighbors. Run the command again with a different focus and a new filename
to examine another moment. The page embeds private images and keeps the
selection in memory. Keep it out of Git. This tool works independently of
the search index and never submits results.

#### Optional offline coverage for V3C1 and V3C2

An isolated replay can use existing local copies of `msb.tar.gz` and
`features-clip-laion.tar.gz` from [Amato et al., VISIONE](https://zenodo.org/records/8188570).
The reader pins those two files by checksum and matches complete VISIONE identifiers
to middle frames. It reads both archives sequentially and writes only the selected
matrices. Use a new output directory. The sample includes all KIST targets from both
years, including unused tasks, and fills the remaining places by a stable hash of
video IDs. Its ranks describe a target-enriched sample and cannot estimate full-corpus
performance. Observe the rights and attribution requirements of the original sources.
The linked record is labelled v1. Its authors recommend v2 because earlier features may
contain inconsistencies. Treat results with these checksums as exploratory. The checks
verify file identity and timestamp joins, and cannot certify the feature contents.

```powershell
$panel = "outputs/evaluation/visione-panel"
$clip = "models/visione-clip-h14-text/1c2b8495b2"
& $Uv run --frozen --group vbs-archive python scripts/prepare_visione_kist.py --features "$data/v3c/visione_v3c12" --archive "$data/vbs_archive" --size 300 --out $panel
& .\.venv-runtime\Scripts\python.exe scripts/replay_vbs.py --archive "$data/vbs_archive" --kist-only --matrices "$panel/matrices" --visione-model $clip --out outputs/evaluation/kist-clip.json
```

Set `$Uv` to the project uv executable. Point `$clip` at a local directory containing
`config.json`, `tokenizer.json` and `model.safetensors` from the pinned
[LAION CLIP ViT-H/14 checkpoint](https://huggingface.co/laion/CLIP-ViT-H-14-laion2B-s32B-b79K/tree/1c2b8495b28150b8a4922ee1c8edee224c284c0c).
The CPU reader checks SHA-256 before loading the text tower. It also accepts the verified
text-only subset listed in `src/evaluation/vbs_visione.py`. For a coverage diagnostic
across two disjoint panels, pass SigLIP2 directories to `--matrices` and add
`--visione-model $clip --visione-panel "$panel/matrices"`. The tool alternates ranked
videos with SigLIP2 first, which favors that panel at rank one. Inspect each panel
separately for quality. No CLIP vectors or scores enter the live services.

## Layout

The page has three panels, following the GRASP-style mockups used for the project:

- In **Search**, enter a description and optionally narrow it down. In *Speech map*, use
  *Map links* to filter `NEXT`, `MENTIONS`, `SHARES_ENTITY` and `GRAPH_RELATION`.
  Count/colour/spatial queries show *Looking for* (the parsed objects and relations). The footer
  holds the *Selected* export dialog and the *DRES* connection; searches cover every dataset
  the runtime serves.
- **Results** shows a frame grid with *speech* and *objects* tags and detection boxes.
  *Speech map* gives each video a row labelled with its highest frame rank or *Context*.
  Within each row, `NEXT` arrows connect consecutive transcript parts and `···` marks gaps.
  Dashed arcs show similar topics or shared names. Enable `MENTIONS` to see names under parts.
  Choose a video or part to pin and zoom its row. Double-click the background to fit all rows.
- **Sequences**: separating steps with `>>` (`bật bếp >> xào rau >> cho thịt ra đĩa`) searches
  for videos where the steps happen in that order (the TRAKE alignment API). Each result row
  shows one frame per step. *Submit sequence* sends the frame list only when the DRES profile
  permits TRAKE submissions.
- **Short actions**. With two or more steps, **Time from first to last step** offers
  **Any duration** (default), 6, 12 or 30 seconds. For example, try
  `a hand reaches for a cup >> the cup touches the lips >> the cup returns to the table`
  with 12 seconds. This limits the entire sequence, including all intermediate steps.
  Change the duration and search again to compare results. **Undo** restores the previous
  result and duration for the same query. A sparse video may have too few distinct frames
  in the window. Widen it or select **Any duration** if needed.
  Clients can send an optional integer `max_span_ms` from 1 to 120000 to
  `POST /v1/trake/search` when the runtime advertises `trake.max_span_ms`.
  The first and last timestamps may be exactly that far apart. Alignment searches for the
  best feasible chain in each candidate video and skips videos with no such chain. The
  existing gap and shot penalties still apply. Omitting the field preserves the original
  search. The time limit does not create additional frames or estimate action boundaries.
  On the paged V3C index, changing a duration or asking for additional occurrences can
  reuse exact per-frame scores for the last set of encoded prompts. Each change still
  applies current lexical filters and recomputes the temporal alignment. A new index
  revision starts with an empty cache. The cache holds one score matrix of at most
  64 MiB. Larger requests use the existing block scan.
  Constrained alignment has a two-second computation budget, separate from retrieval.
  If it expires, the affected batch uses unconstrained alignment. Check
  `trake_span_deadline_unbounded` in the temporal sequence diagnostics before relying
  on the duration. In a multi-batch response the channel name includes the batch ID.
  In a VBS-only search with a duration selected, expand **1 other moment** or
  **2 other moments** to inspect additional matches in that video. Each sequence
  includes every step. The gap between sequences is at least one second. Selecting
  a frame opens its details. Expanding the row makes no new search request.
  When the runtime advertises `trake.vbs_occurrences`, clients may request
  `occurrences_per_video` from 1 (default) to 3. Values above 1 require a VBS
  scope and `max_span_ms`. The best sequence stays in `stage_matches`. Additional
  sequences appear in `alternative_matches` only when available. The API still
  ranks each video once. For time-limited VBS queries, the runtime scores each
  video against the same cached frames used for alignment. It uses the best frame
  per query variant to form the candidate list. This scan can cost more on large
  collections. Searches with **Any duration** keep the existing grouped search.
- **Details** and **AI Assistant**: the selected part's video, time range, shots, keyframe and
  transcript; *Submit to DRES*, *Submit Q&A*, *Select*, and *Similar frames*; strips of previous/next
  parts and nearby frames for temporal browsing. Click the picture for a large viewer (← / →
  walk the nearby frames). Drag the dividers between the three columns and between Details and
  the assistant to resize them; sizes are remembered per browser, double-click resets.
  Saved widths shrink on a smaller window so the results stay visible. *Submit to DRES* is the
  main action. The rank note appears only when speech or objects changed or explain the rank.
- **AI Assistant** starts folded, with its message box still available. Click its header to
  open it, or send a message. The browser remembers whether it was open.

Ask Visual Q&A from the Details panel or the chat. Use `>>` in the search box for
TRAKE. The VBS profile keeps sequence submission disabled. To diagnose a blocked
search, check `/v1/runtime/warmup`, `/readyz` and batch readiness.

## VBS readiness and recovery

The runtime warms KIS in every selected batch first. Inspect `search_usable`
or `workflows.kis.usable` to start searching while the overall state is still
`warming`. QA readiness is independent of the sequential TRAKE cache builds.
The answer stage also requires an available provider. You can search a healthy
subset when another collection fails.

The search readiness endpoint includes `checks.vbs_qdrant.state` and
`latency_ms`. A live probe shares a five-second cache and a two-second
wall-clock budget across the configured scope. Healthy green collections
report `ready`. A yellow collection with a healthy optimizer reports
`optimizing`. An inaccessible, empty or incompatible collection reports
`unreachable`. Both latter states give `status: degraded`. Check workflow
usability separately. The probe never initiates index writes.

During startup, the runtime rechecks a healthy yellow collection for up to
20 seconds within the startup budget. After a failed warm-up with
`collection_optimizing` or `service_unavailable`, the next KIS request or
`POST /v1/runtime/warmup/start` after 30 seconds starts a fresh audit.
The triggering request may still receive HTTP 503. Retry once KIS is usable.
For a missing collection, incorrect dimension or optimizer failure, fix the
underlying issue before relaunching. The default VBS Qdrant client timeout
is 8 seconds for interactive calls and 60 seconds for indexing. These are
per-call limits. The browser warns about missing channels on partial results
and displays **Search index unavailable** for an unreliable empty response.

For VBS images on slow drives, bounded background reads populate the color
cache. A request missing its verification deadline keeps the original ranking.
The 20 ms verification interval excludes metadata and object prefetch. With the
standard single-collection object archive, the service loads metadata for all
applicable candidates and for the best remaining candidates that can reach the
color check. This preserves the spatial depth. A cold image may still be missing
when the deadline expires. A repeat search can use the completed read.

## Interaction and performance

The browser keeps view state and updates only affected components through HTTP calls. Selecting
a result, filtering relations, panning, or switching views never reruns a Python application.
Search, refinement, uncached images, and VLM answers still require backend work; the UI change
alone does not change retrieval quality or inference time. A topic-graph search is an
in-memory NumPy search over the loaded artifact plus one CPU text encoding of the query.

## Competition shortcuts

The compact search footer currently shows only **DRES**. Bookmarks still work.
To restore **Practice** and **Selected**, remove `data-dres-only` from the
`foot-buttons` container in `app/web/index.html` and refresh the page.

In **Frames**, hover over a thumbnail and click its bookmark to toggle a KIS
selection directly. Touch devices show the bookmark without hovering. This
leaves **Details** on the current frame and skips loading context for the
bookmarked result. With the full footer enabled, open **Selected** to review
or reorder the shortlist.

From either query field, **Ctrl+Enter** (Cmd+Enter on macOS) searches and moves
focus to the first result in Frames if you have left the query untouched.
Clicking a thumbnail also focuses it. Use the **Keys** button for a reminder.
The blue focus outline marks the target for shortcuts. The green selection
border still identifies the frame shown in Details. They can differ.

| Key with a frame focused | Action |
|---|---|
| Arrow keys | Move focus through the visible grid without fetching Details |
| 1–9 | Inspect the corresponding rank |
| Enter | Inspect the focused result |
| Space | Toggle the focused frame in the KIS shortlist |
| Z | Enlarge results in rank order. Use left/right, **Select**, or **Open in details** |
| V | Open Full video when the runtime supports it |
| D | Preview a KIS submission for the focused result or open the DRES connection dialog |
| Q | Type a Q&A answer for the focused result |
| B | Keep this result set and edit the refinement, or swap with the kept set |
| R | Edit the refinement |
| M | Toggle Race mode outside Practice |
| Escape | Hide the details pane in desktop Race mode |
| / | Select the first query for editing. The optional refinement stays in place |

The frame shortcuts require focus on a card. **M** also works before a search.
Text fields, selectors and dialogs retain their own controls. DRES requires explicit confirmation.
For an offline browser test, use a local Node environment with Playwright and
Chrome available. Run `node tests/web/competition.cjs` from the repository root.
Set `CHROME_PATH` for a different executable. The test intercepts every browser
request. Add `--measure` for a synthetic latency and action-count check.

## Race mode and timed practice

Press **M** to toggle **Race mode**. If you are typing, leave the input field
first. Practice locks the layout during a round. Above 1100 px the results use the space
normally reserved for the right pane. Inspect a frame to reopen that pane or choose
**Details** for the assistant. Use the × in the pane header to expand results again.
Smaller screens keep the stacked layout. The switch resets on reload.

In Race mode, pausing over a frame or focusing it for at least 180 ms can warm the
neighbor and transcript APIs and two ordinary neighboring thumbnails. The browser
tries at most three distinct frames per result set, one group of reads at a time.
It skips hidden tabs, open dialogs and reported data-saving or 2G connections.
Moving on cancels the pending timer. An inspection can reuse in-flight reads.
Speculation never asks for a full-resolution image, a model answer or a submission.
Disable Race mode to stop scheduling reads. Already issued reads may complete.

**Keep results** retains a comparison in tab memory across changes to the first
description, refinement or collection. Run a second search, then click the saved
label to swap between the two sets. The button beside it forgets the comparison.
**Undo**, **Redo** and **First** recall turns of the current search. Changing a
refinement after Undo starts a new branch. Each branch retains the first turn and
up to 20 later ones. Restoring a turn never repeats the ranking request.

Select the **ms** value below Search for the time to parsed response, next layout
and first ranked thumbnail decode when available. This measures client readiness.
It excludes the time a person needs to spot a match. Successful `POST /v1/search`
responses also expose a `Server-Timing` header with the ASGI time to response
headers and the stages that ran. Look at frame lookup, text, vector search,
verification and graph wait before changing model settings. Topic matching runs
alongside retrieval. The measured stages overlap and should not be summed.
Restoring a saved turn shows its original search time and hides live latency.
For a streaming search the last record carries the server timings. The
thumbnail measurement in the dialog refers to the final grid.

### Practice a round

Enable the [full footer](#competition-shortcuts) to show **Practice**.

1. Choose the layout before starting. **Practice · 30 s** accepts a local UTF-8
   JSON file up to 1 MiB. The top-level object has `version` equal to 1 and a
   `tasks` array of 1–200 tasks. Each needs a unique string `id`, a single
   `query`, an active `batch_id`, a string `video_id` and integer `start_ms` and
   `end_ms` in [0, 86400000]. The deck contains the answer key. Keep it private.
2. **Start practice** replaces search history, including the kept comparison. The
   timer starts as the question opens and the first search runs across the active
   collections. Edit the text or switch collection to try again. During practice
   DRES and shortlist export are disabled and the chat input is unavailable.
3. Select a frame with its bookmark, **Select** or Space. A correct pick matches
   the batch, video and inclusive time interval before 30 seconds elapse. Picks
   never change the competition shortlist. **Next** advances after a correct pick
   or timeout. **Skip** counts as an unsuccessful attempt at the current round.
4. **End practice** clears practice results from the grid and restores regular
   controls. **Save results** downloads per-round IDs, outcomes, elapsed times,
   layout, searches, picks and action counts. The denominator is rounds started.
   Actions count pointer presses and non-repeated key presses, excluding modifier
   keys, ordinary text input and round controls. The score is a local training
   measure. It does not represent a DRES verdict.

### Compare Normal and Race

Choose **Compare layouts · Normal first** or **Compare layouts · Race first** in
the practice dialog. Use at least two distinct questions. The first layout
changes every pair. For example, Normal first runs Normal, Race, Race, Normal
for the first four scored rounds. An odd deck begins with a warm-up in your
original layout. The layout is restored when you leave practice.

Only complete pairs enter the comparison. Skips and timeouts count against the
success rate. Median elapsed time covers successful rounds, including the initial
search. Misses count incorrect picks. Expand **All rounds** to see individual
outcomes, including any warm-up and incomplete pair. Use similar difficulty
within each pair. For a stronger comparison, give a second player the same
questions with the opposite starting layout.

The version 1 download includes `layoutPlan` and the per-round fields below.
Use opaque task IDs. Questions, answer intervals and player names are omitted.

| Field | Meaning |
|---|---|
| `pair` | One-based pair, zero for warm-up, null in single-layout practice |
| `first_layout_ms` | Time from round start until the initial results layout, before waiting for every image to decode |
| `initial_target` | Whether an exact qualifying frame appeared anywhere in the initial result list |
| `first_pick_ms` | Time from round start until the first pick, including incorrect picks |

Missing measurements are null. Layout time can be missing if the initial search
was interrupted or the round ended before rendering. A hit in the initial list
can still require scrolling. When the corpus is growing, compare initial target
availability as well as time and accuracy.

To generate a private deck, point the builder at the local VBS archive and the
active SQLite directory. Use a new output directory for a later snapshot.

```powershell
$state = Get-Content data/state/vbs-corpus/status.json -Raw | ConvertFrom-Json
$stateDir = Split-Path -Parent $state.databases.artifact_db
.\.venv\Scripts\python.exe scripts/build_kis_practice.py --data-root $env:AIC_VBS_DATA_ROOT --state-dir $stateDir --out outputs/evaluation/kis-practice
```

The builder checks the VBS 2025/2026 filtered archives, frame and vector receipts
and local keyframes. A valid frame in the collection does not guarantee its
presence in the top 50. Import `kis-practice.json` or one of the separate A/B
decks. Use `node tests/web/race.cjs` with the same offline Chrome setup as above
to check the controls, request limits and local scoring.

## Search

Plain text searches for a scene. `POST /v1/search` runs conventional retrieval (visual CLIP/SigLIP2 vectors
in Qdrant, OCR/ASR/metadata text in Meilisearch, already fused by the pipeline) and, in
parallel, the ASR topic graph (about 0.2 s). Results are combined by weighted reciprocal rank
(`graph.fusion`): a frame whose time falls inside a matched transcript topic of the same video
gains the topic's rank term, and a topic keyframe with no conventional frame nearby is added on
its own. For count, colour, clothing, or spatial queries the object graph scores the
conventional candidates plus object-index candidates by the satisfied share of constraints.
Without graph evidence the conventional ranking is returned unchanged. Ordered `>>` queries
use `POST /v1/trake/search` and bypass graph fusion.

`evidence.unavailable_channels` lists the retrieval channels that failed for this search,
for example `visual` when the vector store is down. An empty list means every provisioned
channel answered. When results are empty and a channel failed, the grid says the index is
unavailable instead of showing an empty result; partial results add a short notice.

**Recent searches** reopens up to eight successful result lists in this tab.
It restores the query, phrase marks, filters and ranking. The saved time
marks an earlier snapshot. Images may load again. Press **Search** to query
the current index. **Clear recent list** clears the menu, leaving the current
results and separate comparison controls in place. Practice clears and disables
the menu. Reloading the page loses these snapshots.

### Early frames

For a VBS **Scene** query, leave **Show early frames** checked to preview
visual candidates while the other collections, text channels and final
ranking finish. A group contains up to six distinct videos from a collection.
Groups appear as reads finish. Their order has no global rank meaning.
Fast searches can finish before the 100 ms preview delay expires.

Click an early frame to keep it in view. **Back to previews** returns to
the other groups. When the ranking finishes, **Open in details** appears
only if the same collection, video, frame, ordinal and time are in the
final list. Otherwise **View results** dismisses the unranked image.
Only final results enter history and can be selected or submitted.
Practice, ordered queries, Similar frames, forced VI, translation overrides
and [marked phrases](#searching-text-attached-to-frames) skip early previews.

The browser uses one `POST /v1/search/progressive` for each eligible search.
The request body follows `/v1/search` without a reference frame. The response
is newline-delimited JSON with optional `preview` records and one terminal
`final` or `error` record. A broken stream is reported. Turn off the checkbox
and search again to use the regular JSON endpoint. Changing the scope or
restoring a turn discards late packets. An in-flight server read may still finish.

VBS KIS uses existing indexed coordinates even when raw refinement is
requested. Check the event's permitted frame manifest separately. MVK1
uses supplied selected frames plus a local fallback for one video. The
current V3C import uses shot metadata and locally prepared images. MVK2
and LHE use previously sampled images. Offline interval tools remain
separate from competition retrieval.

### Searching text attached to frames

Use **Describe the moment** for both the scene and text clues in a VBS session.
Type double quotes for on-screen text (OCR), single quotes for speech (ASR)
and square brackets for captions. Press **Tab** to add more clues in
**Narrow it down**. Use the eraser (**Remove marks**) beside
**Describe the moment** to keep the wording for a regular scene query.
Press **Ctrl + Enter** to search.

| Example | What the browser searches |
|---|---|
| `a presenter in a dark suit` | Ordinary scene search in the selected collections. |
| `"Practice Exam"` | Those words on screen, within the processed V3C frames. |
| `'open mic night'` | A single indexed V3C speech segment. The card shows the nearest available frame to its midpoint, up to one second outside the segment. |
| `a presenter "Practice Exam" 'testing mode'` | The frame must show the title while that phrase is spoken in the same video. The description ranks matching frames by visual similarity. |
| `dark ocean [whale shark]` | Captions containing those two words in order, ranked by the visual description. |
| `[silver instrument]` | A phrase in a visual description. Select LHE to restrict results to that collection. |
| `"Guatemala" 'My name is' [a woman looking at the camera]` | V3C frames with both the OCR and caption phrases, within the matching speech interval. |

For ordinary automatic VBS scene searches with 50 results and the default
diversity settings, the final pass keeps ranks 1–20 and each video's slots.
It can replace at most two later V3C images with other moments from those
same videos, at least eight seconds from the selected images. It reconsiders
strong matches excluded by the early video limit. For descriptions of someone
discussing a subject, it can also use a saved shot overlapping relevant speech
near a visual match. It skips this speech lookup during second-stage verification.
Set `retrieval.interactive.v3c_scene_tail` to `false` and reload the runtime
to disable the pass. Marked phrase searches use their own matching rules.

The experimental `retrieval.interactive.v3c_moment_recovery` option is off by
default and requires `v3c_scene_tail`. It shares the two replacements below
rank 20. A video with five selected frames can qualify for speech lookup with
one early match. A pair less than three seconds apart can give up its later
slot for a distant visual match in the same video. If a swap remains, a video
with at least four slots can yield one to a previously absent V3C video with
three nearby visual matches from distinct shots. The new swaps are disabled
for color or negation checks and when required verification degrades. Spatial
queries can promote only anchors processed by the spatial pass. Changing its
depth affects latency and may exhaust the verification budget.

Choose **All collections** or a compatible collection. After searching, select
the ⓘ button (**Search coverage**) beside the result count to see the text
sources, frame counts and any index limits. Select it again to collapse them.
OCR covers only frames already processed. Speech covers ready V3C videos.
Caption searches cover the selected V3C, MVK1, MVK2 and LHE indexes. Adding
OCR or ASR limits the intersection to V3C. Matches never cross collections.
Each index has its own count. These counts can overlap. Missing indexes are listed when other caption
sources are available. An unavailable required index produces an error.

MVK1 retains the supplied ClipCap text. **SigLIP2 templates** labels visual
suggestions selected from a fixed set of English sentences for the additional
MVK1 midpoint, MVK2, LHE and V3C. A frame always gets the closest sentence,
even if it is a poor match. Inspect the image to verify details. LHE descriptions
refer only to appearance. Try shorter phrases like `[coral reef]` or
`[title card]`. Use ordinary scene search for concepts outside the vocabulary.

- Marked phrases require consecutive English words or numbers, ignoring case
  and separating punctuation. Internal apostrophes in words like `don't`
  are preserved. Smart quotes work too. Escape literal marks with a backslash,
  e.g. `a sign reading \"EXIT\"`. Use up to four phrases, 12 distinct words
  and 512 characters per source across both fields.
- Separate phrases require all clues in the same OCR text, caption or speech
  segment, in any order. Try `'check' 'links'` if `'check links'` is too specific.
  The words outside the marks affect ranking. They do not impose a visual
  pass threshold. Select a result to see the text and speech interval.
- Marked queries bypass translation, split, ordered `>>` sequences, graph fusion
  and early previews. Use English for the scene in this case. **Similar frames**
  starts a visual reference search without the phrase filters.

The browser parses both fields locally and sends a single `POST /v1/search/clues`.
For example, `{"scene":"a presenter","ocr":["Practice Exam"],"asr":["testing mode"]}`.
The optional fields `caption`, `batch_filters` and `top_k` (1–100, default 50)
follow the same collection and output limits. At least one phrase is required.
Speech alone checks up to 200 Meilisearch candidates per lookup against the
current SQLite transcript. With OCR the first 100 OCR candidates are checked
directly against any required caption on that frame. With captions alone,
sources take turns filling a shared window of 100 candidates. Speech filters
then check actual frame times in SQLite. A broad phrase can miss later matches.
Try adding a distinctive word inside the marks. The server checks frame identity,
readiness, ordinal and timestamp, plus the source digest for captions. Optional
visual ranking reads vectors once per participating collection and sorts all
matches by cosine. The search uses existing frames throughout.

The prior `POST /v1/search/frame-text` keyword API stays available for clients
using `source` (`ocr` or `caption`), `query`, optional `batch_filters` and `top_k`.
Its V3C OCR lookup requires all terms and its MVK1 ClipCap lookup allows
partial matches. Use `/v1/search/clues` for the additional caption indexes.

To prepare these optional local indexes, use a verified VBS database pair,
completed frame receipts, SQLite FTS5 and the original MVK1 metadata or V3C
keyframes. OCR also requires the Graph timeline and local RapidOCR weights
matching `checksums/rapidocr-reference.sha256`. Example commands from the root
follow. Replace the sample video IDs with completed V3C videos on your machine.

```powershell
$py = ".\.venv-runtime\Scripts\python.exe"
& $py scripts/build_v3c_ocr.py --videos 18457 17585 --max-frames 100
& $py scripts/build_v3c_ocr.py --videos 18457 17585 --max-frames 100 --write
& .\.venv\Scripts\python.exe scripts/build_mvk_captions.py --limit 3 --output outputs/mvk1-trial.sqlite3
& .\.venv\Scripts\python.exe scripts/build_mvk_captions.py --full
```

OCR checks the selection by default. With `--write` it appends completed
videos to `data/state/frame-text/v3c.sqlite3` and skips verified repeats.
Choose 1–16 distinct IDs per run, with a combined limit of 512 frames by
default and 4096 at most. The caption builder writes a **new** file. Keep
trial output separate. Its output drive needs more than 5 GiB free plus
the 300 MiB index budget. The full build requires the complete MVK1 inventory
and publishes `data/state/frame-text/mvk1.sqlite3`. Neither command updates
Qdrant, the main ingestion queue or the live ranking.

### Extending OCR and captions in batches

Both commands below default to a read-only plan. Use the local competition
environment, verified Graph timelines, active VBS database pair and local
model files. Captions use saved SigLIP2 frame vectors with matching Qdrant
receipts and the pinned text encoder. Each video commits separately. A rerun
skips completed videos. Keep the same data root and model version throughout.

```powershell
$py = ".\.venv-runtime\Scripts\python.exe"
& $py scripts/run_v3c_ocr_batches.py --max-batches 1
& $py scripts/build_frame_captions.py --dataset all --limit 2
```

Add `--write` to run the small trials. For full processing use each command
below once in a separate terminal, with enough memory for concurrent work.
Leave out `--follow-ingest` to stop after the current inventory.

```powershell
& $py scripts/run_v3c_ocr_batches.py --write --full --follow-ingest
& $py scripts/build_frame_captions.py --dataset all --write --full --follow-ingest
```

Optionally build the expanded V3C captions alongside the original. The first
command previews the work. The second writes a separate SQLite database.

```powershell
& $py scripts/build_frame_captions.py --dataset v3c --v3c-v2 --limit 2
& $py scripts/build_frame_captions.py --dataset v3c --v3c-v2 --write --full --follow-ingest
```

**SigLIP2 templates v2** selects from 248 sentences. Keep the original V3C
file. Searches continue using it until `frame-captions/vbs-v3c-v2.sqlite3`
covers every original video with the same source hash, frame digest and frame
count. Searches also use the original when the requested phrases cannot
occur together in any v2 sentence. A phrase in both vocabularies may match
different images after the switch. Verify the image before submitting.
The v2 worker has its own lock and pause marker. Its progress file is
`data/state/frame-text/captions-v2/v3c.json`.

- OCR mixes short and long videos. Each batch has at most four videos and
  192 frames, except that a single longer video may contain up to 4,096 frames.
  Use `--first 15066 16104` to prioritize specific ready IDs. Review any
  oversized or failed items in `data/state/frame-text/v3c-ocr/status.json`.
  With spare CPU capacity, pass `--ocr-threads 2` to use two threads within
  each ONNX operation. The default is one. Both modes process one frame at
  a time and commit only complete videos. After an interruption the worker
  reads the unfinished video again. Use `--first` to bring it forward.
- Captions use one SQLite file per collection in `frame-captions/` next to the
  active VBS artifact database. The separate MVK1 ClipCap file stays unchanged.
  `--dataset all` first tries two eligible videos per collection, then drains
  MVK1, LHE, MVK2 and V3C. Individual collections also accept `--dataset v3c`,
  `mvk1`, `mvk2` or `lhe`. MVK1 only fills the single missing midpoint.
  When a reader delays a video commit, the caption worker reports
  `waiting_reader` and retries a rolled-back `SQLITE_BUSY` write up to six
  times. It verifies the source receipt before retrying. Persistent errors
  stop the run. Avoid full database integrity scans during active writes.
- Following ingest requires `--write --full` and, for captions, `all` or `v3c`.
  After the initial run the worker checks for new verified V3C batches every
  15 seconds. It exits when caught up with a stopped producer or after 30
  minutes without a fresh status while caught up. It starts no services.
- Under `data/state/frame-text/`, inspect `v3c-ocr/status.json` and
  `captions/<dataset>.json`. Use `coverage` for cumulative counts in that file.
  Pass counters reset on each snapshot. Each worker holds its own lock.
  To pause, create an empty file named `pause` in the corresponding worker
  directory. Allow the current video to finish. A memory wait can end early
  and leave the unfinished video for the next run. Move your marker aside and
  rerun the same command to resume.
- Both workers wait on low Windows commit headroom and stop at disk reserves.
  Keep more than 5 GiB free on the project drive. On the data drive, OCR
  requires more than 28 GiB and both caption versions require more than
  28.1 GiB. Check stopped or incomplete runs before resuming.

#### Reading V3C text on a Colab GPU

V3C has one keyframe per shot, and about a fifth of them hold text. The commands below
choose likely text frames from the stored SigLIP2 vectors, pack them for Colab and
import the results. Packing only writes local files. You upload them yourself, so check
that your V3C data agreement allows it, and keep the ZIP and results private.

```powershell
& $py scripts/v3c_ocr_package.py fit
& $py scripts/v3c_ocr_package.py pilot outputs/colab-v3c-ocr/v3c-ocr-pilot.zip
```

1. Upload the ZIP to `MyDrive/aic2026-ocr/` and open
   `notebooks/aic2026_colab_v3c_ocr.ipynb` in Colab with a GPU runtime. Set `PACKAGES` to
   the pilot's name and run all cells.
   After a disconnect, run them again to continue from the last finished part.
2. Download `v3c-ocr-pilot-results.zip`, extract it to its own folder and compare it.

```powershell
& $py scripts/v3c_ocr_package.py report outputs/colab-v3c-ocr/v3c-ocr-pilot.zip outputs/colab-v3c-ocr/v3c-ocr-pilot-results
```

`compare` sets the Colab text against the local OCR. `random` holds V3C1 frames
picked at random, without the filter. Its `text_kept` is the share of text frames the filter would keep.
The pilot of 22/12/2026 read 26 images per second on a T4. 97% of its texts matched the
local OCR exactly, and the filter kept 94% of V3C1 text frames while reading 36%.

Then pack shards of about 40,000 images. `--all` packs every frame that has not been read.
Without it, only likely text frames are packed. Upload finished ZIPs on the Google Drive page, because
the Claude connectors only accept small files. One notebook run reads every waiting ZIP and then ends the
runtime. Import each result. To avoid reading frames twice, first pause the local OCR worker with
a file named `pause` in `data/state/frame-text/v3c-ocr`.

```powershell
& $py scripts/v3c_ocr_package.py pack outputs/colab-v3c-ocr/full --all --max-shards 1
& $py scripts/v3c_ocr_package.py import outputs/colab-v3c-ocr/full/v3c-ocr-000.zip <results folder> --write
```

The driver below does all of this without a browser or Google Drive. It starts a high-RAM T4 (about 110 images
per second, 2.2 compute units per hour), uploads each
ZIP straight to it, runs OCR, downloads and imports the text, then ends the runtime. It uses
Google's `google-colab-cli` 0.8.1. That version has no official Windows support, but these steps work.
Sign in once with `colab usage` in your own terminal. The sign-in also asks for Google Cloud
access. `colab logout` removes it from this computer.

```powershell
& .tools\uv\0.11.16\uv.exe venv --python 3.12 .tools\colab-cli
& .tools\uv\0.11.16\uv.exe pip install --python .tools\colab-cli\Scripts\python.exe google-colab-cli==0.8.1
& .tools\colab-cli\Scripts\colab.exe usage
& $py scripts/run_colab_ocr.py
```

Imported packages are skipped, so the same command continues after an interruption. Create an
empty file named `stop` in the package folder to end after the current package. If the driver was
killed, run `colab sessions` and `colab stop` to be sure no runtime is still charging units.

Imports go to `data/state/frame-text/v3c-filtered.sqlite3`. OCR search reads it beside
`v3c.sqlite3`. The importer rejects missing results, changed keyframes, another engine
and pilot packages. To undo it, close the web runtime and move that file aside. Without `--all`, frames the
filter left out have not been read, so an empty OCR search does not prove the text is absent.

After a reboot, run `& $py scripts/check_vbs_workers.py` with the competition
runtime. This read-only check compares the last recorded PID, start time and
script name with the OS process. A checkpoint can still say `running` after
the process exits. A process marked `matched` can also be waiting for memory
or new work. Check two snapshots for progress. Each caption row describes
the last pass for that collection and may refer to the same process. Counts
from `previous_run` are pending verification. If the PID cannot be inspected,
check the process list before relaunching. Restore Qdrant and Meilisearch
first, then resume the missing workers with the same database pair.

For an offline caption audit, `scripts/evaluate_caption_confidence.py --help`
describes the reviewed frames and text embeddings it expects. Use disjoint
videos for calibration and evaluation. Compare retained and rejected counts
as well as accuracy on retained frames. The audit leaves the live index intact.

### VBS KIS performance controls

VBS channel availability reads one matching Qdrant ID with the same filters
and no payload or vectors. Explicit inventory checks still count exactly.
Frame resolution probes the canonical SQLite index in groups of at most
100 identities. Check the timing dialog to distinguish search, SQLite and
image loading on your machine.

The VBS search path uses Qdrant for vector candidates and SQLite to resolve their
canonical frames. The API keeps a read-only SQLite connection per search thread.
Short lookups close their cursors between requests so later reads can see committed
changes. The 64 MiB page cache and 256 MiB mapping limits apply per connection.
Allow for concurrent searches when budgeting memory.

For a competition session, request a pause using the four worker marker files and
wait for `scripts/check_vbs_workers.py` to confirm that the processes have exited.
Run `scripts/run_vbs_competition.ps1` without `-Start` for a dry preflight. Inspect
`competition_status` and `warnings`. Less than 3 GiB of available RAM, a running
worker or a collection still optimizing can distort results. An unavailable probe
also produces a warning. Existing blocking checks still apply. Wait for green
collections and KIS readiness in all four batches before timing queries.

Use a fixed JSONL panel with `query_id`, `query` and `batch_filters` on each line.
An optional sibling `targets.json` maps IDs to `batch_id`, `video_id` and either
`source_frame_idx` or inclusive `start_ms` and `end_ms`. Run on loopback with a
fresh output path for each configuration.

```powershell
.\.venv-runtime\Scripts\python.exe scripts/measure_search_latency.py --queries queries.jsonl --warmup 1 --repeat 3 --out baseline.json
.\.venv-runtime\Scripts\python.exe scripts/measure_search_latency.py --queries queries.jsonl --warmup 1 --repeat 3 --compare baseline.json --out candidate.json
```

The output includes elapsed HTTP time, individual Server-Timing metrics and the
top 50 frame identities. Stages can overlap. Check for incomplete results,
degraded channels and lost targets before comparing p95. Missing labels mean
target retention is unknown. Keep the corpus and query order fixed.

For an offline recall audit, collect the full merged visual top-k before
fusion in addition to the final KIS results. Use the same query vectors,
filters, search depth, text evidence and index generation throughout.
`BatchVectorStore.search(..., exact=True)` performs an exhaustive search
with quantization ignored in each selected collection. Use it for evaluation
as scanning the entire collection can increase disk traffic.

```powershell
.\.venv\Scripts\python.exe scripts/compare_kis_recall.py exact.jsonl baseline.jsonl candidate.jsonl
```

Each JSONL file contains one record per query with `query_id`, `snapshot`,
`request_hash`, optional `lexical_digest`, `targets`, `hits` and `searches`.
Use a stable digest of the request including collection scope. For each
visual call in order, save `vector_hash`, `filter_hash`, `limit` and the
complete list of `frames`. All frame lists use
`[batch_id, video_id, source_frame_idx]` triples. Expand time labels to the
eligible indexed frames. Preserve leading zeros in video IDs. Keep the
same final cutoff for each run. The tool reports mean overlap with exact
visual neighbors, final target hits, video hits, reciprocal rank, and which
queries gained or lost a target. The HTTP latency logs above contain only
final hits and cannot supply the intermediate visual rankings.

The optional `services.qdrant.vbs_search` keys are `rescore` (boolean),
`oversampling` (at least 1) and `hnsw_ef` (positive integer). Null uses the server
default. These controls apply to approximate visual search in VBS. Exact queries
and AIC collections retain their own settings. Restart the web runtime to apply
changes. On Qdrant 1.18.2, [scalar int8 defaults to no rescoring](https://github.com/qdrant/qdrant/blob/v1.18.2/lib/segment/src/vector_storage/quantized/quantized_vectors.rs#L260-L269).
Enabling it can change which frames reach the result list. The HNSW implementation
[bounds ef from below by the requested count](https://github.com/qdrant/qdrant/blob/v1.18.2/lib/segment/src/index/hnsw_index/graph_layers.rs#L552).
With a visual candidate depth of 300, an ef of 64 cannot force a 64-candidate search.
The default is `hnsw_ef: 600`. On 32 V3C queries it raised the overlap of the top 300 with
a deeper search from 78% to 96%, and the targets found in the top 300 from 26 to 28. Latency
stayed near 0.6 s at p95 while the index was being written. A value of 1200 reached
1.5 s at p95 in the same condition. Set the key to null to return to the server default.

Inspect placement first. The following read-only command targets the dedicated
local instance on port 6343.

```powershell
.\.venv-runtime\Scripts\python.exe scripts/tune_vbs_qdrant.py --hnsw-in-ram --dry-run
```

Omit `--dry-run` only after verifying backups, pausing all writers and reserving
space and time for segment rebuilds. Limit a trial with `--collections vbs-mvk1`.
Use `--hnsw-on-disk` to reverse placement. After an interruption inspect all
collections again. Verify each is green with the original point count and set
`services.qdrant.batch_storage."vbs-*".hnsw_on_disk` to match before resuming
ingest. For mixed placements use a matching per-batch override. The tool leaves
the YAML file unchanged. Restoring placement can rebuild the graph again.
Recheck the actual top 50 and known targets even if the point counts match.

On Windows the optional `%UserProfile%\.wslconfig` settings `[wsl2]` memory and
swap affect all distributions and Docker Desktop. Measure Qdrant RSS after warmup,
include Docker containers and leave headroom for the VM and Windows. Save existing
settings before changing them. Applying or reverting these limits interrupts all
WSL sessions. Recheck service health and repeat the same benchmark after restart.

VBS skips the diagnostic overfetch and grouped queries when candidate
rescue is in shadow mode. To measure them explicitly, set
`retrieval.candidate_rescue.vbs_shadow_reads` to `true` and reload the runtime.
Active rescue and AIC settings are independent of this switch.

For an optional pre-round read, run the following command after the dedicated
Qdrant service is ready. Only use it when its startup cost fits your budget.

```powershell
.\.venv\Scripts\python.exe scripts/warm_vbs_qdrant.py --batch vbs-v3c --budget-seconds 15
```

Repeat `--batch` to select several collections or omit it for all four.
This reads one point ID and requests up to 32 neighbors per collection
on `127.0.0.1:6343`. It returns no vectors or payloads. The time budget
accepts 2–30 seconds with a five-second timeout per request. The command
reports partial completion and stops on errors. It runs separately from
the launcher. One neighborhood cannot guarantee a fast first query.

For automatic visual queries on VBS collections, the SigLIP2 encoder reuses
recent text vectors in process memory. It keeps up to 64 entries and 8 MiB of
vector data per model by default. Cache keys hash the input text. Unloading
the model clears the cache. Searches sent to the server still query the current
indexes. In `config/settings.yaml`, set `models.visual.vbs_query_cache_entries`
to 0 to disable this cache. Keep `vbs_query_batch_size` at 1. Larger
batches are experimental because the numeric results can vary with batch shape.

With `models.visual.vbs_query_cuda_graph` enabled, automatic VBS visual searches
on CUDA can reuse a captured SigLIP2 text forward for up to two input shapes.
Warmup uses the same encoder path. The encoder compares the captured output
with regular inference on the first input and again after the tokens change.
A mismatch or unsupported capture disables replay until the model is reloaded.
CPU, larger query batches and non-VBS runtimes use regular inference. Set the
flag to `false` to disable capture, then restart the API.

Local VBS searches spanning multiple Qdrant collections use sequential reads by
default. Use process environment variables before launching the runtime.
Set `AIC_VBS_QDRANT_LIST=1` to test a fresh collection list per operation
or `AIC_VBS_QDRANT_WORKERS=2` to also overlap up to two reads per operation.
The latter takes precedence. Leave both unset to restore the default.
Compare end-to-end tail latency under your usual indexing load before using
either setting in competition.

Colour verification reuses decoded pixels within a request. A runtime launched
with V3C as its primary batch uses a cooperative 80 ms verification budget
(`retrieval.advanced_kis.v3c_verification_budget_ms`) to allow for CPU contention
among concurrent searches. Other primary batches retain 20 ms. If spatial or
colour verification runs out of time, the verifier returns the original
candidate order and scores. A pending disk read may finish after the deadline.

VBS Graph resolves canonical frames in bounded groups, checking each
timestamp and ordinal before accepting evidence. Within one frame the
object matcher reuses detections for repeated class sets. It evaluates box
overlap in bounded arrays for crowded classes and retains greedy suppression
in confidence order. It uses the same constraints, candidate limits and scores.

### Reading a rank change

*Graph evidence* counts frames with at least one speech or object match. A single frame may
have both. Choose **Inspect** to see an example in Details. The original position is
`conventional_rank` within the same request before fusion, including regular ASR text search.
`rank` is the final frame position. For example, *#6 → #2* moved up four places. The card
shows *↑4*. *Graph only* means the frame was outside the returned conventional candidates
(`conventional_rank: null`). A change in position alone gives no measure of correctness.
When a frame has no graph support, another frame moving up can still push it down.

The *speech* tag points to a matched transcript interval, including the configured time padding.
Use **Open on speech map** to find its exact topic, then **View frame** to inspect the highest
ranked frame supported by that excerpt. Parts marked *Context only* help with browsing.
Opening the map and filtering its links leave the results unchanged. The map appears only when
the response includes topic nodes. Object matches appear directly on the grid and in Details.
*Boxes match* describes predicted image-plane positions. Check the image for mistaken labels,
missed objects and unverified attributes. A match for one object can contribute even when
the requested relationship fails.

Stage 2 (*Narrow it down*) is searched together with stage 1 by conventional retrieval and
re-ranks the stage-1 topic subgraph. *Similar frames* adds visual feedback from the selected
frame. Every search is a turn: *Search turns* in the left column appears from the second turn,
and *Undo* / *First results* restore any of the last 20 turns at once without searching again.
A new first description starts a new set of turns.

On the 23 user-labelled queries in `outputs/evaluation/user-qrels-20260905-v1` (B1, correct =
same video within ±5 s of the anchor): train+validation (18) R@5 0.17 → 0.33, R@20 0.28 → 0.44,
MRR 0.07 → 0.15; locked test (5) R@5/R@20 unchanged at 0.20, MRR 0.20 → 0.10 (one query moved
from rank 1 into the top 5). The set is small; treat this as a diagnostic, not a benchmark.

Since 2026-10-27 conventional search averages the semantic views of a query
(`retrieval.semantic_views.fusion: mean_vector`). On the same 23 queries searched over B1+B2,
the deployed search moved from MRR 0.155 to 0.236 (R@1 0.09 → 0.17, R@20 0.30 → 0.35); on top
of the averaged views the graphs add about 0.02 MRR. Details and costs are in
[`../design/kis_finegrained_retrieval.md`](../design/kis_finegrained_retrieval.md).

## Reviewing scenes in one video

In **Details**, click **Before and after** thumbnails to step through adjacent keyframes.
The frame strip and speech excerpt appear independently as each response
arrives. Reopening the same frame shares in-flight reads. A failed read can
be retried by inspecting the frame again.
The strip stays at the same height in the panel when the selected frame changes. Click the
large picture to expand it. Use the arrow buttons or left and right keys to change frames.
**ASR** shows the transcript at that time. **Nearby ASR** gives the time of a nearby segment
when the current frame is silent. Missing transcripts and lookup errors have separate messages.

The enlarged viewer shows a preview immediately. With **Best available** on,
it requests a separate JPEG after the same frame stays selected for 300 ms.
If another frame is decoding, the server returns HTTP 429 and the preview remains visible.
The toolbar shows its actual pixel dimensions. Switch this off for the usual preview.
**Fit** shows the whole picture, **1:1** maps each image pixel to a CSS pixel and
**2×** doubles the fitted size. Drag or scroll to inspect an enlarged image.
Zoom cannot recover missing detail. If the larger image fails, the viewer labels
the fallback preview. A frame already stored at a small size can have the same
dimensions in both modes.

Both canonical image endpoints accept `?rendition=detail`. The server preserves
the batch and frame identity, honors the same input bounds and limits the long
edge to 3840 pixels without upscaling. The detail cache holds up to 16 items or
32 MiB. Result cards, model inputs and QA transfer keep using the usual path.

For a V3C shot saved as a 384-pixel WebP, an operator with the matching local
`small` MP4 can prepare verified larger frames. For example, with PyAV available,
use a dedicated trusted folder on a local disk and one writer at a time.

```powershell
$env:AIC_V3C_DETAIL_ROOT = Join-Path (Get-Location) "outputs/v3c-detail"
.\.venv-runtime\Scripts\python.exe scripts/prepare_v3c_detail.py `
  --video D:/media/17236.mp4 --manifest D:/media/keyframes/17236.json `
  --output $env:AIC_V3C_DETAIL_ROOT
```

Replace both input paths with your own. Each WebP must be in the video subfolder
beside the manifest. The command checks source PTS, milliseconds and a byte-for-byte
reproduction of each original WebP before saving lossless PNGs. It checks the first
32 entries by default. Use `--start-ordinal 163 --limit 1` to prepare only the
163rd shot of a long video, keeping its original identity. The folder limit is
128 images and 64 MiB. Existing images
are never overwritten or evicted. Run the launcher with this environment variable
set to the absolute path. Missing or mismatched files fall back to the canonical
image. Refresh bypassing the browser cache if the previous rendition is still
cached. With the variable unset, only the canonical image is used. No download
or model update is involved.

To enable the local video tools, set these variables before running the usual launcher.
Both switches default to off. A local `.env` can keep these choices across launches.

```powershell
$env:AIC_VIDEO_REVIEW = "1"
$env:AIC_VIDEO_SEARCH = "1"
```

Selecting a frame prepares a local **Video overview** below the nearby frames.
It shows available samples from the beginning, middle and end of the saved timeline,
plus up to three timestamped excerpts from different parts of the transcript.
These excerpts come from indexed speech and may contain transcription errors.
Videos without speech still show samples. The browser caches the last 24 video
overviews in memory and never sends these previews to Gemini.

1. Choose **Full video** for a paged timeline of saved keyframes in the selected batch and
   video. The original frame stays marked **Anchor**. Jump to `mm:ss.sss` or drag the slider.
   The browser reports the offset to the closest saved frame. Coverage depends on sampling.
   Use **‹** and **›** or the `<` and `>` keys to step through saved frames.
   The arrow keys on the slider step through time. Elsewhere they follow the active list.
   **▶** advances one saved frame about every 900 ms, plus page loading time.
   Pause with the same button. This slideshow works without an MP4 or audio.
2. In **Full video**, enter a question. **Find scenes** compares the text with
   local visual embeddings for this video. Under **Options**, add an alternate phrasing
   such as an English translation and choose a budget of 6, 10 or 16 images. The two
   rankings interleave starting with the original question. The timeline remains available
   when vectors are missing. Set only the first switch for browsing alone.
3. **Question rank** excludes the anchor. Scroll the grid to browse up to 50 results.
   **Evidence** includes the anchor and displays
   suggested scenes and nearby context in time order. Use **+ Evidence**, **Remove** and
   **Restore set** to revise the set. A new search replaces it. Inspect the images before
   drawing conclusions, especially when a person or action is only visible between samples.
   Click a picture to enlarge it. **Open in details** returns to the existing search results
   with that frame selected. Closing the video dialog discards the temporary evidence set.

The local API resolves the candidate inside an existing Visual Q&A session.
`GET /v1/qa/search/{search_id}/video/frames` returns a snapshot and the anchor page.
Use `offset` or `at_ms` with the same candidate and snapshot to navigate.
`POST …/video/evidence` ranks scenes locally. A changed snapshot requires reopening the dialog.

### Optional multi-image review

Cloud review is experimental. Keep `video_qa.allow_gemini` off unless the source is approved
for transfer. This option also requires the server-side Gemini key and exact
`[batch_id, video_id]` pairs in `video_qa.allowed_sources` in the local settings.
The one-frame chat policy does not authorize multi-image transfer.

**Review for Gemini** prepares a local preview of the model, question, selection and payload
size. Confirming sends 2–16 images including the anchor, their IDs and times, the anchor
marker and the question. ASR and the alternate phrasing stay local. The preview expires in
90 seconds. Changing the question or selection requires another preview. Each confirmation
can be used once. Requests are limited to 4 MiB after encoding, one in flight and a 15 s
provider deadline. Closing the dialog cannot recall a request. A timeout leaves delivery
uncertain and there is no automatic retry.

Check each claim against the linked images. The server validates identifiers and resolves
times. A valid ID alone cannot establish a claim. Partial and insufficient responses show
missing evidence and leave the answer empty. The review does not create a DRES submission.

## Assistant and Visual Q&A

Questions are typed in the AI chat. While a frame is selected the chat shows "Asking about
<video · time>" above the input and every message is a question about that frame (clear it with
× to search from the chat). Answers come from **Gemini** `generateContent` on that frame only
(single image, structured JSON, minimal thinking where the model supports it). The deployment
uses one model, `services.gemini_vlm.model`; optional `fallback_models` are tried in order, and a
model that returns HTTP 429 is skipped until the reset time Gemini reports. The free tier allows about 20 requests per model
per day, so enable billing on the key's Google project for competition use. `ip_family: ipv4`
avoids networks whose IPv6 route to Google is broken. Each call has a hard deadline. Answers took about 2–8 s in testing, dominated by
the Gemini call. Asking the single-frame chat to use Gemini sends that frame to Google.
Browsing frames and ranking local evidence do not call Gemini.

The local Qwen2.5-VL fallback is optional. `AIC_LOCAL_VLM=off` (process or `.env`) starts no
Ollama process and makes the runtime skip every Ollama probe, unload, and fallback call; on
Windows each call to a closed loopback port otherwise costs the 2 s connect timeout. The
launcher then accepts the Q&A readiness state "degraded" (no local fallback). The assistant's
`router: rules` answers each chat message instantly: search, question about the selected frame
(or the top result), or search help with entity suggestions.

Local GPU inference on the reference laptop failed with NVIDIA driver 546.18 (CUDA 12.3): the
CUDA runtimes bundled with Ollama 0.32 need a newer driver, and Vulkan found no device. CPU
inference took about 75 s for the first question per frame.

## DRES submission

The browser submits through FastAPI, which proxies the DRES client API v2, so the session never
reaches page scripts and cross-origin rules do not apply.

Two submission profiles are configured under `services.dres` (`profile: aic2026` by default, or
`profile: vbs2027` / `DRES_PROFILE=vbs2027` for Video Browser Showdown 2027):

- **`aic2026` (default)**: preserves the HCMC AI Challenge convention (`QA-{answer}-{video_id}-{time_ms}`
  normalised by `qa_answer_spec`, `TR-{video_id}-{frames}` for TRAKE, opt-in result logs).
- **`vbs2027`**: plain-text QA answers (`{"text": "<answer>"}`, no `QA-` prefix or `qa_answer_spec`
  normalisation), TRAKE disabled, AVS temporal point submissions (`start == end` in ms,
  sent one by one). Only a correct or pending shot locks its video for that task.
  A wrong or HTTP 412 reply blocks only the same collection, video and start time.
  Other shots in the video remain available. The profile uses per-dataset `services.dres.collections`
  (`v3c` / `mvk` / `lhe`, empty by default until confirmed by organisers), pre-submit
  `GET /api/v2/evaluation/{id}/state` gating with `timeLeft` exposed,
  server clock-skew alignment via `GET /api/v2/status/time`, and asynchronous result + query
  interaction logging (`POST /api/v2/log/result/{id}` and `POST /api/v2/log/query/{id}`) enabled
  by default.

Only known inactive task states block submission locally. Missing or unfamiliar
`taskStatus` values appear as `unknown`. If the state endpoint is forbidden or
the status is unknown, DRES decides whether to accept the submission. Query and
result logs share the events and timestamp captured when the search starts.
Editing the refinement while waiting affects the next search.

Multiple contestants sharing one API server can hold independent DRES accounts and sessions by
opening `http://127.0.0.1:8080/?contestant=<name>` (or passing `X-DRES-Contestant` / `contestant`
on `/v1/dres/*` calls).

1. Click **DRES**, enter the server address (for example `https://eventretrieval.one`) and either
   a username/password or a session ID already issued by the DRES web client. The address may
   be preset with `DRES_URL`; `DRES_USERNAME`/`DRES_PASSWORD` in `.env` are used when the form
   fields are empty. Passwords are not stored; each contestant session lives in API memory until
   *Disconnect* or a restart.
   Once connected, the bar above the results shows the evaluation, the current task, its
   state and the remaining time. It reads the task every 5 seconds and counts down between
   reads. It pauses in Practice and in a hidden tab. *DRES is not responding* means the last
   read failed. An expired session stops the reads until you reconnect.
2. The evaluation list comes from `GET /api/v2/client/evaluation/list`. Each AI Challenge query
   can be its own evaluation, so the evaluation is chosen again in every submit dialog.
   Refresh replaces a terminated or missing selection with the sole active evaluation.
   If several are active, choose one. Reconnecting as the same contestant and account
   on the same server with username and password retains task-specific AVS history
   in memory. If you paste a session ID, only that same ID can reuse its history.
   Explicit disconnect or an API restart clears it.
3. **Submit to DRES** (and **Submit AVS** under `vbs2027`) opens a confirmation with the frame,
   the evaluation, a one-line summary, and the exact `ApiClientSubmission` request body. Times and
   frame numbers are resolved on the server from the canonical frame record, never from browser
   values. The AVS preview keeps one frame per collection and video in the
   request. Confirm checks prior submissions for the current contestant,
   evaluation and task. Another request for a video already being sent in the
   same session and task is skipped. If task identity is unavailable, DRES
   handles duplicates after the in-flight request finishes.
   For Q&A, type the answer yourself: **Submit Q&A** in Details or **Q** on a focused frame.
   If Gemini has answered that frame, **Submit Q&A** in Details starts from its answer and you
   can edit it. An empty answer cannot be sent. Under `vbs2027` the request holds the text and
   nothing else: DRES reads an answer with a video and time as a KIS segment, and its text check
   marks that wrong. The AIC format embeds the video and time inside the text.
   Confirm freezes the answer and evaluation, refreshes a stale preview, and sends
   the matching request once. A failed preview stops the submission.
4. HTTP `200` requires JSON with boolean `status: true` and a recognized
   `submission` verdict. An empty page, HTML or malformed reply leaves the
   attempt unconfirmed. Check DRES before retrying. A bare HTTP `202` means
   `pending` for live judgement. Do not resubmit. A conflicting status or verdict
   leaves the attempt unconfirmed. An error in a batch takes precedence over a correct
   shot in its summary. A batch reports how many attempts DRES accepted and
   counts each outcome separately. An accepted answer can still be wrong.
   Inspect each attempted item in `submissions`, duplicates in `skipped_videos`
   and any remaining `unsent_videos` before retrying.
   Other responses include HTTP `412` (`filtered` duplicate or
   already solved — no penalty), HTTP `400` (`no_running_task`), and HTTP `401`
   (`relogin_required`). A timeout or a reply cut short is `unknown`: DRES may
   already have scored the answer, so the dialog stays open with Submit disabled.
   Check DRES before resending. Every attempt is appended to
   `logs/dres-submissions.jsonl`.

Request bodies (`POST /api/v2/submit/{evaluationId}?session=…`), each wrapped as
`{"answerSets": [{"answers": [<answer>]}]} ` with no extra fields:

| Task | `aic2026` (default) | `vbs2027` |
|---|---|---|
| KIS | `{"mediaItemName": "L21_V013", "start": 758933, "end": 758933}` | `{"mediaItemName": "00006", "start": 12340, "end": 12340}` (+ optional `mediaItemCollectionName`) |
| AVS | *(available; temporal point per video)* | `{"mediaItemName": "00006", "start": 12340, "end": 12340}` (1 request/video, `start == end`) |
| Q&A | `{"text": "QA-<answer>-<video>-<ms>"}` | `{"text": "<answer>"}` |
| TRAKE | `{"text": "TR-<video>-<frame_1>,...,<frame_n>"}` | *(disabled)* |

| Endpoint | Contract |
|---|---|
| `GET /v1/dres/state` | Profile, contestant slot, connection, evaluations, clock skew, logging flags |
| `POST /v1/dres/login` | `server_url` plus `username`/`password` or `session_id` (per `contestant`) |
| `POST /v1/dres/evaluation`, `/refresh`, `/logout`; `GET /v1/dres/task` | Per-contestant session management and current task + `time_left` |
| `GET /v1/dres/evaluation/state`, `GET /v1/dres/time` | Poll `ApiEvaluationState` (`taskStatus`, `timeLeft`) and refresh server clock skew |
| `POST /v1/dres/preview` | Exact `ApiClientSubmission` body (or de-duplicated AVS bodies) and summary; sends nothing |
| `POST /v1/dres/submit` | Sends answer(s) (gated on `RUNNING` in `vbs2027`) and returns classified status + verdict |
| `POST /v1/dres/log`, `POST /v1/dres/log/query` | Asynchronous `QueryResultLog` and `QueryEventLog` telemetry |

## Graph evidence and routing

Topic matches from multiple batches alternate by within-batch rank in request
order. The combined search waits up to `graph.topic_timeout_seconds` (0.25 by
default) after KIS finishes. `evidence.graph_fallback_reason` reports
`graph_timeout` when that wait expires or `graph_busy` when both background
slots are occupied. KIS results remain available. A timed-out lookup keeps
its slot until it exits. The graph endpoint also distinguishes a busy timeline
database from an incompatible artifact (`graph_artifact_incompatible`).

For the dedicated `POST /v1/graph/search` endpoint, `auto` routes event-order and narrated queries (sau đó, trước khi,
nói về, phóng viên, ...) to the **ASR topic graph**, and counts, colours, clothing, or spatial
relations (bên trái, bên cạnh, bao nhiêu, ...) to the **object graph**. Other descriptive
queries use the topic graph because detections cover a closed object vocabulary. If the chosen
graph does not exist for the requested batches, the existing one is used. Conventional retrieval
takes over only when no batch produces graph evidence; batches without a graph are listed in
`batch_statuses`.

The topic graph groups adjacent timed ASR segments into topics and embeds them with the
configured Vietnamese text encoder. It links topics by `NEXT`, semantic similarity and shared
names. Browsing follows the direction of `NEXT`. Scoring uses neighbours on both sides, so a
link alone cannot establish that two requested actions happen in order. The default first stage
uses 50 candidates and caps the neighbour bonus at 0.20. Stage 2 re-ranks within that subgraph.
Speech alone cannot establish what is visible.

For offline evaluation, `src/evaluation/vbs_temporal_graph.py` compares timestamp order,
directed, reversed and undirected adjacency against lexical speech matches on a fixed candidate
pool. It operates on one batch of timed utterances and canonical frame times. It runs separately
from the serving graph and does not provision artifacts or change live scores.

Object graph: organizer detections are frame-local nodes; image-plane predicates (left/right,
above/below, near, inside) are verified from boxes. Frames are ranked by the satisfied fraction
`S(f, q) = |C_sat| / (|V_q| + |E_q|)`. An undetected object is unobserved, not absent. There are
no frame captions, so colour, `wears`, `holds`, `behind`, `on`, and `in_front_of` are reported
as unverified constraints rather than proven.

| Endpoint | Contract |
|---|---|
| `POST /v1/assistant/route` | Intent, rewritten query and question, graph route, suggestions, `router: llm` or `rules` |
| `GET /v1/graph/status` | Topic/object manifest presence for active batches |
| `POST /v1/graph/search` | Stage 1 query with optional Stage 2 refinement; `auto`, `topic`, or `object`; evidence or an explicit fallback reason |
| `GET /v1/graph/topic/{batch}/{topic_id}/chain` | The `NEXT` chain around a topic (radius ≤ 10) |

Artifacts are loaded lazily from `data/graphs/<batch>/topic/` and `data/graphs/<batch>/object/`
(`graph.root`). Setting `graph.enabled` does not build them, and the browser never builds or
rebuilds them. With `graph.enabled: false`, conventional search skips object and topic evidence,
including graph warm-up. Object-only installations skip the topic encoder during prewarm.
Coverage is batch-specific. For example, importing MVK1 detections can provision an object
graph, while importing V3C Whisper segments into Meilisearch alone leaves topic search
unprovisioned. Check `GET /v1/graph/status` for the active batches and the `evidence` counts
in `POST /v1/search` for actual matches.

### Inspect and build a bounded graph sample

The graph builder defaults to read-only inspection of canonical ASR/frame coverage:

```powershell
.\.venv-runtime\Scripts\python.exe scripts/build_topic_graph.py --batch-id aic25-b1-reference --inspect
```

After checking the selected video has canonical transcripts and frames, an explicit sample
build creates derived artifacts under `data/graphs/samples/<video>/<batch>/`:

```powershell
.\.venv-runtime\Scripts\python.exe scripts/build_topic_graph.py --batch-id aic25-b1-reference --sample L21_V001 --kind topic
```

This requires the configured Vietnamese text embedding model already prepared locally. The
builder does not download it. It groups adjacent timed ASR segments without LLM summarization
and embeds them with that configured encoder. Sample output is outside the active graph path
and does not silently replace production search coverage.

`--kind object` reads organizer object detections and canonical ordinal/source-frame mappings;
`--objects` selects an archive explicitly. The builder supports B01 graph builds only at this
stage; B02 identity validation is pending. Existing graph directories are never overwritten.
Use a new `--output` for another build. `--full` is an explicit whole-batch operation and should
only be used when that preprocessing scope has been requested and its storage/runtime cost
reviewed. Generated artifacts remain outside Git.

## Verification before competition use

Run the normal offline checks first. After explicitly starting local services and preparing
data, exercise all three workflows in the browser, inspect returned canonical frames and
evidence, refine one search, browse neighboring frames, and download validated CSVs. Compare
those exports with the legacy console on the same batch and query.

Measure browser interaction time separately from cold and warm API search time. Verify a
missing graph artifact falls back transparently, an unavailable backend gives an actionable
error, and a failed QA call does not fabricate an answer. No instantaneous search or live-data
acceptance claim follows from offline/UI-only verification.
