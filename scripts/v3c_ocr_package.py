"""Send only the V3C keyframes that probably show text to a GPU, then import the results.

Each V3C shot has one keyframe, and about a fifth of them hold text. A linear filter over the
stored SigLIP2 vectors chooses them. Run the steps in this order:

    fit                       train and calibrate the filter from the local OCR index
    pilot OUT.zip             2,000 images to compare engines and test the filter on V3C1
    report OUT.zip RESULTS    judge the pilot before a larger upload
    pack OUT_DIR              shards with every selected frame that has no OCR yet
    import OUT.zip RESULTS    append one finished shard (add --write)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
import time
import unicodedata
import zipfile
from collections.abc import Callable, Iterable, Iterator
from contextlib import closing
from itertools import chain
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import build_v3c_ocr as build
from scripts import colab_v3c_ocr as runner
from src import PROJECT_ROOT
from src.retrieval.v3c_ocr import DEFAULT_INDEX, INDEX_VERSION, extra_index, keywords

FILTER = DEFAULT_INDEX.with_name("v3c-ocr-filter.npz")
NOTEBOOK = PROJECT_ROOT / "notebooks/aic2026_colab_v3c_ocr.ipynb"
KEEP = 0.95  # Share of text frames the filter must keep on videos it was not fitted on.
SHARD = 40_000


class Item(NamedTuple):
    frame: build.Frame
    group: str
    score: float


def packages(folder: Path) -> list[Path]:
    """Image packages only. Result ZIPs in the same folder have no manifest."""
    return [p for p in sorted(folder.glob("v3c-ocr-*.zip")) if re.fullmatch(r"v3c-ocr-\d+", p.stem)]


def next_number(folder: Path) -> int:
    """A number no package has had, even one deleted after its import."""
    used = (re.match(r"v3c-ocr-(\d+)", p.name) for p in folder.glob("v3c-ocr-*"))
    return max((int(m[1]) for m in used if m), default=-1) + 1


# ---------- filter
def fit(x: np.ndarray, y: np.ndarray) -> dict[str, np.ndarray]:
    """Logistic regression on unit vectors, solved by plain gradient descent."""
    if len(x) != len(y) or not 0 < y.sum() < len(y):
        raise ValueError("The filter needs frames with and without text")
    mean, scale = x.mean(0), x.std(0) + 1e-6
    z = ((x - mean) / scale).astype(np.float32)
    y = y.astype(np.float32)  # Mixed precision would copy the whole matrix in every step.
    weights, bias = np.zeros(x.shape[1], np.float32), np.float32(0)
    for _ in range(400):
        error = 1 / (1 + np.exp(-(z @ weights + bias))) - y
        weights -= np.float32(0.5) * (error @ z / len(y) + np.float32(3e-3) * weights)
        bias -= np.float32(0.5) * error.mean()
    return {"weights": (weights / scale).astype(np.float32),
            "bias": np.float32(bias - (mean * weights / scale).sum())}


def score(model: dict[str, np.ndarray], x: np.ndarray) -> np.ndarray:
    return x @ model["weights"] + model["bias"]


def calibrate(scores: np.ndarray, y: np.ndarray, *, keep: float = KEEP) -> float:
    """Highest threshold that keeps the requested share of text frames."""
    return float(np.quantile(scores[y], 1 - keep, method="lower"))


# ---------- package
def shards(items: Iterable[Item], limit: int = SHARD) -> Iterator[list[Item]]:
    """Split between videos only, so each import commits complete videos."""
    batch: list[Item] = []
    video: list[Item] = []
    for item in chain(items, [None]):
        if video and (item is None or item.frame.video != video[0].frame.video):
            if batch and len(batch) + len(video) > limit:
                yield batch
                batch = []
            batch += video
            video = []
        if item is not None:
            video.append(item)
    if batch:
        yield batch


def write_package(
    path: Path, items: list[Item], root: Path, models: list[Path], *, kind: str, info: dict
) -> None:
    """Write one self-contained ZIP. Rows hold IDs and hashes, never local paths."""
    if path.exists():
        raise FileExistsError(path)
    part = path.with_suffix(".partial")
    rows = []
    with zipfile.ZipFile(part, "w", zipfile.ZIP_STORED) as archive:
        for item in items:
            f = item.frame
            data = build._read_frame(f, root)
            name = f"{f.video}_{f.source}.webp"
            archive.writestr("images/" + name, data)
            rows.append(dict(
                name=name, video=f.video, source=f.source, ordinal=f.ordinal, ms=f.ms,
                fingerprint=f.fingerprint, sha256=hashlib.sha256(data).hexdigest(),
                group=item.group, score=round(float(item.score), 4),
            ))
        for model in models:
            archive.write(model, "models/" + model.name)
        archive.write(Path(runner.__file__), "run_ocr.py")
        head = {"format": runner.FORMAT, "kind": kind, **info, "images": rows}
        archive.writestr("manifest.json", json.dumps(head))
    part.rename(path)


# ---------- results
def _text(lines: list[list]) -> tuple[str, float]:
    """Apply the acceptance rules of the local CPU worker."""
    kept = []
    for raw, confidence in lines:
        text = " ".join(unicodedata.normalize("NFC", str(raw)).split())
        if (build.CONFIDENCE <= confidence <= 1 and keywords(text)
                and sum(not c.isspace() for c in text) >= 2):
            kept.append((text, confidence))
    return " ".join(t for t, _ in kept), sum(c for _, c in kept) / max(1, len(kept))


def load_results(package: Path, results: Path) -> tuple[dict, dict, list[tuple[dict, dict]]]:
    """Match every manifest row with exactly one result from this package."""
    with zipfile.ZipFile(package) as archive:
        head, rows = runner.load_manifest(archive)
    meta = json.loads((results / "engine.json").read_text(encoding="utf-8"))
    if meta["package"] != head["id"]:
        raise ValueError("These results belong to another package")
    output = [json.loads(line) for part in sorted(results.glob("part-*.jsonl"))
              for line in part.read_text(encoding="utf-8").splitlines()]
    if [r["name"] for r in output] != [r["name"] for r in rows]:
        raise ValueError(f"The results are incomplete: {len(output)} of {len(rows)} images")
    return head, meta["engine"], list(zip(rows, output, strict=True))


def import_results(
    package: Path, results: Path, target: Path,
    lookup: Callable[[list[tuple[str, int]]], dict[tuple[str, int], build.Frame]],
    *, skip: set[str] = frozenset(),
) -> dict[str, int]:
    """Append whole videos to the separate filtered index. Repeating it adds nothing."""
    head, engine, pairs = load_results(package, results)
    if head["kind"] != "full":
        raise ValueError("A pilot holds random frames and cannot be imported")
    videos: dict[str, list] = {}
    for row, output in pairs:
        videos.setdefault(row["video"], []).append((row, output))
    name = hashlib.sha256(json.dumps(engine, sort_keys=True).encode()).hexdigest()
    total = dict(videos=0, frames=0, frames_with_text=0, skipped_videos=0, failed_images=0)
    with closing(build._index(target, f"{INDEX_VERSION}:colab:{name}")) as db:
        for video, group in videos.items():
            if video in skip:
                total["skipped_videos"] += 1
                continue
            keys = [(video, row["source"]) for row, _ in group]
            frames = lookup(keys)
            if any(frames.get(k) is None or (frames[k].fingerprint, frames[k].ordinal, frames[k].ms)
                   != (row["fingerprint"], row["ordinal"], row["ms"])
                   for k, (row, _) in zip(keys, group, strict=True)):
                raise ValueError(f"Keyframes of {video} changed after packing")
            digest = hashlib.sha256(json.dumps(group, sort_keys=True).encode()).hexdigest()
            done = db.execute("SELECT digest FROM videos WHERE video_id=?", (video,)).fetchone()
            if done:
                if done[0] != digest:
                    raise ValueError(f"{video} was already imported with other results")
                continue
            read = [(row, *_text(out["lines"])) for row, out in group if "lines" in out]
            total["failed_images"] += len(group) - len(read)
            if not read:
                continue
            found = sum(bool(text) for _, text, _ in read)
            with db:
                db.execute("INSERT INTO videos VALUES (?,?,?,?)", (video, digest, len(read), found))
                for row, text, confidence in read:
                    cursor = db.execute(
                        """INSERT INTO frames(video_id,source_frame_idx,keyframe_ordinal,
                                              timestamp_ms,text,confidence) VALUES (?,?,?,?,?,?)""",
                        (video, row["source"], row["ordinal"], row["ms"], text, confidence),
                    )
                    if text:
                        db.execute("INSERT INTO terms(rowid,words) VALUES (?,?)",
                                   (cursor.lastrowid, " ".join(keywords(text))))
            total["videos"] += 1
            total["frames"] += len(read)
            total["frames_with_text"] += found
    return total


def pilot_report(package: Path, results: Path, local: dict[tuple[str, int], str]) -> dict[str, Any]:
    """Compare with the CPU text, then test the filter on frames it did not choose."""
    head, engine, pairs = load_results(package, results)
    compare = dict(images=0, local_words=0, colab_words=0, shared_words=0)
    same, picked, found, kept, count = 0, 0, 0, 0, 0
    for row, output in pairs:
        text = _text(output.get("lines", []))[0]
        if row["group"] == "compare":
            before = local[row["video"], row["source"]]
            a, b = set(keywords(before)), set(keywords(text))
            compare["images"] += 1
            compare["local_words"] += len(a)
            compare["colab_words"] += len(b)
            compare["shared_words"] += len(a & b)
            same += before == text
        else:
            chosen = row["score"] >= head["threshold"]
            count += 1
            picked += chosen
            found += bool(text)
            kept += chosen and bool(text)
    compare["same_text_or_empty"] = round(same / max(1, compare["images"]), 3)
    return {
        "engine": {k: v for k, v in engine.items() if k != "models"}, "compare": compare,
        "random": {"images": count, "read_share": round(picked / max(1, count), 3),
                   "with_text": found, "text_kept": round(kept / max(1, found), 3)},
        "failed_images": sum("error" in output for _, output in pairs),
    }


# ---------- local data
class _Local:
    """Read-only access to the active databases, vectors and images."""

    def __init__(self) -> None:
        from qdrant_client import QdrantClient

        from src.indexing.vector_store import qdrant_for_batch
        from src.ingest.vbs_state import vbs_state_config
        from src.utils.io_helpers import load_config

        cfg = load_config()
        active = vbs_state_config(cfg, build.BATCH)
        if active is cfg:
            raise ValueError("An active VBS database pair is required")
        self.root = Path(active["data"]["vbs_data_root"]) / "v3c" / "keyframes"
        self.models = sorted(
            p for p in (PROJECT_ROOT / cfg["models"]["reference_provisioning"]["rapidocr"]["model_dir"]).iterdir()
            if p.suffix in {".onnx", ".txt"}
        )
        self.catalog, self.qdrant = Path(active["data"]["catalog_db"]), active["services"]["qdrant"]
        self.db = build._read(Path(active["data"]["artifact_db"]))
        self.ocr = build._read(DEFAULT_INDEX)
        service = qdrant_for_batch(cfg["services"]["qdrant"], build.BATCH)
        self.client = QdrantClient(url=service["url"], api_key=service["api_key"],
                                   grpc_port=service["grpc_port"], prefer_grpc=True, timeout=60)
        names = [c.name for c in self.client.get_collections().collections if build.BATCH in c.name]
        if len(names) != 1:
            raise ValueError(f"Expected one V3C collection, found {names}")
        self.collection = names[0]

    def frames(self, video: str) -> dict[tuple[str, int], build.Frame]:
        return {(r[0], r[1]): build.Frame(*r) for r in self.db.execute(
            """SELECT video_id,source_frame_idx,keyframe_ordinal,timestamp_ms,image_uri,record_fingerprint
               FROM canonical_frames WHERE batch_id=? AND video_id=? AND index_ready=1
               ORDER BY keyframe_ordinal""", (build.BATCH, video))}

    def lookup(self, keys: list[tuple[str, int]]) -> dict[tuple[str, int], build.Frame]:
        known = self.frames(keys[0][0])
        return {k: known[k] for k in keys if k in known}

    def videos(self) -> list[str]:
        """Only videos with complete ingest receipts. Others may still lack vectors."""
        from scripts.index_vbs_corpus import _completed
        from scripts.index_vectors import vector_receipt_prefix

        with closing(build._read(self.catalog)) as jobs:
            return sorted(_completed(jobs, "v3c", vector_receipt_prefix(self.qdrant, build.BATCH)))

    def done(self, *, both: bool = True) -> set[str]:
        ids = {v for (v,) in self.ocr.execute("SELECT video_id FROM videos")}
        extra = extra_index(DEFAULT_INDEX)
        if both and extra.is_file():
            with closing(build._read(extra)) as db:
                ids |= {v for (v,) in db.execute("SELECT video_id FROM videos")}
        return ids

    def vectors(self, videos: list[str]) -> dict[tuple[str, int], np.ndarray]:
        from qdrant_client import models

        found, offset = {}, None
        chosen = models.Filter(must=[models.FieldCondition(key="video_id", match=models.MatchAny(any=videos))])
        while True:
            points, offset = self.client.scroll(
                self.collection, scroll_filter=chosen, limit=1000, offset=offset,
                with_vectors=True, with_payload=["video_id", "source_frame_idx"])
            for p in points:
                v = p.vector if not isinstance(p.vector, dict) else next(iter(p.vector.values()))
                v = np.asarray(v, np.float32)
                found[p.payload["video_id"], p.payload["source_frame_idx"]] = v / np.linalg.norm(v)
            if offset is None:
                return found


def _saved_filter() -> tuple[dict, float]:
    with np.load(FILTER) as data:
        return {"weights": data["weights"], "bias": data["bias"]}, float(data["threshold"])


def _fit(local: _Local, seconds: float) -> dict:
    rng, start = random.Random(3), time.monotonic()
    ids = [v for (v,) in local.ocr.execute("SELECT video_id FROM videos WHERE frames<=400 ORDER BY 1")]
    rng.shuffle(ids)
    x, y, owner = [], [], []
    for i in range(0, len(ids), 8):
        if time.monotonic() - start > seconds:
            break
        for (video, source), vector in local.vectors(ids[i : i + 8]).items():
            row = local.ocr.execute("SELECT text FROM frames WHERE video_id=? AND source_frame_idx=?",
                                    (video, source)).fetchone()
            if row:
                x.append(vector)
                y.append(bool(row[0]))
                owner.append(video)
    x, y, owner = np.asarray(x), np.asarray(y), np.asarray(owner)
    names = sorted(set(owner))
    rng.shuffle(names)
    held = np.isin(owner, names[: len(names) * 2 // 5])
    model = fit(x[~held], y[~held])
    scores = score(model, x[held])
    threshold = calibrate(scores, y[held])
    np.savez(FILTER, **model, threshold=threshold)
    return {"videos": len(names), "frames": len(y), "held_out_frames": int(held.sum()),
            "threshold": round(threshold, 3), "read_share": round(float((scores >= threshold).mean()), 3),
            "text_kept": round(float((scores[y[held]] >= threshold).mean()), 3)}


def _pilot(local: _Local, size: int) -> list[Item]:
    """Half known text for engine agreement, half unread V3C1 frames for filter recall."""
    rng, (model, _) = random.Random(11), _saved_filter()
    done = local.done(both=False)
    known = rng.sample(sorted(done), min(100, len(done)))
    new = rng.sample([v for v in local.videos() if v <= "07475" and v not in done], 100)
    result = []
    for group, videos in (("compare", known), ("random", new)):
        pool = []
        for video in videos:
            frames = local.frames(video)
            if group == "compare":
                rows = local.ocr.execute("SELECT source_frame_idx,text FROM frames WHERE video_id=?", (video,)).fetchall()
                text = [frames[video, s] for s, t in rows if t and (video, s) in frames]
                blank = [frames[video, s] for s, t in rows if not t and (video, s) in frames]
                pool += rng.sample(text, min(12, len(text))) + rng.sample(blank, min(6, len(blank)))
            else:
                pool += rng.sample(list(frames.values()), min(16, len(frames)))
        chosen = sorted(rng.sample(pool, min(size // 2, len(pool))))
        vectors = local.vectors(sorted({f.video for f in chosen}))
        result += [Item(f, group, float(score(model, vectors[f.video, f.source]))) for f in chosen]
    return result


def _selected(local: _Local, videos: list[str], *, every: bool = False) -> Iterator[Item]:
    """Yield likely text frames, or every frame without reading any vectors."""
    if every:
        for video in videos:
            yield from (Item(frame, "all", 0.0) for frame in local.frames(video).values())
        return
    model, threshold = _saved_filter()
    for i in range(0, len(videos), 8):
        vectors = local.vectors(videos[i : i + 8])
        for video in videos[i : i + 8]:
            frames = local.frames(video)
            if any(k not in vectors for k in frames):
                raise ValueError(f"Missing vectors for {video}")
            for key, frame in frames.items():
                value = float(score(model, vectors[key]))
                if value >= threshold:
                    yield Item(frame, "text", value)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("fit").add_argument("--seconds", type=float, default=60)
    p = commands.add_parser("pilot")
    p.add_argument("package", type=Path)
    p.add_argument("--images", type=int, default=2000)
    p = commands.add_parser("pack")
    p.add_argument("folder", type=Path)
    p.add_argument("--max-shards", type=int, default=1)
    p.add_argument("--all", action="store_true", help="pack every frame instead of likely text frames")
    for name in ("report", "import"):
        p = commands.add_parser(name)
        p.add_argument("package", type=Path)
        p.add_argument("results", type=Path)
    p.add_argument("--write", action="store_true")
    args = parser.parse_args(argv)
    if args.command == "import" and not args.write:
        head, _, pairs = load_results(args.package, args.results)
        print(json.dumps({"write": False, "kind": head["kind"], "images": len(pairs)}))
        return
    local = _Local()
    if args.command == "fit":
        print(json.dumps(_fit(local, args.seconds)))
    elif args.command == "pilot":
        items = _pilot(local, args.images)
        write_package(args.package, items, local.root, local.models, kind="pilot",
                      info={"threshold": _saved_filter()[1]})
        print(json.dumps({"images": len(items), "mib": round(args.package.stat().st_size / 2**20, 1)}))
    elif args.command == "pack":
        args.folder.mkdir(parents=True, exist_ok=True)
        packed = set()
        for path in packages(args.folder):
            with zipfile.ZipFile(path) as archive:
                packed |= {row["video"] for row in runner.load_manifest(archive)[1]}
        done = local.done() | packed
        todo = [v for v in local.videos() if v not in done]
        number = next_number(args.folder)
        for i, items in enumerate(shards(_selected(local, todo, every=args.all))):
            if i == args.max_shards:
                break
            path = args.folder / f"v3c-ocr-{number + i:03d}.zip"
            write_package(path, items, local.root, local.models, kind="full",
                          info={"threshold": None if args.all else _saved_filter()[1]})
            print(json.dumps({"package": path.name, "images": len(items)}), flush=True)
    elif args.command == "report":
        with zipfile.ZipFile(args.package) as archive:
            rows = [r for r in runner.load_manifest(archive)[1] if r["group"] == "compare"]
        text = {}
        for r in rows:
            text[r["video"], r["source"]] = local.ocr.execute(
                "SELECT text FROM frames WHERE video_id=? AND source_frame_idx=?", (r["video"], r["source"])).fetchone()[0]
        print(json.dumps(pilot_report(args.package, args.results, text), indent=1))
    else:
        print(json.dumps(import_results(args.package, args.results, extra_index(DEFAULT_INDEX),
                                        local.lookup, skip=local.done(both=False))))


if __name__ == "__main__":
    main()
