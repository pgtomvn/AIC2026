"""Convert a verified VISIONE MVK1 archive to a local, read-only detector cache."""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import math
import re
import sys
import tarfile
import tempfile
import zipfile
from pathlib import Path, PurePosixPath

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import PROJECT_ROOT

# Digests pin the two exact local input versions for which alignment was checked.
_DETECTIONS = "fd83b0907e8a9504aed1817bb0ce125d5900b00146a442b1ff5842d9b446698c"
_MSB = "1fe5e452e0c767b1b6e1fba8b745a6001b6f4d8ec2206ad055a536f90637a93e"


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _clock(path: Path) -> dict:
    clocks = {}
    with tarfile.open(path, "r|gz") as archive:
        for item in archive:
            if not item.isfile() or not item.name.endswith(".tsv"):
                continue
            video = PurePosixPath(item.name).stem
            if not re.fullmatch(r"[a-zA-Z0-9_-]{1,128}", video):
                raise ValueError("Unexpected MVK1 video ID")
            data = archive.extractfile(item).read().decode("utf-8-sig")
            for row in csv.DictReader(io.StringIO(data), delimiter="\t"):
                key = (video, int(row["id_visione"]))
                if key in clocks:
                    raise ValueError("Duplicate MSB ID")
                clocks[key] = (
                    int(row["id"]),
                    int(float(row["middleframe"])),
                    round(float(row["middletime"]) * 1000),
                )
    return clocks


def _objects(row: dict, frame: int, ms: int) -> dict:
    if row["detector"] != "frcnn-oiv4":
        raise ValueError("Unexpected detector")
    names, scores, boxes = [], [], []
    for label, score, box in zip(
        row["object_class_names"], row["object_scores"], row["object_boxes_yxyx"], strict=True
    ):
        if not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError("Invalid confidence")
        if score < 0.30:
            continue
        if (
            not isinstance(label, str)
            or not label.strip()
            or len(box) != 4
            or not 0 <= box[0] < box[2] <= 1
            or not 0 <= box[1] < box[3] <= 1
        ):
            raise ValueError("Invalid detector label or box")
        names.append(label)
        scores.append(score)
        boxes.append(box)
    return dict(
        detection_class_entities=names,
        detection_scores=scores,
        detection_boxes=boxes,
        source_frame_idx=frame,
        timestamp_ms=ms,
    )


def prepare(folder: Path, output: Path) -> dict:
    """Stream one release, preserving existing outputs and rejecting ambiguous mappings."""
    msb, data = folder / "msb.tar.gz", folder / "objects-frcnn-oiv4.tar.gz"
    target, receipt = output / "objects.zip", output / "receipt.json"
    if output.absolute() != output.resolve():
        raise ValueError("Choose a direct local folder")
    if target.exists() or receipt.exists():
        info = json.loads(receipt.read_bytes())
        if (
            info["source"] != _DETECTIONS
            or info["msb"] != _MSB
            or info["sha256"] != _digest(target)
        ):
            raise ValueError("Conflicting MVK1 cache")
        return info
    if _digest(msb) != _MSB or _digest(data) != _DETECTIONS:
        raise ValueError("Unrecognized MVK1 release")
    clocks = _clock(msb)
    out_ids = set()
    count = 0
    seen = set()
    unmatched = {}
    videos = set()
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output) as tmp:
        temp = Path(tmp) / "objects.zip"
        with (
            zipfile.ZipFile(temp, "x", compression=zipfile.ZIP_DEFLATED) as dest,
            tarfile.open(data, "r|gz") as archive,
        ):
            for member in archive:
                if not member.isfile() or not member.name.endswith(".jsonl.gz"):
                    continue
                video = PurePosixPath(member.name).parent.name
                with gzip.GzipFile(fileobj=archive.extractfile(member)) as stream:
                    for line in stream:
                        row = json.loads(line)
                        name, ordinal = row["_id"].rsplit("-", 1)
                        if name != video:
                            raise ValueError("Detector video mismatch")
                        key = (video, int(ordinal))
                        if key in seen:
                            raise ValueError(f"Duplicate detector key {key}")
                        seen.add(key)
                        if key not in clocks:
                            unmatched[video] = unmatched.get(video, 0) + 1
                            continue
                        idx, frame, ms = clocks.pop(key)
                        if (video, idx) in out_ids:
                            raise ValueError(f"Duplicate MVK1 frame {video}/{idx}")
                        out_ids.add((video, idx))
                        videos.add(video)
                        payload = _objects(row, frame, ms)
                        count += len(payload["detection_scores"])
                        dest.writestr(
                            f"objects/{video}/{idx:03d}.json",
                            json.dumps(payload, separators=(",", ":")),
                        )
        info = dict(
            source=_DETECTIONS,
            msb=_MSB,
            sha256=_digest(temp),
            videos=len(videos),
            frames=len(out_ids),
            detections=count,
            unmatched_msb=len(clocks),
            unmatched_sources=unmatched,
        )
        if not count or target.exists():
            raise ValueError("Empty or conflicting object cache")
        temp.rename(target)
        with receipt.open("x", encoding="utf8") as out:
            json.dump(info, out, indent=1)
        return info


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument(
        "--output", type=Path, default=PROJECT_ROOT / "data/graphs/vbs-mvk1/visione"
    )
    args = parser.parse_args()
    print(json.dumps(prepare(args.data_root / "mvk/visione_mvk1", args.output)))


if __name__ == "__main__":
    main()
