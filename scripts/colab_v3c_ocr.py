"""Read the images of one OCR package on a GPU. Runs alone on Colab, without this repository.

    python run_ocr.py PACKAGE.zip RESULTS_DIR [--workers N] [--cpu] [--limit N]

Every finished part is one file. Run the same command again to continue after a disconnect.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import multiprocessing
import os
import tempfile
import time
import zipfile
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from queue import SimpleQueue
from typing import Any

FORMAT = "v3c-ocr-package-1"
SIDE = 384  # Same detector input as scripts/build_v3c_ocr.py.
FLOOR = 0.5  # The import applies the stricter local threshold.
Reader = Callable[[bytes], list[list]]


def load_manifest(archive: zipfile.ZipFile) -> tuple[dict, list[dict]]:
    """Return the header with its content ID, and one row per image."""
    raw = archive.read("manifest.json")
    data = json.loads(raw)
    if data.get("format") != FORMAT or not data.get("images"):
        raise ValueError("Not a V3C OCR package")
    rows = data.pop("images")
    return {**data, "id": hashlib.sha256(raw).hexdigest()}, rows


def _write(path: Path, text: str) -> None:
    part = path.with_suffix(".tmp")
    part.write_text(text, encoding="utf-8")
    os.replace(part, path)


def _many(archive: zipfile.ZipFile, rows: list[dict], readers: list[Reader]) -> list[dict]:
    """Keep each engine in one thread at a time. The ZIP is read by this thread only."""
    free: SimpleQueue = SimpleQueue()
    for reader in readers:
        free.put(reader)

    def read(row: dict, data: bytes) -> dict:
        if hashlib.sha256(data).hexdigest() != row["sha256"]:
            raise ValueError(f"Damaged image in the package: {row['name']}")
        reader = free.get()
        try:
            return {"name": row["name"], "lines": reader(data)}
        except Exception as error:  # One unreadable image must not end a long run.
            return {"name": row["name"], "error": f"{type(error).__name__}: {str(error)[-300:]}"}
        finally:
            free.put(reader)

    with ThreadPoolExecutor(len(readers)) as pool:
        jobs = [pool.submit(read, row, archive.read("images/" + row["name"])) for row in rows]
        output = [job.result() for job in jobs]
    # GPU errors can pass. Read those images again alone, after the worker has restarted.
    return [read(row, archive.read("images/" + row["name"])) if "error" in out else out
            for row, out in zip(rows, output, strict=True)]


def run(
    package: Path, results: Path, readers: list[Reader], engine: dict[str, Any],
    *, part_size: int = 1000, limit: int | None = None,
) -> dict[str, Any]:
    """Process missing parts only. A part is published after all its images are done."""
    results.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(package) as archive:
        head, rows = load_manifest(archive)
        meta = {"package": head["id"], "engine": engine, "part_size": part_size, "images": len(rows)}
        path = results / "engine.json"
        if path.exists():
            if json.loads(path.read_text(encoding="utf-8")) != meta:
                raise ValueError("RESULTS_DIR belongs to another package or engine. Use a new folder.")
        else:
            _write(path, json.dumps(meta, indent=1))
        speeds = []
        for start in range(0, min(len(rows), limit or len(rows)), part_size):
            target = results / f"part-{start // part_size:05d}.jsonl"
            if target.exists():
                continue
            chunk = rows[start : start + part_size]
            then = time.perf_counter()
            output = _many(archive, chunk, readers)
            bad = [row["error"] for row in output if "error" in row]
            if len(bad) > max(1, len(chunk) // 100):
                raise RuntimeError(f"{len(bad)} of {len(chunk)} images failed. First: {bad[0]}")
            seconds = time.perf_counter() - then
            _write(target, "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in output))
            speeds.append(len(chunk) / seconds)
            print(f"{start + len(chunk):,}/{len(rows):,} images, {speeds[-1]:.1f} images/s", flush=True)
    return {"parts": len(speeds), "images_per_second": round(speeds[-1], 1) if speeds else None}


def engine(models: Path, *, cpu: bool) -> tuple[Reader, dict[str, Any]]:
    """Load the packaged ONNX models. Refuse a silent fallback from GPU to CPU."""
    from importlib.metadata import version

    import cv2
    import numpy as np
    import onnxruntime

    if not cpu:
        onnxruntime.preload_dlls(directory="")
    from PIL import Image
    from rapidocr import EngineType, RapidOCR

    cv2.setNumThreads(1)
    names = {k: next(models.glob(f"*{k}*")) for k in ("det", "cls", "rec", "dict")}
    params = {
        "Global.log_level": "error",
        "Global.use_cls": False,
        "Det.limit_side_len": SIDE,
        "Det.limit_type": "min",
        "Rec.rec_keys_path": str(names["dict"]),
        "EngineConfig.onnxruntime.intra_op_num_threads": 1,
        "EngineConfig.onnxruntime.inter_op_num_threads": 1,
        "EngineConfig.onnxruntime.use_cuda": not cpu,
        # Text lines have many widths. An exhaustive search would repeat for each one.
        "EngineConfig.onnxruntime.cuda_ep_cfg.cudnn_conv_algo_search": "HEURISTIC",
    }
    for stage in ("Det", "Cls", "Rec"):
        params[stage + ".model_path"] = str(names[stage.lower()])
        params[stage + ".engine_type"] = EngineType.ONNXRUNTIME
    ocr = RapidOCR(params=params)
    wanted = "CPUExecutionProvider" if cpu else "CUDAExecutionProvider"
    for part in (ocr.text_det, ocr.text_rec):
        active = part.session.session.get_providers()
        if active[0] != wanted:
            raise RuntimeError(f"Expected {wanted}, but the model runs on {active}")

    def read(data: bytes) -> list[list]:
        with Image.open(io.BytesIO(data)) as image:
            output = ocr(np.asarray(image.convert("RGB")))
        if output.txts is None or output.scores is None:
            return []
        return [[t, round(float(s), 4)] for t, s in zip(output.txts, output.scores, strict=True) if s >= FLOOR]

    return read, {
        "rapidocr": version("rapidocr"), "onnxruntime": onnxruntime.__version__,
        "provider": wanted, "side": SIDE,
        "models": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(names.values())},
    }


_reader: Reader | None = None
_info: dict[str, Any] = {}


def _load(load: Callable[..., tuple[Reader, dict]], args: tuple) -> None:
    global _reader, _info
    _reader, _info = load(*args)


def _get_info() -> dict[str, Any]:
    return _info


def _call(data: bytes) -> list[list]:
    try:
        return _reader(data)
    except Exception as error:  # Library errors cannot always travel between processes.
        raise RuntimeError(f"{type(error).__name__}: {str(error)[-250:]}") from None


class Worker:
    """One engine in its own process.

    On T4, cuDNN fails at random when several threads of one process run models
    (CUDNN_FE failure 11), and later images can keep failing. Separate processes do not.
    """

    def __init__(self, load: Callable[..., tuple[Reader, dict]], *args: Any) -> None:
        self._start = (load, args)
        self._open()

    def _open(self) -> None:
        self._pool = ProcessPoolExecutor(
            1, mp_context=multiprocessing.get_context("spawn"), initializer=_load, initargs=self._start)
        self.info = self._pool.submit(_get_info).result()

    def __call__(self, data: bytes) -> list[list]:
        try:
            return self._pool.submit(_call, data).result()
        except Exception:
            self.close()
            self._open()
            raise

    def close(self) -> None:
        self._pool.shutdown(cancel_futures=True)


def _gpu_engine(models: str, cpu: bool) -> tuple[Reader, dict[str, Any]]:
    return engine(Path(models), cpu=cpu)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path)
    parser.add_argument("results", type=Path)
    parser.add_argument("--workers", type=int, default=0, help="0 measures the best number first")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as folder:
        with zipfile.ZipFile(args.package) as archive:
            for name in archive.namelist():
                if name.startswith("models/"):
                    (Path(folder) / Path(name).name).write_bytes(archive.read(name))
            _, rows = load_manifest(archive)
            readers: list[Worker] = []
            best = 0.0
            try:
                # The CPU limits the speed, so add workers only while they help.
                for size in [args.workers] if args.workers else [1, 2, 3, 4, 6, 8]:
                    while len(readers) < size:
                        readers.append(Worker(_gpu_engine, folder, args.cpu))
                    if args.workers:
                        break
                    sample = rows[:240]
                    _many(archive, sample, readers)  # Warm up every engine first.
                    then = time.perf_counter()
                    _many(archive, sample, readers)
                    speed = len(sample) / (time.perf_counter() - then)
                    print(f"{size} workers: {speed:.1f} images/s", flush=True)
                    if speed < best * 1.05:
                        break
                    best, count = speed, size
                if not args.workers:
                    while len(readers) > count:
                        readers.pop().close()
                print(run(args.package, args.results, readers, readers[0].info, limit=args.limit))
            finally:
                for reader in readers:
                    reader.close()


if __name__ == "__main__":
    main()
