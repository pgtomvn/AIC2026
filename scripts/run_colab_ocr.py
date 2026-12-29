"""Read packed V3C images on a Colab GPU without a browser, then import the text.

    python scripts/run_colab_ocr.py [FOLDER] [--limit N] [--gpu T4]

Uses Google's Colab CLI in .tools/colab-cli. Sign in once with `colab usage` first.
Packages come from `v3c_ocr_package.py pack`. The runtime always ends with the run.
Create a file named `stop` in FOLDER to end after the current package.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CLI = PROJECT_ROOT / ".tools" / "colab-cli" / "Scripts" / "colab.exe"
SESSION = "v3c-ocr"
RUNNER = Path(__file__).with_name("colab_v3c_ocr.py")
ATTEMPTS = 7  # The waits between them double, so half an hour without network is survived.
MISSES = 5
STALL = 900
LIMITS = {"new": 600, "upload": 1800, "exec": 700, "download": 600, "stop": 120}  # seconds
PART = 4 * 2**20
Colab = Callable[..., str]

SETUP = r'''
import re, subprocess, sys
info = subprocess.run(["nvidia-smi"], capture_output=True, text=True, check=True).stdout
cuda = int(re.search(r"CUDA Version:\s*(\d+)", info).group(1))
ort = "1.28.0" if cuda >= 13 else "1.23.2"
subprocess.run([sys.executable, "-m", "pip", "uninstall", "-q", "-y", "onnxruntime"], check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                f"onnxruntime-gpu[cuda,cudnn]=={ort}", "rapidocr==3.9.2"], check=True)
print("ready: onnxruntime-gpu", ort, flush=True)
'''

# OCR runs in its own process group and short cells ask about it. A lost connection to the
# kernel, which the CLI may never report, then costs one question and not the whole package.
START = r'''
import hashlib, subprocess, sys
from pathlib import Path
name, count, sha = NAME, COUNT, SHA
base = Path("/content")
package, results = base / f"{name}.zip", base / f"{name}-results"
log, code = base / f"{name}.log", base / f"{name}.exit"
if not package.exists():
    joined, digest = base / f"{name}.joined", hashlib.sha256()
    with joined.open("wb") as target:
        for i in range(count):
            data = (base / f"{name}.part{i:03d}").read_bytes()
            digest.update(data)
            target.write(data)
    if digest.hexdigest() != sha:
        raise ValueError("The uploaded package is damaged")
    joined.rename(package)
    for part in base.glob(f"{name}.part*"):
        part.unlink()
if not log.exists():
    (base / "run_ocr.py").write_text(SOURCE, encoding="utf-8")  # Packages may hold an older one.
    read = f'"{sys.executable}" /content/run_ocr.py {package} {results} >> {log} 2>&1'
    # Finished parts stay on this runtime, so a second try only reads the rest.
    command = f'for i in 1 2 3; do {read}; r=$?; [ $r = 0 ] && break; done; echo $r > {code}'
    log.touch()
    subprocess.Popen(["bash", "-c", command], start_new_session=True)
'''

POLL = r'''
import shutil
from pathlib import Path
name, seen = NAME, SEEN
base = Path("/content")
code = base / f"{name}.exit"
ended = code.read_text().strip() if code.exists() else ""
lines = (base / f"{name}.log").read_text(errors="replace").splitlines()
for line in lines[seen:]:
    if "onnxruntime:Default" not in line:
        print(line)
if ended == "0":
    shutil.make_archive(str(base / f"{name}-results"), "zip", base / f"{name}-results")
print("@@STATE", ended or "running", len(lines))
'''


def _waiting(folder: Path) -> list[Path]:
    return [p for p in sorted(folder.glob("v3c-ocr-[0-9]*.zip"))
            if not p.stem.endswith("-results") and not (folder / f"{p.stem}.imported").exists()]


def _packing(folder: Path) -> bool:
    """A package that grew in the last ten minutes will be ready soon."""
    now = time.time()
    return any(now - p.stat().st_mtime < 600 for p in folder.glob("v3c-ocr-*.partial"))


def _read(package: Path, result: Path, colab: Colab, part_size: int, pause: float) -> None:
    """Upload one package in parts, read it and fetch its results."""
    with package.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    count, then = -(-package.stat().st_size // part_size), time.perf_counter()
    colab("upload", str(package), f"content/{package.stem}", str(part_size))
    seconds = time.perf_counter() - then
    print(f"{package.name}: uploaded in {seconds:.0f} s", flush=True)
    start = (START.replace("NAME", repr(package.stem), 1).replace("COUNT", str(count), 1)
             .replace("SHA", repr(digest), 1)
             .replace("SOURCE", repr(RUNNER.read_text(encoding="utf-8")), 1))
    _retry(colab, "exec", "-s", SESSION, code=start, pause=pause)
    seen, moved = 0, time.monotonic()
    while True:
        poll = POLL.replace("NAME", repr(package.stem), 1).replace("SEEN", str(seen), 1)
        output = _retry(colab, "exec", "-s", SESSION, code=poll, pause=pause)
        _, state, lines = next(x for x in output.splitlines() if x.startswith("@@STATE")).split()
        if state == "0":
            break
        if state != "running":
            raise RuntimeError(f"OCR of {package.name} ended with code {state}")
        if int(lines) > seen:
            seen, moved = int(lines), time.monotonic()
        elif time.monotonic() - moved > STALL:
            raise RuntimeError(f"OCR of {package.name} made no progress for {STALL} s")
        time.sleep(pause)
    partial = result.with_suffix(".download")
    _retry(colab, "download", "-s", SESSION, f"content/{result.name}", str(partial), pause=pause)
    partial.replace(result)


def _retry(colab: Colab, *args: str, code: str | None = None, pause: float) -> str:
    """Repeat a command that is safe to repeat. The runtime counts as lost after MISSES tries."""
    for miss in range(1, MISSES + 1):
        try:
            return colab(*args, code=code)
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
            print(f"{args[0]}: no answer {miss} ({type(error).__name__})", flush=True)
            if miss == MISSES:
                raise
            time.sleep(pause)
    raise AssertionError


def run(
    folder: Path, colab: Colab, finish: Callable[[Path, Path], None],
    *, gpu: str = "T4", limit: int | None = None, part_size: int = PART, pause: float = 30,
) -> int:
    """Read and import waiting packages. Results already here are imported without a GPU."""
    active, number = False, 0
    try:
        while limit is None or number < limit:
            if (folder / "stop").exists():
                break
            waiting = _waiting(folder)
            if not waiting:
                if not _packing(folder):
                    break
                time.sleep(pause)
                continue
            package = waiting[0]
            result = folder / f"{package.stem}-results.zip"
            for attempt in range(1, ATTEMPTS + 1):
                if result.exists():
                    break
                try:
                    if not active:
                        active = True  # Even a failed start may leave a runtime behind.
                        # High RAM also brings 8 CPUs instead of 2: 111 images/s against about 40.
                        colab("new", "-s", SESSION, "--gpu", gpu, "--high-mem")
                        colab("exec", "-s", SESSION, "--timeout", "600", code=SETUP)
                    _read(package, result, colab, part_size, pause)
                except (subprocess.SubprocessError, OSError, RuntimeError) as error:
                    print(f"{package.name}: attempt {attempt} failed ({type(error).__name__})", flush=True)
                    _stop(colab)
                    active = False
                    if attempt == ATTEMPTS:
                        raise
                    time.sleep(pause * 2 ** (attempt - 1))
            finish(package, result)
            (folder / f"{package.stem}.imported").touch()
            number += 1
    finally:
        if active:
            _stop(colab)
    return number


def _stop(colab: Colab) -> None:
    try:
        colab("stop", "-s", SESSION)
    except subprocess.SubprocessError:
        print("Could not end the runtime. Check `colab sessions`.", flush=True)


def mask(line: str) -> str:
    """Runtime tokens can appear in the URLs of CLI errors."""
    return re.sub(r"(token=)[^&\s)]+", r"\1***", line)


def call(command: list[str], code: str | None, *, timeout: float) -> str:
    """Run one command. After TIMEOUT, end it with its children: the CLI is a launcher."""
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, encoding="utf-8", errors="replace") as job:
        try:
            output, _ = job.communicate(code or "", timeout=timeout)
        except subprocess.TimeoutExpired:
            if sys.platform == "win32":
                subprocess.run(["taskkill", "/T", "/F", "/PID", str(job.pid)], capture_output=True, check=False)
            else:
                job.kill()
            raise
    for line in output.splitlines():
        if line.strip() and not line.startswith("@@STATE"):
            print(mask(line), flush=True)
    if job.returncode:
        raise subprocess.CalledProcessError(job.returncode, command[0])
    return output


def _colab(*args: str, code: str | None = None) -> str:
    # Both scripts try IPv4 first: some networks offer IPv6 that never answers.
    script, rest = ("colab_upload.py", (SESSION, *args[1:])) if args[0] == "upload" else ("colab_ipv4.py", args)
    command = [str(CLI.with_name("python.exe")), str(Path(__file__).with_name(script)), *rest]
    # Short cells answer in seconds. Only the setup cell names a longer limit itself.
    limit = 120 if args[0] == "exec" and "--timeout" not in args else LIMITS[args[0]]
    return call(command, code, timeout=limit)


def _import(package: Path, result: Path) -> None:
    """Import with the runtime that owns the local databases."""
    import zipfile

    target = result.with_suffix("")
    with zipfile.ZipFile(result) as archive:
        archive.extractall(target)
    done = subprocess.run(
        [sys.executable, "-B", str(PROJECT_ROOT / "scripts" / "v3c_ocr_package.py"),
         "import", str(package), str(target), "--write"],
        check=True, capture_output=True, text=True, encoding="utf-8")
    print(package.name, json.dumps(json.loads(done.stdout.strip().splitlines()[-1])), flush=True)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", type=Path, nargs="?", default=PROJECT_ROOT / "outputs" / "colab-v3c-ocr" / "full")
    parser.add_argument("--limit", type=int, help="end after this many packages")
    parser.add_argument("--gpu", default="T4")
    args = parser.parse_args(argv)
    if not CLI.is_file():
        raise SystemExit(f"Colab CLI not found: {CLI}")
    print("packages:", run(args.folder, _colab, _import, gpu=args.gpu, limit=args.limit), flush=True)


if __name__ == "__main__":
    main()
