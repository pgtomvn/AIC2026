"""Start the local VBS-only Qdrant on a dedicated WSL2 Linux disk."""

from __future__ import annotations

import argparse
import io
import shutil
import socket
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path

import requests
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if not __package__:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.vbs_disk import PROJECT_RESERVE_GIB
from src.indexing.vector_store import qdrant_for_batch
from src.utils.io_helpers import load_config

DISTRO = "AIC2026-VBS"
WSL_CONFIG = b"[automount]\nenabled=false\nmountFsTab=false\n[interop]\nenabled=false\nappendWindowsPath=false\n"


def install(target: Path) -> None:
    """Import an offline, empty Linux rootfs once. Never export a running instance."""
    target = target.resolve()
    if target.exists() or not target.parent.is_dir() or target.drive.casefold() == "c:":
        raise ValueError("Choose a new directory outside C: under an existing parent")
    scratch = PROJECT_ROOT / "data/cache/scratch"
    scratch.mkdir(parents=True, exist_ok=True)
    if (
        shutil.disk_usage(scratch).free < 11 * 2**30
        or shutil.disk_usage(target.parent).free < 27 * 2**30
    ):
        raise RuntimeError("Insufficient room for installation")
    image = yaml.safe_load((PROJECT_ROOT / "docker-compose.yml").read_text(encoding="utf-8"))[
        "services"
    ]["qdrant"]["image"]
    if not image.startswith("qdrant/qdrant:v1.18.2@sha256:"):
        raise RuntimeError("Expected a pinned Qdrant image")
    with tempfile.TemporaryDirectory(dir=scratch, prefix="vbs-rootfs-") as tmp:
        archive = Path(tmp) / "rootfs.tar"
        cid = subprocess.check_output(
            ["docker", "create", "--pull=never", "--network", "none", image], text=True
        ).strip()
        if len(cid) != 64 or not all(c in "0123456789abcdef" for c in cid):
            raise RuntimeError("Unexpected container ID")
        try:
            subprocess.run(["docker", "export", "--output", str(archive), cid], check=True)
        finally:
            subprocess.run(["docker", "rm", cid], check=True, stdout=subprocess.DEVNULL)
        with tarfile.open(archive, "a") as root:
            if "etc/wsl.conf" in root.getnames() or "qdrant/qdrant" not in root.getnames():
                raise RuntimeError("Unexpected Qdrant filesystem")
            info = tarfile.TarInfo("etc/wsl.conf")
            info.size = len(WSL_CONFIG)
            root.addfile(info, io.BytesIO(WSL_CONFIG))
        subprocess.run(
            ["wsl.exe", "--import", DISTRO, str(target), str(archive), "--version", "2"], check=True
        )
    print("Created", target / "ext4.vhdx")
    subprocess.run(
        [
            "wsl.exe",
            "-d",
            DISTRO,
            "--cd",
            "/qdrant",
            "-u",
            "root",
            "--exec",
            "/bin/sh",
            "-ec",
            'test "$(stat -f -c %T /qdrant)" = ext2/ext3; test ! -e /mnt/c/Windows; '
            "mkdir -p storage snapshots; touch .qdrant-initialized; "
            "chown nobody:nogroup storage snapshots .qdrant-initialized; "
            "chmod 700 storage snapshots; chmod 600 .qdrant-initialized; "
            "df -Th /qdrant; ./qdrant --version",
        ],
        check=True,
    )


def _plain_path(registered: str) -> Path:
    """Drop the Win32 long-path prefix that `wsl --import-in-place` stores."""
    return Path(registered[4:] if registered.startswith("\\\\?\\") else registered)


def _storage_path() -> Path:
    import winreg

    with winreg.OpenKey(
        winreg.HKEY_CURRENT_USER, r"Software\Microsoft\Windows\CurrentVersion\Lxss"
    ) as root:
        for index in range(winreg.QueryInfoKey(root)[0]):
            with winreg.OpenKey(root, winreg.EnumKey(root, index)) as distro:
                if winreg.QueryValueEx(distro, "DistributionName")[0] == DISTRO:
                    path = _plain_path(winreg.QueryValueEx(distro, "BasePath")[0]).resolve()
                    if (
                        winreg.QueryValueEx(distro, "Version")[0] == 2
                        and (path / "ext4.vhdx").is_file()
                    ):
                        return path
    raise RuntimeError(f"Cannot find the {DISTRO} disk. Check the drive or use --install-to once.")


def _listening(port: int) -> bool:
    with socket.socket() as probe:
        probe.settimeout(2)
        return probe.connect_ex(("127.0.0.1", port)) == 0


def _healthy(url: str, key: str) -> bool:
    with requests.Session() as session:
        session.trust_env = False
        try:
            res = session.get(url, timeout=3, allow_redirects=False)
            if res.status_code not in (401, 403):
                raise RuntimeError("Expected a protected VBS endpoint")
            res = session.get(url, headers={"api-key": key}, timeout=3, allow_redirects=False)
        except (requests.ConnectionError, requests.Timeout):
            return False
        if res.status_code != 200 or "collections" not in res.json().get("result", {}):
            raise RuntimeError("VBS Qdrant is not accepting the configured key")
        return True


def start(*, install_to: Path | None = None) -> None:
    """Reuse only the isolated local service. The API key travels through stdin."""
    base = load_config()["services"]["qdrant"]
    service = qdrant_for_batch(base, "vbs-v3c")
    port = service.get("vbs_http_port")
    if port is None:
        if install_to is not None:
            raise RuntimeError("Dedicated VBS storage is disabled in settings.yaml")
        print("Shared Qdrant configured. Skipped WSL startup.")
        return
    key = service.get("api_key")
    if not key or any(c in key for c in "\r\n\0"):
        raise RuntimeError("Set a single-line QDRANT_API_KEY before starting VBS Qdrant")
    if sys.platform != "win32":
        raise RuntimeError("This launcher requires Windows and WSL2")
    if install_to is not None:
        install(install_to)
    disk = _storage_path()
    if disk.drive.casefold() == "c:":
        raise RuntimeError("VBS requires a data drive outside C:")
    if disk.drive.casefold() == PROJECT_ROOT.drive.casefold():
        # On the project drive the indexing worker stops at the shared reserve, so the
        # expanding disk only needs a margin above it.
        if shutil.disk_usage(disk).free < (PROJECT_RESERVE_GIB + 2) * 2**30:
            raise RuntimeError(
                f"Keep at least {PROJECT_RESERVE_GIB + 2} GiB free for the VBS disk "
                "on the project drive"
            )
    elif shutil.disk_usage(disk).free < 26 * 2**30:
        raise RuntimeError("VBS requires a data drive outside C: with at least 26 GiB free")
    if shutil.disk_usage(PROJECT_ROOT).free < PROJECT_RESERVE_GIB * 2**30:
        raise RuntimeError(f"Keep at least {PROJECT_RESERVE_GIB} GiB free on the project drive")
    prefix = ["wsl.exe", "-d", DISTRO, "--cd", "/qdrant", "-u", "nobody", "--exec"]
    probe = subprocess.check_output(
        [
            *prefix,
            "/bin/sh",
            "-ec",
            'test "$(stat -f -c %T storage)" = ext2/ext3; test -w storage; test -w snapshots; '
            "test ! -e /mnt/c/Windows; for p in /proc/[0-9]*/exe; do "
            'if [ "$(readlink "$p")" = /qdrant/qdrant ]; then echo running; fi; done',
        ]
    )
    url = service["url"] + "/collections"
    if b"running" not in probe:
        if _listening(port) or _listening(port + 1):
            raise RuntimeError("VBS ports already occupied")
        log = PROJECT_ROOT / "logs/vbs_qdrant.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        command = (
            "IFS= read -r QDRANT__SERVICE__API_KEY; export QDRANT__SERVICE__API_KEY; "
            "export QDRANT__TELEMETRY_DISABLED=true QDRANT__SERVICE__HOST=127.0.0.1; "
            f"export QDRANT__SERVICE__HTTP_PORT={port} QDRANT__SERVICE__GRPC_PORT={port + 1}; "
            "export QDRANT__LOG_LEVEL=WARN; exec ./qdrant"
        )
        with log.open("ab") as stream:
            proc = subprocess.Popen(
                [*prefix, "/bin/sh", "-ec", command],
                stdin=subprocess.PIPE,
                stdout=stream,
                stderr=subprocess.STDOUT,
                creationflags=subprocess.CREATE_NO_WINDOW,
            )
            assert proc.stdin is not None
            with proc.stdin:
                proc.stdin.write((key + "\n").encode("utf-8"))
        for _ in range(90):
            if proc.poll() is not None:
                raise RuntimeError(f"Qdrant exited before readiness. See {log}")
            if _listening(port) and _listening(port + 1):
                break
            time.sleep(1)
    if not _healthy(url, key) or not _listening(port + 1):
        raise RuntimeError("VBS Qdrant is not ready on the configured ports")
    print(f"{DISTRO} on {disk} authenticated at {service['url']} (gRPC {port + 1})")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--install-to", type=Path, help="Import a new disk from the pinned local Docker image"
    )
    args = parser.parse_args()
    start(install_to=args.install_to)


if __name__ == "__main__":
    main()
