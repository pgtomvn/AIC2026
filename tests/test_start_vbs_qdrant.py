"""Disk guards of the dedicated VBS Qdrant launcher (no WSL, registry or network)."""

from __future__ import annotations

import sys
from collections import namedtuple
from pathlib import Path

import pytest

from scripts import start_vbs_qdrant as launcher

# The launcher refuses to run elsewhere, and only WindowsPath parses drive letters.
pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="Windows drive letters")

Usage = namedtuple("Usage", "total used free")
GIB = 2**30


class Probed(Exception):
    """Raised by the fake WSL probe: every guard before it passed."""


@pytest.fixture
def staged(monkeypatch):
    monkeypatch.setattr(launcher.sys, "platform", "win32")
    monkeypatch.setattr(launcher, "load_config", lambda: {"services": {"qdrant": {}}})
    monkeypatch.setattr(
        launcher, "qdrant_for_batch", lambda base, batch: {"vbs_http_port": 6343, "api_key": "k"}
    )

    def probe(*args, **kwargs):
        raise Probed

    monkeypatch.setattr(launcher.subprocess, "check_output", probe)

    def place(disk: str, project: str, free: dict[str, float]) -> None:
        monkeypatch.setattr(launcher, "_storage_path", lambda: Path(disk))
        monkeypatch.setattr(launcher, "PROJECT_ROOT", Path(project))
        monkeypatch.setattr(
            launcher.shutil,
            "disk_usage",
            lambda path: Usage(0, 0, int(free[Path(path).drive.upper()] * GIB)),
        )

    return place


def test_separate_data_drive_still_needs_room_for_the_growing_disk(staged):
    staged("E:/qdrant-vbs", "D:/AIC2026", {"E:": 20, "D:": 40})
    with pytest.raises(RuntimeError, match="26 GiB"):
        launcher.start()
    staged("E:/qdrant-vbs", "D:/AIC2026", {"E:": 30, "D:": 40})
    with pytest.raises(Probed):
        launcher.start()


def test_disk_on_the_project_drive_uses_the_shared_project_reserve(staged):
    # The indexing worker stops before the project drive drops under its reserve.
    staged("D:/AIC2026-wsl/qdrant-vbs", "D:/AIC2026", {"D:": 12})
    with pytest.raises(Probed):
        launcher.start()
    staged("D:/AIC2026-wsl/qdrant-vbs", "D:/AIC2026", {"D:": launcher.PROJECT_RESERVE_GIB + 1})
    with pytest.raises(RuntimeError, match="GiB free"):
        launcher.start()


def test_system_drive_is_never_used(staged):
    staged("C:/qdrant-vbs", "D:/AIC2026", {"C:": 100, "D:": 40})
    with pytest.raises(RuntimeError, match="outside C:"):
        launcher.start()


@pytest.mark.parametrize(
    ("registered", "expected"),
    [
        ("\\\\?\\D:\\AIC2026-wsl\\qdrant-vbs", "D:\\AIC2026-wsl\\qdrant-vbs"),
        ("E:\\AIC2026\\qdrant-vbs", "E:\\AIC2026\\qdrant-vbs"),
    ],
)
def test_registered_base_path_drops_the_long_path_prefix(registered, expected):
    # `wsl --import-in-place` registers \\?\ paths; drive checks need the plain drive letter.
    plain = launcher._plain_path(registered)
    assert str(plain) == expected and plain.drive.upper() == expected[:2]
