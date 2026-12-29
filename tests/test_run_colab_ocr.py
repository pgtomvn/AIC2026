"""The Colab driver, tested with a fake CLI. Nothing here uses the network."""

from __future__ import annotations

import socket
import subprocess
import sys
import time

import pytest

from scripts import colab_ipv4
from scripts import colab_upload as uploader
from scripts import run_colab_ocr as driver


class Colab:
    """Answer like the CLI and keep every call. `fail` names calls that raise once each."""

    def __init__(self, fail=(), states=()):
        self.calls, self.files, self.fail, self.states = [], {}, list(fail), list(states)

    def __call__(self, *args, code=None):
        self.calls.append((args[0], code))
        if args[0] in self.fail:
            self.fail.remove(args[0])
            raise subprocess.CalledProcessError(1, args[0])
        if args[0] == "upload":
            _, package, prefix, size = args
            uploader.send(package, prefix, int(size), lambda path, name: self.files.update(
                {name: open(path, "rb").read()}), pause=0)
        if args[0] == "download":
            with open(args[-1], "wb") as target:
                target.write(b"zip")
        if code and "@@STATE" in code:
            state = self.states.pop(0) if self.states else "@@STATE 0 1"
            if state == "lost":
                raise subprocess.TimeoutExpired("exec", 1)
            return f"some progress\n{state}\n"
        return ""

    def names(self):
        return [name for name, _ in self.calls]


@pytest.fixture
def folder(tmp_path):
    for name in ("v3c-ocr-000", "v3c-ocr-001"):
        (tmp_path / f"{name}.zip").write_bytes(name.encode() * 10)
    return tmp_path


def _run(folder, colab, done):
    driver.run(folder, colab, lambda package, results: done.append(package.name), part_size=64, pause=0)


def test_reads_every_waiting_package_and_ends_the_runtime(folder):
    colab, done = Colab(), []
    _run(folder, colab, done)
    assert done == ["v3c-ocr-000.zip", "v3c-ocr-001.zip"]
    assert colab.names().count("new") == 1 and colab.names()[-1] == "stop"
    parts = [data for name, data in sorted(colab.files.items()) if "v3c-ocr-000" in name]
    assert len(parts) == 2 and b"".join(parts) == b"v3c-ocr-000" * 10


def test_a_second_run_skips_imported_packages(folder):
    _run(folder, Colab(), [])
    colab, done = Colab(), []
    _run(folder, colab, done)
    assert done == [] and "new" not in colab.names()


def test_a_lost_runtime_is_replaced(folder):
    colab, done = Colab(fail=["upload"]), []
    _run(folder, colab, done)
    assert done == ["v3c-ocr-000.zip", "v3c-ocr-001.zip"]
    assert colab.names().count("new") == 2 and colab.names()[-1] == "stop"


def test_repeated_failure_stops_and_still_ends_the_runtime(folder):
    colab, done = Colab(fail=["upload"] * 9), []
    with pytest.raises(subprocess.CalledProcessError):
        _run(folder, colab, done)
    assert done == [] and colab.names().count("new") == driver.ATTEMPTS and colab.names()[-1] == "stop"


def test_a_failed_import_ends_the_run_without_repeating_the_gpu_work(folder):
    def reject(package, results):
        raise ValueError("Keyframes changed")

    colab = Colab()
    with pytest.raises(ValueError):
        driver.run(folder, colab, reject, part_size=64, pause=0)
    assert colab.names().count("new") == 1 and colab.names()[-1] == "stop"
    again, done = Colab(), []
    (folder / "v3c-ocr-001.zip").unlink()
    _run(folder, again, done)
    assert done == ["v3c-ocr-000.zip"] and "new" not in again.names()


def test_stop_file_ends_after_the_current_package(folder):
    done = []

    def finish(package, results):
        done.append(package.name)
        (folder / "stop").touch()

    colab = Colab()
    driver.run(folder, colab, finish, part_size=64, pause=0)
    assert done == ["v3c-ocr-000.zip"] and colab.names()[-1] == "stop"


def test_upload_repeats_a_failed_part_and_gives_up_without_details(tmp_path):
    source, sent, failed = tmp_path / "a.zip", {}, []
    source.write_bytes(bytes(range(100)))

    def put(path, name):
        if name.endswith("001") and len(failed) < 2:
            failed.append(name)
            raise ConnectionError("url?proxy-token=secret")
        sent[name] = open(path, "rb").read()

    assert uploader.send(source, "content/a", 30, put, pause=0) == 4
    assert len(failed) == 2 and b"".join(sent[k] for k in sorted(sent)) == source.read_bytes()

    def broken(path, name):
        raise ConnectionError("url?proxy-token=secret")

    with pytest.raises(RuntimeError) as error:
        uploader.send(source, "content/a", 30, broken, pause=0)
    assert "secret" not in str(error.value)


def test_log_lines_hide_runtime_tokens():
    line = driver.mask("url: /x?authuser=0&colab-runtime-proxy-token=eyJh.b-c_d (Caused by")
    assert "eyJh" not in line and line.endswith("(Caused by")


def test_the_current_runner_is_used_instead_of_the_packed_one(folder):
    colab = Colab()
    _run(folder, colab, [])
    cell = next(code for name, code in colab.calls if name == "exec" and "sha256" in code)
    compile(cell, "cell", "exec")
    assert repr(driver.RUNNER.read_text(encoding="utf-8")) in cell


def test_a_lost_connection_does_not_repeat_the_gpu_work(folder):
    (folder / "v3c-ocr-001.zip").unlink()
    colab, done = Colab(states=["@@STATE running 3", "lost", "lost", "@@STATE running 9", "@@STATE 0 12"]), []
    _run(folder, colab, done)
    assert done == ["v3c-ocr-000.zip"]
    assert colab.names().count("new") == 1 and colab.names().count("upload") == 1


def test_a_runtime_that_never_answers_is_replaced(folder):
    (folder / "v3c-ocr-001.zip").unlink()
    colab, done = Colab(states=["lost"] * driver.MISSES), []
    _run(folder, colab, done)
    assert done == ["v3c-ocr-000.zip"] and colab.names().count("new") == 2


def test_failed_ocr_is_reported(folder):
    colab = Colab(states=["@@STATE 1 5"] * driver.ATTEMPTS)
    with pytest.raises(RuntimeError, match="code 1"):
        _run(folder, colab, [])
    assert colab.names()[-1] == "stop"


def test_cells_are_valid_python():
    for cell in (driver.SETUP, driver.START, driver.POLL):
        compile(cell, "cell", "exec")


def test_a_hanging_command_is_ended_with_its_children(tmp_path):
    child = "import subprocess,sys,time; subprocess.Popen([sys.executable,'-c','import time;time.sleep(60)']); time.sleep(60)"
    then = time.perf_counter()
    with pytest.raises(subprocess.TimeoutExpired):
        driver.call([sys.executable, "-c", child], None, timeout=2)
    assert time.perf_counter() - then < 20


def test_ipv4_addresses_come_first_and_none_is_lost():
    """A network can offer IPv6 that never answers, and the WebSocket library tries one address."""
    v6, v4 = (socket.AF_INET6, "a"), (socket.AF_INET, "b")
    asked = []

    def ask(*args, **kwargs):
        asked.append((args, kwargs))
        return [v6, v4, (socket.AF_INET6, "c")]

    assert colab_ipv4.ipv4_first(ask)("host", 443, type=1) == [v4, v6, (socket.AF_INET6, "c")]
    assert asked == [(("host", 443), {"type": 1})]


@pytest.mark.parametrize("args, script", [
    (("exec", "-s", "v3c-ocr"), "colab_ipv4.py"), (("upload", "a.zip", "content/a", "4"), "colab_upload.py")])
def test_every_command_starts_through_a_script_that_prefers_ipv4(monkeypatch, args, script):
    commands = []
    monkeypatch.setattr(driver, "call", lambda command, code, timeout: commands.append(command) or "")
    driver._colab(*args)
    assert script in commands[0][1].replace("\\", "/").split("/")
    assert commands[0][0].endswith("python.exe")
