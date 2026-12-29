"""Upload one file to a Colab runtime in small parallel parts.

Runs with the Python of .tools/colab-cli. The CLI sends a file as one write, and
large ones fail on Windows (SSLWantWriteError). 4 MiB in four threads was reliable.

    python colab_upload.py SESSION FILE REMOTE_PREFIX PART_SIZE
"""

from __future__ import annotations

import sys
import tempfile
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ATTEMPTS = 6


def send(
    source: str | Path, prefix: str, size: int, put: Callable[[str, str], object],
    *, workers: int = 4, pause: float = 2,
) -> int:
    """Send PREFIX.part000, .part001 and so on. Return the number of parts."""
    source = Path(source)
    count = -(-source.stat().st_size // size)

    def one(i: int) -> None:
        with tempfile.TemporaryDirectory(dir=source.parent) as folder:
            part = Path(folder) / "part"
            with source.open("rb") as file:
                file.seek(i * size)
                part.write_bytes(file.read(size))
            for attempt in range(ATTEMPTS):
                try:
                    put(str(part), f"{prefix}.part{i:03d}")
                    return
                except Exception as error:  # Its text may hold the runtime token.
                    kind = type(error).__name__
                    time.sleep(pause * (attempt + 1))
        raise RuntimeError(f"Part {i} of {source.name} failed {ATTEMPTS} times ({kind})")

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(one, range(count)))
    return count


def main() -> None:
    from colab_cli.common import state
    from colab_cli.contents import ContentsClient
    from colab_ipv4 import prefer_ipv4  # Python runs this file as a script from its own folder.

    prefer_ipv4()
    session, source, prefix, size = sys.argv[1:]
    client = ContentsClient(state.get_session(session))
    print("parts:", send(source, prefix, int(size), client.upload), flush=True)


if __name__ == "__main__":
    main()
