"""Run the Colab CLI with IPv4 addresses first.

Some networks offer IPv6 that never answers. The CLI's WebSocket library gives up after the
first address that times out, so every cell failed there although IPv4 worked.

    python colab_ipv4.py ARGUMENTS OF THE COLAB CLI
"""

from __future__ import annotations

import socket
from collections.abc import Callable


def ipv4_first(ask: Callable[..., list]) -> Callable[..., list]:
    """Wrap `getaddrinfo`. IPv6 addresses stay in the list, after the IPv4 ones."""
    def ordered(*args, **kwargs) -> list:
        return sorted(ask(*args, **kwargs), key=lambda found: found[0] != socket.AF_INET)
    return ordered


def prefer_ipv4() -> None:
    """Change the address order for this process only."""
    socket.getaddrinfo = ipv4_first(socket.getaddrinfo)


if __name__ == "__main__":
    from colab_cli.cli import main

    prefer_ipv4()
    main()
