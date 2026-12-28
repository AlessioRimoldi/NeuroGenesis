"""Waits until the NeuroGenesis server itself serves the control port (make up). Standard library only.

Docker publishes the port before the server listens: until then its proxy accepts a connection and closes it at
once. The server keeps a connection open, waiting for the first request, and that is what counts as ready.

    python3 scripts/wait_for_server.py [--host 127.0.0.1] [--port 25570] [--timeout 300]
"""

from __future__ import annotations

import argparse
import socket
import sys
import time


def ready(host: str, port: int, timeout: float = 1.0) -> bool:
    """True if a connection to (host, port) stays open for `timeout` seconds (closed or refused: not ready)."""
    try:
        with socket.create_connection((host, port), timeout=timeout) as s:
            s.settimeout(timeout)
            try:
                s.recv(1)       # b"" (closed by the proxy) or unexpected data: not our server
            except socket.timeout:
                return True     # held open: the server is listening
            return False
    except OSError:
        return False


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=25570)
    p.add_argument("--timeout", type=float, default=300.0, help="give up after this many seconds")
    args = p.parse_args()
    deadline = time.monotonic() + args.timeout
    while not ready(args.host, args.port):
        if time.monotonic() > deadline:
            sys.exit(f"The server did not come up on {args.host}:{args.port} within {args.timeout:g} s (make logs)")
        time.sleep(1.0)
    print("Server ready.")


if __name__ == "__main__":
    main()
