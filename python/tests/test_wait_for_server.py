"""scripts/wait_for_server.py (make up): ready only once the server itself answers, not when Docker's port proxy does.

Before the server listens, Docker's proxy accepts a connection and closes it at once; the server keeps it open,
waiting for a request. Contract: ready(host, port) is True only for a connection that stays open.
"""

import importlib.util
import socket
import threading
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "wait_for_server.py"
spec = importlib.util.spec_from_file_location("wait_for_server", SCRIPT)
wait_for_server = importlib.util.module_from_spec(spec)
spec.loader.exec_module(wait_for_server)


def listener(hold: bool):
    """A local port whose connections are closed at once (a proxy without a server) or kept open (a server)."""
    sock = socket.create_server(("127.0.0.1", 0))
    kept = []

    def serve():
        while True:
            try:
                conn, _ = sock.accept()
            except OSError:
                return
            if hold:
                kept.append(conn)
            else:
                conn.close()

    threading.Thread(target=serve, daemon=True).start()
    return sock, sock.getsockname()[1]


def test_a_connection_closed_at_once_is_not_ready():
    sock, port = listener(hold=False)
    with sock:
        assert not wait_for_server.ready("127.0.0.1", port, timeout=0.5)


def test_a_connection_kept_open_is_ready():
    sock, port = listener(hold=True)
    with sock:
        assert wait_for_server.ready("127.0.0.1", port, timeout=0.5)


def test_nothing_listening_is_not_ready():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    assert not wait_for_server.ready("127.0.0.1", port, timeout=0.5)
