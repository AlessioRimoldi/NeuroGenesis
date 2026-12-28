"""Minimal Source-RCON client (Minecraft's remote console), for debugging and tests."""

from __future__ import annotations

import socket
import struct

_AUTH, _EXEC = 3, 2
#: A packet type the server does not handle: vanilla answers it with "Unknown request 0", after it has sent every
#: piece of the answer to the command before it, so its answer marks the end of that command's answer.
#: Vanilla reads one packet per read and drops the client if a read holds more, so the marker is only sent once the
#: first piece of the answer has arrived (the command has been read by then, so the two never arrive together).
_MARKER = 0


class Rcon:
    def __init__(self, host: str = "127.0.0.1", port: int = 25575, password: str = "", timeout: float = 10.0):
        self._sock = socket.create_connection((host, port), timeout=timeout)
        self._id = 0
        if self._request(_AUTH, password)[0] == -1:
            raise PermissionError("RCON authentication failed")

    def command(self, cmd: str) -> str:
        """The command's whole answer: vanilla splits answers longer than 4096 bytes into several packets."""
        cmd_id = self._send(_EXEC, cmd)
        parts = []
        while True:   # the first piece of the answer (earlier strays are skipped)
            req_id, body = self._read()
            if req_id == cmd_id:
                parts.append(body)
                break
        marker_id = self._send(_MARKER, "")
        while True:
            req_id, body = self._read()
            if req_id == marker_id:
                return b"".join(parts).decode(errors="replace")
            if req_id == cmd_id:
                parts.append(body)

    def close(self) -> None:
        self._sock.close()

    def __enter__(self) -> Rcon:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def _request(self, kind: int, body: str) -> tuple[int, str]:
        """One packet out, one packet back (login)."""
        self._send(kind, body)
        req_id, payload = self._read()
        return req_id, payload.decode(errors="replace")

    def _send(self, kind: int, body: str) -> int:
        self._id += 1
        data = struct.pack("<ii", self._id, kind) + body.encode() + b"\x00\x00"
        self._sock.sendall(struct.pack("<i", len(data)) + data)
        return self._id

    def _read(self) -> tuple[int, bytes]:
        """One packet: (request id, body bytes). Bodies are joined before decoding (a piece can end mid-character)."""
        (length,) = struct.unpack("<i", self._recv(4))
        payload = self._recv(length)
        req_id, _ = struct.unpack("<ii", payload[:8])
        return req_id, payload[8:-2]

    def _recv(self, n: int) -> bytes:
        buf = b""
        while len(buf) < n:
            chunk = self._sock.recv(n - len(buf))
            if not chunk:
                raise ConnectionError("RCON connection closed")
            buf += chunk
        return buf
