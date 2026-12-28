"""Rcon against a fake RCON server that answers like vanilla Minecraft (no Minecraft).

Vanilla splits a long answer into packets of at most 4096 body bytes, all with the request's id, and answers a
packet of an unknown type with "Unknown request <type>". It reads one packet per read() call and drops the client
when a read returns anything else (e.g. two packets sent back to back that arrived together). Contract: command()
returns the whole answer to that command, however long, and never a piece of an earlier one.
"""

import socket
import struct
import threading
import time

from neurogenesis.mc.rcon import Rcon

CHUNK = 4096


def packet(req_id: int, kind: int, body: str) -> bytes:
    data = struct.pack("<ii", req_id, kind) + body.encode() + b"\x00\x00"
    return struct.pack("<i", len(data)) + data


def read_packet(conn) -> tuple[int, int, str]:
    def exact(n):
        buf = b""
        while len(buf) < n:
            chunk = conn.recv(n - len(buf))
            if not chunk:
                raise ConnectionError
            buf += chunk
        return buf
    (length,) = struct.unpack("<i", exact(4))
    data = exact(length)
    req_id, kind = struct.unpack("<ii", data[:8])
    return req_id, kind, data[8:-2].decode()


class FakeRcon:
    def __init__(self, answers: dict[str, str]):
        self.answers = answers
        self.listener = socket.create_server(("127.0.0.1", 0))
        self.port = self.listener.getsockname()[1]
        threading.Thread(target=self.run, daemon=True).start()

    def run(self):
        conn, _ = self.listener.accept()
        with conn:
            try:
                while True:
                    time.sleep(0.05)   # a busy server: whatever the client sent meanwhile is read at once
                    data = conn.recv(1460)
                    if len(data) < 10 or struct.unpack("<i", data[:4])[0] != len(data) - 4:
                        return         # vanilla RconClient: not exactly one packet in this read -> disconnect
                    req_id, kind = struct.unpack("<ii", data[4:12])
                    body = data[12:-2].decode()
                    if kind == 3:     # login
                        conn.sendall(packet(req_id, 2, ""))
                    elif kind == 2:   # command: the answer in pieces of at most 4096 bytes
                        answer = self.answers.get(body, "")
                        pieces = [answer[i:i + CHUNK] for i in range(0, len(answer), CHUNK)] or [""]
                        for piece in pieces:
                            conn.sendall(packet(req_id, 0, piece))
                    else:
                        conn.sendall(packet(req_id, 0, f"Unknown request {kind:x}"))
            except (ConnectionError, OSError):
                pass
        self.listener.close()


def test_long_answers_come_back_whole_and_do_not_leak_into_the_next():
    long = "".join(f"/command{i} <arg>" for i in range(1000))   # ~17 kB: five packets
    server = FakeRcon({"help": long, "list": "There are 0 of a max of 20 players online:"})
    with Rcon("127.0.0.1", server.port, "pw") as r:
        assert r.command("help") == long
        assert r.command("list") == "There are 0 of a max of 20 players online:"


def test_an_answer_of_exactly_one_packet():
    exact = "x" * CHUNK
    server = FakeRcon({"a": exact, "b": "short"})
    with Rcon("127.0.0.1", server.port, "pw") as r:
        assert r.command("a") == exact
        assert r.command("b") == "short"


def test_empty_answers():
    server = FakeRcon({"b": "after"})
    with Rcon("127.0.0.1", server.port, "pw") as r:
        assert r.command("nothing") == ""
        assert r.command("b") == "after"
