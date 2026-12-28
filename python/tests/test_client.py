"""McClient's connection handling against a scripted fake server on a local socket (no Minecraft).

Contract:
- a call that times out (or fails on the socket) raises, and the client closes its connection: the stream is out of
  step with the server, so every later call raises ConnectionError at once instead of reading stale answers;
- a failed handshake (error answer, timeout, protocol mismatch) leaves no open socket behind;
- McError keeps the server's message even for error codes this client does not know (e.g. from a newer server).
"""

import socket
import threading

import pytest

from neurogenesis.mc.client import PROTOCOL_VERSION, McClient, McError
from neurogenesis.mc.framing import read_frame, write_frame
from neurogenesis.mc.v1 import control_pb2


class FakeServer:
    """Accepts one client on a free local port, answers its Hello (or not), then reads until the client hangs up."""

    def __init__(self, hello=None):
        self.listener = socket.create_server(("127.0.0.1", 0))
        self.port = self.listener.getsockname()[1]
        self.hung_up = threading.Event()   # the client closed its socket
        self.hello = hello or (lambda req: control_pb2.Response(
            request_id=req.request_id, spec=control_pb2.Spec(protocol_version=PROTOCOL_VERSION)))
        threading.Thread(target=self.run, daemon=True).start()

    def run(self):
        conn, _ = self.listener.accept()
        with conn:
            req = control_pb2.Request.FromString(read_frame(conn))
            write_frame(conn, self.hello(req).SerializeToString())
            try:
                while conn.recv(4096):   # every later request is read and never answered
                    pass
            except OSError:
                pass
            self.hung_up.set()
        self.listener.close()


def test_a_timed_out_call_closes_the_client():
    server = FakeServer()
    client = McClient("127.0.0.1", server.port, connect_timeout=2.0, timeout=0.2)
    with pytest.raises(TimeoutError):
        client.step(ticks=1)
    assert server.hung_up.wait(2.0), "the client kept a connection that is out of step with the server"
    with pytest.raises(ConnectionError):
        client.step(ticks=1)
    client.close()   # still fine


def test_an_error_answer_to_hello_leaves_no_socket_open():
    server = FakeServer(hello=lambda req: control_pb2.Response(
        request_id=req.request_id, error=control_pb2.Error(code=control_pb2.Error.BAD_REQUEST, message="no")))
    with pytest.raises(McError) as err:
        McClient("127.0.0.1", server.port, connect_timeout=2.0, timeout=2.0)
    assert server.hung_up.wait(2.0), "the failed client's socket is still open"
    del err


def test_unknown_error_codes_keep_the_message():
    e = McError(999, "something new")
    assert "999" in str(e) and "something new" in str(e) and e.code == 999
