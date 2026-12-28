"""Lockstep behaviour against a live server (pytest -m server)."""

import re
import time

import pytest

pytestmark = pytest.mark.server


def _gametime(rcon) -> int:
    return int(re.search(r"(\d+)", rcon.command("time query gametime")).group(1))


def test_hello_spec(client):
    spec = client.spec
    assert spec.minecraft_version == "26.3"
    assert "minecraft:apple" in spec.item_vocab
    assert spec.block_vocab[0] == "minecraft:air"


def test_step_advances_exact_ticks(client):
    first = client.reset(seed=1, settle_ticks=0)
    tick = first.tick
    for n in (1, 1, 5, 20, 1):
        result = client.step(ticks=n)
        assert result.tick == tick + n
        tick = result.tick
    assert result.episode_tick == 28


def test_paused_while_python_idles(client, rcon):
    client.reset(seed=1, settle_ticks=0)
    before = _gametime(rcon)          # RCON is served while the server waits at the barrier
    time.sleep(1.0)
    assert _gametime(rcon) == before  # no ticks without a step
    client.step(ticks=10)
    assert _gametime(rcon) == before + 10


def test_step_before_reset_is_rejected():
    from neurogenesis.mc import McClient, McError

    from conftest import HOST, PORT

    with McClient(HOST, PORT) as c:
        with pytest.raises(McError) as err:
            c.step()
        assert err.value.code_name == "NOT_READY"


def test_throughput_single_ticks(client):
    client.reset(seed=1, settle_ticks=0)
    n = 2000
    t0 = time.perf_counter()
    for _ in range(n):
        client.step(ticks=1)
    rate = n / (time.perf_counter() - t0)
    print(f"\nempty-world lockstep: {rate:.0f} steps/s")
    assert rate > 200


def test_pace_command(client, rcon):
    client.reset(seed=1, settle_ticks=0)
    assert "unlimited" in rcon.command("ng pace")
    assert "20" in rcon.command("ng pace 20")
    try:
        t0 = time.perf_counter()
        for _ in range(10):
            client.step(ticks=1)
        paced = time.perf_counter() - t0
        assert 0.4 < paced < 0.9               # 10 ticks at 20 ticks/s ~ 0.5 s
        assert "connected" in rcon.command("ng status")
    finally:
        rcon.command("ng pace 0")
    t0 = time.perf_counter()
    for _ in range(10):
        client.step(ticks=1)
    assert time.perf_counter() - t0 < 0.2       # unlimited again


def test_a_second_client_is_told_the_server_is_busy(client):
    """One client at a time: a second one gets BUSY within a few seconds, not a silent wait until its own timeout."""
    from neurogenesis.mc import McClient, McError
    from neurogenesis.mc.v1 import control_pb2

    from neurogenesis.mc.agent import AgentCfg

    from conftest import HOST, PORT

    client.reset(seed=1, agents=[AgentCfg("a")])
    start = time.monotonic()
    with pytest.raises(McError) as err:
        McClient(HOST, PORT, connect_timeout=5.0, timeout=30.0, client_name="second")
    assert err.value.code == control_pb2.Error.BUSY
    assert time.monotonic() - start < 10.0
    assert client.step(ticks=1).tick > 0   # the first client is untouched


def test_the_next_client_can_connect_right_after_a_close():
    """Sequential clients (e.g. one per test) must not be told BUSY while the previous one is still being torn down."""
    from neurogenesis.mc import McClient

    from conftest import HOST, PORT

    for _ in range(5):
        c = McClient(HOST, PORT, connect_timeout=5.0, timeout=30.0)
        c.close()


def test_episode_tick_counts_the_settle_ticks(client):
    """episode_tick counts from the start of the reset, settle ticks included; so does max_episode_ticks."""
    from neurogenesis.mc.agent import AgentCfg

    r = client.reset(seed=1, agents=[AgentCfg("a")], settle_ticks=10, max_episode_ticks=12)
    assert r.episode_tick == 10 and not r.obs[0].truncated
    r = client.step(ticks=1)
    assert r.episode_tick == 11 and not r.obs[0].truncated
    r = client.step(ticks=1)
    assert r.episode_tick == 12 and r.obs[0].truncated


def test_a_rejected_request_does_not_restart_the_running_ones_clock():
    """server_step_us of a slow reset stays its own when another request arrives (and is rejected) meanwhile."""
    import socket

    from neurogenesis.mc.agent import AgentCfg
    from neurogenesis.mc.framing import read_frame, write_frame
    from neurogenesis.mc.scene import ArenaCfg, FoodCfg, SceneCfg, SmellCfg
    from neurogenesis.mc.v1 import control_pb2

    from conftest import HOST, PORT

    scene = SceneCfg(world=ArenaCfg(size=(100, 100)), food=FoodCfg(count=10), smell=SmellCfg(prewarm_ticks=2000))
    reset = control_pb2.Reset(seed=1, scene=scene.to_proto(), agents=[AgentCfg("a").to_proto()], settle_ticks=1)

    def send(s, rid, **body):
        write_frame(s, control_pb2.Request(request_id=rid, **body).SerializeToString())

    with socket.create_connection((HOST, PORT)) as s:
        send(s, 1, hello=control_pb2.Hello(protocol_version=5, client_name="timing"))
        read_frame(s)
        send(s, 2, reset=reset)
        alone = control_pb2.Response.FromString(read_frame(s)).step_result.server_step_us
        send(s, 3, reset=reset)
        send(s, 4, step=control_pb2.Step(ticks=1))   # arrives while the reset runs: rejected
        answers = {r.request_id: r for r in (control_pb2.Response.FromString(read_frame(s)) for _ in range(2))}
        send(s, 5, close=control_pb2.Close())
        read_frame(s)
    assert answers[4].WhichOneof("body") == "error"
    assert answers[3].step_result.server_step_us > alone / 2, (alone, answers[3].step_result.server_step_us)
