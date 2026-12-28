"""Agent configs to protobuf (no server needed)."""

import dataclasses

import pytest

from neurogenesis.mc.agent import AgentCfg, agent
from neurogenesis.mc.client import McClient
from neurogenesis.mc.v1 import control_pb2, scene_pb2


def test_defaults_leave_optional_fields_to_the_server():
    a = AgentCfg("worm").to_proto()
    assert a.name == "worm"
    for name in ("spawn_pos", "spawn_yaw", "health", "food", "game_mode"):
        assert not a.HasField(name), name
    assert not a.on_surface and not a.respawn_on_death and not a.inventory
    assert a.recipes == scene_pb2.RECIPES_ALL


def test_every_field():
    a = AgentCfg(
        "worm", pos=(1.5, 64, 2.5), on_surface=True, yaw=90, health=4, food=6,
        inventory=[("minecraft:apple", 2), ("minecraft:oak_log", 1, 8)], respawn_on_death=True,
        game_mode="adventure", recipes="vanilla",
    ).to_proto()
    assert (a.spawn_pos.x, a.spawn_pos.y, a.spawn_pos.z) == (1.5, 64, 2.5) and a.on_surface
    assert (a.spawn_yaw, a.health, a.food) == (90, 4, 6)
    assert [(s.id, s.count) for s in a.inventory] == [("minecraft:apple", 2), ("minecraft:oak_log", 1)]
    assert not a.inventory[0].HasField("slot")            # unset: the first free slot
    assert a.inventory[1].HasField("slot") and a.inventory[1].slot == 8
    assert a.respawn_on_death
    assert a.game_mode == scene_pb2.GAME_MODE_ADVENTURE
    assert a.recipes == scene_pb2.RECIPES_VANILLA


def test_slot_0_is_sent():
    """Slot 0 (the first hotbar slot) is a real slot, not 'unset'."""
    a = AgentCfg("worm", inventory=[("minecraft:apple", 1, 0)]).to_proto()
    assert a.inventory[0].HasField("slot") and a.inventory[0].slot == 0


def test_zero_values_are_sent():
    """0 is a real value here (spawn facing south, empty hunger bar), not 'unset'."""
    a = AgentCfg("worm", yaw=0, food=0).to_proto()
    assert a.HasField("spawn_yaw") and a.spawn_yaw == 0
    assert a.HasField("food") and a.food == 0


def test_bad_names_are_rejected_in_python():
    with pytest.raises(ValueError):
        AgentCfg("worm", recipes="some").to_proto()
    with pytest.raises(ValueError):
        AgentCfg("worm", game_mode="hardcore").to_proto()


def test_replace_gives_a_changed_copy():
    base = AgentCfg("worm", food=20)
    hungry = dataclasses.replace(base, food=6)
    assert (base.food, hungry.food) == (20, 6)


def test_agent_helper_matches_agent_cfg():
    kw = dict(pos=(1, 64, 2), yaw=0, food=10, inventory=[("minecraft:apple", 2, 0)], recipes="vanilla")
    assert agent("worm", **kw) == AgentCfg("worm", **kw).to_proto()


def test_reset_accepts_agent_cfgs_and_protos():
    sent = []
    client = object.__new__(McClient)   # no connection: _call is replaced below
    client._call = lambda request: sent.append(request) or control_pb2.Response(step_result=control_pb2.StepResult())
    client.reset(agents=[AgentCfg("a", food=6), agent("b")])
    agents = sent[0].reset.agents
    assert [a.name for a in agents] == ["a", "b"]
    assert agents[0].food == 6
