"""Agent behaviour against a live server (pytest -m server). Reference values: Minecraft Wiki."""

import math

import pytest

from neurogenesis.mc.actions import action
from neurogenesis.mc.agent import agent
from neurogenesis.mc.scene import ArenaCfg, FoodCfg, SceneCfg, SmellCfg

pytestmark = pytest.mark.server

CENTER = (16.5, 64.0, 16.5)


def _id(vocab, name):
    return list(vocab).index(name)


def _events(obs, kind):
    from neurogenesis.mc.v1 import observation_pb2

    t = observation_pb2.Event.Type.Value(kind)
    return [e for e in obs.events if e.type == t]


def _speed(client, keys, ticks=20, **agent_kw):
    """Blocks/tick along +Z after accelerating for `ticks` ticks (yaw 0 faces +Z)."""
    client.reset(seed=1, scene=SceneCfg(world=ArenaCfg(size=(32, 64))), agents=[agent("a", pos=(16.5, 64, 2.5), yaw=0, **agent_kw)])
    client.step([action(0, keys)], ticks=ticks)
    z0 = client.step([action(0, keys)], ticks=1).obs[0].pos.z
    r = client.step([action(0, keys)], ticks=ticks)
    return (r.obs[0].pos.z - z0) / ticks, r.obs[0]


def test_walk_sprint_sneak_speeds(client):
    walk, _ = _speed(client, ["forward"])
    sprint, obs = _speed(client, ["forward", "sprint"])
    assert obs.sprinting
    sneak, obs = _speed(client, ["forward", "sneak"])
    assert obs.crouching
    assert walk == pytest.approx(0.2158, rel=0.02)
    assert sprint == pytest.approx(0.2806, rel=0.02)
    assert sneak == pytest.approx(0.0648, rel=0.05)


def test_no_sprint_when_hungry(client):
    speed, obs = _speed(client, ["forward", "sprint"], food=6)
    assert not obs.sprinting
    assert speed == pytest.approx(0.2158, rel=0.02)


def test_jump_height(client):
    client.reset(seed=1, scene=SceneCfg(), agents=[agent("a", pos=CENTER)])
    client.step(ticks=5)
    y0 = client.step(ticks=1).obs[0].pos.y
    apex = y0
    r = client.step([action(0, ["jump"])], ticks=1)
    for _ in range(15):
        apex = max(apex, r.obs[0].pos.y)
        r = client.step(ticks=1)
    assert apex - y0 == pytest.approx(1.2522, abs=0.01)
    assert r.obs[0].on_ground


@pytest.mark.parametrize("ticks", [1, 3, 10])
def test_camera_turn_total_is_exact(client, ticks):
    """The whole turn arrives within the step, however many ticks it is spread over."""
    client.reset(seed=1, scene=SceneCfg(), agents=[agent("a", pos=CENTER, yaw=0)])
    o = client.step([action(0, camera=(37.5, -20.0))], ticks=ticks).obs[0]
    assert o.yaw == pytest.approx(37.5, abs=1e-3)
    assert o.pitch == pytest.approx(-20.0, abs=1e-3)


def test_yaw_is_wrapped_to_plus_minus_180(client):
    """The observed yaw stays in [-180, 180) however far the agent turns (it does not accumulate turns)."""
    client.reset(seed=1, scene=SceneCfg(), agents=[agent("a", pos=CENTER, yaw=170)])
    for _ in range(4):
        o = client.step([action(0, camera=(200.0, 0.0))], ticks=10).obs[0]
    assert o.yaw == pytest.approx(-110.0, abs=1e-3)   # 170 + 800 = 970 = -110 + 3 x 360


def _turn_while_walking(client, steps):
    """Walks forward from yaw 0 (facing +Z) through steps of (dyaw, ticks); returns (dx, dz, final yaw)."""
    client.reset(seed=1, scene=SceneCfg(world=ArenaCfg(size=(32, 32))), agents=[agent("a", pos=CENTER, yaw=0)])
    p0 = client.step(ticks=1).obs[0].pos
    for dyaw, ticks in steps:
        o = client.step([action(0, ["forward"], camera=(dyaw, 0))], ticks=ticks).obs[0]
    return o.pos.x - p0.x, o.pos.z - p0.z, o.yaw


def test_camera_turn_is_spread_over_the_step(client):
    """A 90° right turn (+Z towards -X) while walking. Spread over the step, the path curves like with a mouse;
    applied all on the first tick, the agent would turn before moving and walk straight towards -X."""
    dx, dz, yaw = _turn_while_walking(client, [(90.0, 20)])
    assert yaw == pytest.approx(90.0, abs=1e-3)
    assert dz > 0.5 and dx < -0.5
    snap_dx, snap_dz, _ = _turn_while_walking(client, [(90.0, 1), (0.0, 19)])
    assert abs(snap_dz) < 0.1 and snap_dx < -0.5


def test_mine_grass_by_hand(client):
    client.reset(seed=1, scene=SceneCfg(), agents=[agent("a", pos=CENTER, yaw=0)])
    r = client.step([action(0, camera=(0, 90))], ticks=1)  # look straight down
    grass = _id(client.spec.block_vocab, "minecraft:grass_block")
    assert r.obs[0].crosshair.block_id == grass
    for tick in range(1, 60):
        r = client.step([action(0, ["attack"])], ticks=1)
        broken = _events(r.obs[0], "BLOCK_BROKEN")
        if broken:
            break
    assert broken and broken[0].item_id == grass
    # Grass block, hardness 0.6, by hand: 0.9 s = 18 ticks.
    assert tick == pytest.approx(18, abs=1)


def test_eat_apple(client):
    client.reset(seed=1, scene=SceneCfg(), agents=[agent("a", pos=CENTER, food=10, inventory=[("minecraft:apple", 2, 0)])])
    used = None
    for tick in range(1, 60):
        r = client.step([action(0, ["use"])], ticks=1)
        if _events(r.obs[0], "CONSUMED"):
            used = tick
            break
    assert used == pytest.approx(32, abs=2)  # eating takes 1.6 s
    assert r.obs[0].food == 14
    apple = _id(client.spec.item_vocab, "minecraft:apple")
    assert r.obs[0].inv_item[0] == apple and r.obs[0].inv_count[0] == 1


def test_craft_planks_with_click_slot(client):
    client.reset(seed=1, scene=SceneCfg(), agents=[agent("a", pos=CENTER, inventory=[("minecraft:oak_log", 1, 0)])])
    # Player inventory menu: 0 = result, 1-4 = 2x2 grid, 9-35 = main, 36-44 = hotbar.
    r = client.step([action(0, inventory="open", clicks=[(36, 0), (1, 0)])])
    planks = _id(client.spec.item_vocab, "minecraft:oak_planks")
    c = r.obs[0].container
    assert c.open and c.menu_type == -1
    assert c.slot_item[0] == planks and c.slot_count[0] == 4
    r = client.step([action(0, clicks=[(0, 0, "quick_move")])])
    crafted = _events(r.obs[0], "CRAFTED")
    assert crafted and crafted[0].item_id == planks and crafted[0].amount == 4
    r = client.step([action(0, inventory="close")])
    assert not r.obs[0].container.open
    assert planks in r.obs[0].inv_item


def test_fall_death_is_terminal(client):
    r = client.reset(seed=1, scene=SceneCfg(), agents=[agent("a", pos=(16.5, 84, 16.5), health=4)], settle_ticks=1)
    for _ in range(60):
        r = client.step(ticks=1)
        if _events(r.obs[0], "DEATH"):
            break
    assert _events(r.obs[0], "DEATH")
    r = client.step(ticks=1)
    assert r.obs[0].terminated and not r.obs[0].alive
    assert r.obs[0].health == 0   # dead for good reads as dead (the entity itself stays, as a spectator)


def test_items_without_a_slot_go_to_free_slots(client):
    """A raw AgentConfig whose ItemStacks leave slot unset (as any proto3 client would): nothing is overwritten."""
    from neurogenesis.mc.v1 import common_pb2, scene_pb2

    cfg = scene_pb2.AgentConfig(name="a", inventory=[   # in order: the stick takes slot 0, the others the next free
        common_pb2.ItemStack(id="minecraft:stick", count=1, slot=0),
        common_pb2.ItemStack(id="minecraft:apple", count=2),
        common_pb2.ItemStack(id="minecraft:bread", count=3),
    ])
    r = client.reset(seed=1, scene=SceneCfg(), agents=[cfg], settle_ticks=1)
    vocab = list(client.spec.item_vocab)
    held = {vocab[i]: c for i, c in zip(r.obs[0].inv_item, r.obs[0].inv_count) if i}
    assert held == {"minecraft:apple": 2, "minecraft:bread": 3, "minecraft:stick": 1}
    assert vocab[r.obs[0].inv_item[0]] == "minecraft:stick"


def test_respawn_on_death(client):
    client.reset(
        seed=1, scene=SceneCfg(), agents=[agent("a", pos=(16.5, 84, 16.5), health=4, respawn_on_death=True)], settle_ticks=1
    )
    deaths = 0
    for _ in range(60):
        r = client.step(ticks=1)
        deaths += len(_events(r.obs[0], "DEATH"))
    assert deaths == 1
    assert r.obs[0].alive and not r.obs[0].terminated and r.obs[0].health == 20


def test_punch_knocks_back_other_agent(client):
    client.reset(
        seed=1,
        scene=SceneCfg(),
        agents=[agent("a", pos=(16.5, 64, 15.0), yaw=0), agent("b", pos=(16.5, 64, 17.0), yaw=180)],
    )
    client.step(ticks=5)
    z0 = client.step(ticks=1).obs[1].pos.z
    r = client.step([action(0, ["attack"])], ticks=1)
    assert _events(r.obs[1], "DAMAGE")
    r = client.step(ticks=5)
    assert r.obs[1].pos.z > z0 + 0.2  # pushed away from the attacker
    assert r.obs[1].health < 20


def test_follow_smell_to_food(client):
    """Bilateral chemotaxis (the 'steering' breakthrough): turn toward the stronger antenna, walk forward."""
    r = client.reset(
        seed=3,
        scene=SceneCfg(world=ArenaCfg(size=(24, 24)), food=FoodCfg(count=1, min_dist=8), smell=SmellCfg()),
        agents=[agent("worm", pos=(12.5, 64, 12.5), yaw=0, food=10)],
    )
    for _ in range(600):
        s = r.obs[0].smell
        # Minecraft yaw increases clockwise seen from above, so turning left is a negative dyaw.
        turn = -15.0 if s.left > s.right else 15.0
        r = client.step([action(0, ["forward"], camera=(turn, 0))], ticks=2)
        if _events(r.obs[0], "PICKED_UP"):
            break
    assert _events(r.obs[0], "PICKED_UP"), "agent never reached the food"


@pytest.mark.parametrize("seed", range(5))
def test_respawn_keeps_away_from_the_other_agents(client, seed):
    """In a 3 x 3 arena with agents in two opposite corners, only two spots are 1.5 blocks from both of them."""
    others = [agent("b", pos=(0.5, 64, 0.5)), agent("c", pos=(2.5, 64, 2.5))]
    faller = agent("a", pos=(1.5, 90, 1.5), health=1, respawn_on_death=True)
    client.reset(seed=seed, scene=SceneCfg(world=ArenaCfg(size=(3, 3))), agents=[faller, *others], settle_ticks=1)
    for _ in range(80):
        r = client.step(ticks=1)
        if _events(r.obs[0], "DEATH"):
            break
    assert _events(r.obs[0], "DEATH"), "the faller did not die"
    a = r.obs[0].pos
    for o in r.obs[1:]:
        assert math.dist((a.x, a.z), (o.pos.x, o.pos.z)) >= 1.5, (seed, (a.x, a.z), (o.pos.x, o.pos.z))


@pytest.mark.parametrize("bad", [math.nan, math.inf])
def test_non_finite_camera_turns_are_rejected(client, bad):
    from neurogenesis.mc import McError
    from neurogenesis.mc.v1 import action_pb2, control_pb2

    client.reset(seed=1, scene=SceneCfg(), agents=[agent("a", pos=CENTER, yaw=0)])
    with pytest.raises(McError) as err:
        client.step([action_pb2.AgentAction(agent_id=0, camera_dyaw=bad)])
    assert err.value.code == control_pb2.Error.BAD_REQUEST
    assert client.step(ticks=1).obs[0].yaw == 0


def test_a_bad_action_is_rejected_before_any_agent_gets_its_input(client):
    """Every action is checked before any is applied: agent 0 does not walk off when agent 5 does not exist."""
    from neurogenesis.mc import McError
    from neurogenesis.mc.v1 import control_pb2

    r = client.reset(seed=1, scene=SceneCfg(), agents=[agent("a", pos=CENTER, yaw=0)])
    z0 = r.obs[0].pos.z
    with pytest.raises(McError) as err:
        client.step([action(0, ["forward"]), action(5, ["forward"])], ticks=10)
    assert err.value.code == control_pb2.Error.BAD_REQUEST
    assert client.step(ticks=10).obs[0].pos.z == pytest.approx(z0, abs=1e-6)


# ------------------------------------------------------------------------------------------ one-shot actions (review)


def _count_in(obs, vocab, item, slot=None):
    i = _id(vocab, item)
    slots = range(len(obs.inv_item)) if slot is None else [slot]
    return sum(obs.inv_count[s] for s in slots if obs.inv_item[s] == i)


def test_drop_one_and_drop_stack(client, rcon):
    vocab = client.spec.item_vocab
    r = client.reset(seed=1, scene=SceneCfg(), agents=[agent("a", pos=CENTER, yaw=0, inventory=[("minecraft:apple", 5, 0)])])
    level = r.episode.level
    r = client.step([action(0, drop=True)], ticks=1)
    assert _count_in(r.obs[0], vocab, "minecraft:apple", slot=0) == 4
    r = client.step([action(0, drop_stack=True)], ticks=1)
    assert _count_in(r.obs[0], vocab, "minecraft:apple") == 0
    dropped = rcon.command(f"execute in {level} as @e[type=minecraft:item,x=0,y=0,z=0,distance=..100000] "
                           "run data get entity @s Item.count")
    assert sorted(int(n) for n in __import__("re").findall(r"entity data: (\d+)", dropped)) == [1, 4]


def test_swap_hands(client):
    vocab = client.spec.item_vocab
    client.reset(seed=1, scene=SceneCfg(), agents=[agent("a", pos=CENTER, inventory=[("minecraft:apple", 3, 0)])])
    o = client.step([action(0, swap_hands=True)], ticks=1).obs[0]
    assert _count_in(o, vocab, "minecraft:apple", slot=0) == 0
    assert _count_in(o, vocab, "minecraft:apple", slot=40) == 3   # 40 = offhand


def test_an_attack_reports_the_damage_dealt_and_the_target_type(client):
    client.reset(seed=1, scene=SceneCfg(),
                 agents=[agent("a", pos=(16.5, 64, 15.0), yaw=0), agent("b", pos=(16.5, 64, 17.0), yaw=180)])
    client.step(ticks=5)
    r = client.step([action(0, ["attack"])], ticks=1)
    attacked = _events(r.obs[0], "ATTACKED")
    taken = _events(r.obs[1], "DAMAGE")
    assert len(attacked) == 1 and len(taken) == 1
    assert attacked[0].amount > 0 and attacked[0].amount == pytest.approx(taken[0].amount)
    assert attacked[0].item_id == _id(client.spec.entity_vocab, "minecraft:player")


# ------------------------------------------------------------------------------------------------- /ng watch (review)


def test_ng_watch(client, rcon):
    """Run as an agent (a player): /ng watch <agent> moves it to that agent, /ng watch above the region's centre."""
    r = client.reset(seed=1, scene=SceneCfg(), agents=[agent("a", pos=(4.5, 64, 4.5)), agent("b", pos=(28.5, 64, 20.5))])
    assert "Watching b" in rcon.command("execute as a run ng watch b")
    o = client.step(ticks=1).obs
    assert (o[0].pos.x, o[0].pos.z) == pytest.approx((o[1].pos.x, o[1].pos.z), abs=0.5)
    assert "Watching" in rcon.command("execute as a run ng watch")
    a = client.step(ticks=1).obs[0]
    assert (a.pos.x, a.pos.z) == pytest.approx((16.5, 16.5), abs=0.5) and a.pos.y > 70
    assert "No agent named nobody" in rcon.command("execute as a run ng watch nobody")
    assert "player" in rcon.command("ng watch").lower()   # the console is not a player
