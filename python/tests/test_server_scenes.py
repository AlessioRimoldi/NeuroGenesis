"""Scenes against a live server (pytest -m server): arenas and generated worlds in their own levels, snapshot
restores, assets, level switching, 3-D smell and per-scene game modes."""

import math

import pytest

from neurogenesis.mc import McError
from neurogenesis.mc.actions import action
from neurogenesis.mc.agent import agent
from neurogenesis.mc.scene import (
    ArenaCfg,
    Box,
    Entity,
    Feature,
    FoodCfg,
    GeneratedCfg,
    RegionCfg,
    SceneCfg,
    SmellCfg,
    Structure,
    Template,
    relative,
)

pytestmark = pytest.mark.server


def _block_is(rcon, level, pos, block):
    out = rcon.command(f"execute in {level} if block {pos[0]} {pos[1]} {pos[2]} {block}")
    return "passed" in out.lower()


def _events(obs, kind):
    from neurogenesis.mc.v1 import observation_pb2

    t = observation_pb2.Event.Type.Value(kind)
    return [e for e in obs.events if e.type == t]


def test_arena_runs_in_its_own_level(client):
    scene = SceneCfg(world=ArenaCfg(size=(20, 10)))
    r = client.reset(seed=1, scene=scene, agents=[agent("a", pos=(5.5, 64, 5.5))])
    e = r.episode
    assert e.level == "neurogenesis:arena"
    assert (e.region_min_x, e.region_min_z, e.region_size_x, e.region_size_z) == (0, 0, 20, 10)
    assert client.episode == e
    r = client.reset(seed=1, scene=scene, agents=[agent("a", pos=(5.5, 64, 5.5))])
    assert not r.episode.base_rebuilt  # same base: restored from the snapshot
    assert r.obs[0].on_ground and r.obs[0].pos.y == pytest.approx(64.0)


def test_snapshot_restores_changed_blocks(client, rcon):
    scene = SceneCfg(world=ArenaCfg(size=(16, 16)))
    r = client.reset(seed=1, scene=scene, agents=[agent("a", pos=(8.5, 64, 8.5))])
    level = r.episode.level
    rcon.command(f"execute in {level} run setblock 5 64 5 minecraft:diamond_block")
    rcon.command(f"execute in {level} run setblock 5 63 6 minecraft:air")
    assert _block_is(rcon, level, (5, 64, 5), "minecraft:diamond_block")
    r = client.reset(seed=1, scene=scene, agents=[agent("a", pos=(8.5, 64, 8.5))])
    assert not r.episode.base_rebuilt
    assert _block_is(rcon, level, (5, 64, 5), "minecraft:air")
    assert _block_is(rcon, level, (5, 63, 6), "minecraft:grass_block")


def test_generated_overworld_spawns_on_dry_ground(client):
    scene = SceneCfg(world=GeneratedCfg(seed=20261205), region=RegionCfg(center=(0, 0), size=(48, 48)))
    agents = [agent(f"a{i}") for i in range(4)]
    r = client.reset(seed=3, scene=scene, agents=agents, settle_ticks=20)
    e = r.episode
    assert e.level.startswith("neurogenesis:scene_") and e.terrain_seed == 20261205
    assert e.dimension == 0  # overworld
    first_us = r.server_step_us
    for obs in r.obs:
        x, _, z = relative(obs.pos, e)
        assert 0 <= x < 48 and 0 <= z < 48
        assert obs.on_ground and not obs.in_water and obs.alive
    r = client.reset(seed=4, scene=scene, agents=agents, settle_ticks=20)
    assert not r.episode.base_rebuilt and r.episode.level == e.level
    print(f"\ngenerated reset: first {first_us / 1e3:.0f} ms, restore {r.server_step_us / 1e3:.0f} ms")


def test_world_border_keeps_agents_in_the_region(client):
    scene = SceneCfg(world=GeneratedCfg(seed=20261205, preset="minecraft:flat"), region=RegionCfg(size=(16, 16)))
    r = client.reset(seed=1, scene=scene, agents=[agent("a", pos=(8.5, 0, 8.5), on_surface=True, yaw=0)])
    for _ in range(10):
        r = client.step([action(0, ["forward", "sprint", "jump"])], ticks=20)
    _, _, z = relative(r.obs[0].pos, client.episode)
    assert 15 < z < 16.5  # walked up to the border (region z 0-16) and stopped there


@pytest.mark.parametrize("dimension", ["nether", "end"])
def test_nether_and_end(client, dimension):
    scene = SceneCfg(world=GeneratedCfg(seed=7, dimension=dimension), region=RegionCfg(size=(32, 32)))
    r = client.reset(seed=2, scene=scene, agents=[agent("a"), agent("b")], settle_ticks=20)
    for obs in r.obs:
        assert obs.on_ground and obs.alive
        if dimension == "nether":
            assert obs.pos.y < 127  # under the bedrock roof


def test_assets_are_placed_and_removed_on_the_next_reset(client, rcon):
    assets = [
        Box("minecraft:gold_block", (3, 1, 1), at=(2, 64, 2)),
        Template("neurogenesis:wall_with_gap", at=(10, 64, 2)),
        Feature("minecraft:oak", at=(18, 64, 18)),
        Entity("minecraft:cow", at=(5.5, 64, 15.5)),
    ]
    scene = SceneCfg(world=ArenaCfg(size=(24, 24)), assets=assets)
    r = client.reset(seed=1, scene=scene, agents=[agent("a", pos=(12.5, 64, 12.5))])
    level = r.episode.level
    assert (r.episode.assets_placed, r.episode.assets_failed) == (4, 0)
    assert _block_is(rcon, level, (2, 64, 2), "minecraft:gold_block")
    assert _block_is(rcon, level, (4, 64, 2), "minecraft:gold_block")
    assert _block_is(rcon, level, (10, 64, 2), "minecraft:stone_bricks")
    assert _block_is(rcon, level, (13, 64, 2), "minecraft:air")  # the doorway
    assert _block_is(rcon, level, (13, 66, 2), "minecraft:stone_bricks")
    assert _block_is(rcon, level, (18, 64, 18), "minecraft:oak_log")
    assert "passed" in rcon.command(f"execute in {level} if entity @e[type=minecraft:cow]").lower()

    r = client.reset(seed=1, scene=SceneCfg(world=ArenaCfg(size=(24, 24))), agents=[agent("a", pos=(12.5, 64, 12.5))])
    assert not r.episode.base_rebuilt and r.episode.assets_placed == 0
    assert _block_is(rcon, level, (2, 64, 2), "minecraft:air")
    assert _block_is(rcon, level, (18, 64, 18), "minecraft:air")
    assert "failed" in rcon.command(f"execute in {level} if entity @e[type=minecraft:cow]").lower()


def test_random_assets_and_structures_in_generated_terrain(client):
    assets = [
        Box("minecraft:cobblestone", (1, 3, 1), count=6, min_dist=3),
        Structure("minecraft:ruined_portal", at=(24, 0, 24)),
    ]
    scene = SceneCfg(world=GeneratedCfg(seed=20261205), region=RegionCfg(size=(48, 48)), assets=assets)  # dry land
    r = client.reset(seed=5, scene=scene, agents=[agent("a")])
    assert r.episode.assets_placed == 7, (r.episode.assets_placed, r.episode.assets_failed)


def test_agents_move_between_levels_and_still_walk_normally(client):
    arena = SceneCfg(world=ArenaCfg(size=(32, 64)))
    walker = [agent("a", pos=(16.5, 64, 2.5), yaw=0)]
    client.reset(seed=1, scene=arena, agents=walker)
    r = client.reset(seed=1, scene=SceneCfg(world=GeneratedCfg(seed=5)), agents=[agent("a")], settle_ticks=10)
    assert r.obs[0].on_ground
    client.reset(seed=1, scene=arena, agents=walker)
    client.step([action(0, ["forward"])], ticks=20)
    z0 = client.step([action(0, ["forward"])], ticks=1).obs[0].pos.z
    r = client.step([action(0, ["forward"])], ticks=20)
    assert (r.obs[0].pos.z - z0) / 20 == pytest.approx(0.2158, rel=0.02)


def test_smell_is_blocked_by_a_closed_box_and_passes_through_a_gap(client):
    room = Box("minecraft:stone", (5, 5, 5), hollow=True, at=(5, 64, 5))  # interior x/z 6-8, y 65-67
    door = Box("minecraft:air", (1, 2, 1), at=(5, 65, 7))
    inside = [agent("a", pos=(7.5, 65, 7.5), yaw=0)]
    food = FoodCfg(count=4)

    def smell(assets):
        scene = SceneCfg(world=ArenaCfg(size=(16, 16)), assets=assets, food=food, smell=SmellCfg(decay_length=8))
        r = client.reset(seed=1, scene=scene, agents=inside)
        s = r.obs[0].smell
        return s.left + s.right

    assert smell([room]) == 0.0
    assert smell([room, door]) > 0.0


def test_smell_in_generated_terrain(client):
    scene = SceneCfg(world=GeneratedCfg(seed=20261205), region=RegionCfg(size=(24, 24)),
                     food=FoodCfg(count=3), smell=SmellCfg(decay_length=10))
    r = client.reset(seed=1, scene=scene, agents=[agent(f"a{i}") for i in range(4)])
    values = [o.smell.left + o.smell.right for o in r.obs]
    assert all(math.isfinite(v) and v >= 0 for v in values)
    assert max(values) > 0


def _break_ticks(client, scene, **agent_kw):
    """Ticks an agent needs to break the floor below it (None if it cannot within 40 ticks).

    Checked through the crosshair: BLOCK_BROKEN events come from vanilla's "mined" statistic, which creative mode
    does not count."""
    client.reset(seed=1, scene=scene, agents=[agent("a", pos=(8.5, 64, 8.5), yaw=0, **agent_kw)])
    floor = client.step([action(0, camera=(0, 90))], ticks=1).obs[0].crosshair.block_id
    for tick in range(1, 41):
        r = client.step([action(0, ["attack"])], ticks=1)
        if r.obs[0].crosshair.block_id != floor:
            return tick
    return None


def test_scene_game_mode_with_agent_override(client):
    arena = ArenaCfg(size=(16, 16))
    assert _break_ticks(client, SceneCfg(world=arena, game_mode="creative")) <= 2
    assert _break_ticks(client, SceneCfg(world=arena, game_mode="adventure")) is None
    assert _break_ticks(client, SceneCfg(world=arena, game_mode="creative"), game_mode="survival") == pytest.approx(18, abs=1)


def test_bad_scenes_are_rejected(client):
    from neurogenesis.mc.v1 import control_pb2

    for scene in [
        SceneCfg(assets=[Feature("minecraft:no_such_feature")]),
        SceneCfg(world=GeneratedCfg(preset="minecraft:no_such_preset")),
        SceneCfg(food=FoodCfg(id="minecraft:no_such_item", count=1)),
    ]:
        with pytest.raises(McError) as err:
            client.reset(seed=1, scene=scene)
        assert err.value.code == control_pb2.Error.BAD_REQUEST


# ------------------------------------------------------------------------------------- idle levels, leftovers (review)

ITEMS_IN_LEVEL = "@e[type=minecraft:item,x=0,y=0,z=0,distance=..100000]"   # a position argument: this level only


def _probe_age(rcon, level):
    import re

    out = rcon.command(f"execute in {level} run data get entity @e[tag=ng_probe,x=0,y=0,z=0,distance=..100000,limit=1] Age")
    found = re.findall(r"entity data: (-?\d+)", out)
    assert found, out
    return int(found[0])


def _summon_probe(rcon, level):
    rcon.command(f"execute in {level} run kill @e[tag=ng_probe,x=0,y=0,z=0,distance=..100000]")
    out = rcon.command(f'execute in {level} run summon minecraft:item 0.5 250 0.5 '
                       '{Item:{id:"minecraft:stick",count:1},NoGravity:1b,Tags:["ng_probe"]}')
    assert "Summoned" in out, out


def test_only_the_current_scene_level_is_simulated(client, rcon):
    """A generated level kept for later resets does not tick while the episode runs in the arena, and ticks again
    once a reset makes it current. A probe entity's Age counts the ticks its level ran."""
    generated = SceneCfg(world=GeneratedCfg(seed=7), region=RegionCfg(size=(16, 16)))
    level = client.reset(seed=1, scene=generated, agents=[agent("a")]).episode.level
    _summon_probe(rcon, level)
    client.step(ticks=5)
    assert _probe_age(rcon, level) == 5                  # the current scene ticks
    client.reset(seed=1, scene=SceneCfg(), agents=[agent("a")])
    client.step(ticks=20)
    assert _probe_age(rcon, level) == 5                  # kept, but not simulated while the arena runs
    client.reset(seed=1, scene=generated, agents=[agent("a")], settle_ticks=0)   # restored: the probe is gone
    _summon_probe(rcon, level)
    client.step(ticks=20)
    assert _probe_age(rcon, level) == 20                 # current again: simulated again


def test_a_client_that_leaves_leaves_a_clean_scene(rcon):
    """When the Python client disconnects, the scene is restored: the last episode's food is gone."""
    from neurogenesis.mc import McClient

    from conftest import HOST, PORT

    with McClient(HOST, PORT, connect_timeout=10.0, timeout=60.0) as c:
        level = c.reset(seed=1, scene=SceneCfg(food=FoodCfg(count=3)), agents=[agent("a")]).episode.level
        assert rcon.command(f"execute in {level} as {ITEMS_IN_LEVEL} run data get entity @s Pos").count("entity data") == 3
    out = rcon.command(f"execute in {level} as {ITEMS_IN_LEVEL} run data get entity @s Pos")
    assert out.count("entity data") == 0, out


def test_assets_never_write_outside_the_restored_area(client, rcon):
    """A 16 x 16 arena restores blocks x in [-32, 48): a box reaching x = 59 is cut there, so nothing outlives it."""
    long_box = Box("minecraft:stone", (60, 1, 1), at=(0, 70, 0))
    level = client.reset(seed=1, scene=SceneCfg(world=ArenaCfg(size=(16, 16)), assets=[long_box]),
                         agents=[agent("a", pos=(8.5, 64, 8.5))]).episode.level
    assert _block_is(rcon, level, (40, 70, 0), "minecraft:stone")
    assert _block_is(rcon, level, (55, 70, 0), "minecraft:air")
    client.reset(seed=1, scene=SceneCfg(world=ArenaCfg(size=(16, 16))), agents=[agent("a", pos=(8.5, 64, 8.5))])
    assert _block_is(rcon, level, (40, 70, 0), "minecraft:air")


def test_food_can_be_picked_up_in_the_first_episode_of_new_terrain(client, rcon):
    """New terrain's chunks reach the entity system a moment after they are generated: the reset waits for that, so
    the first episode's entities are active (before, an apple at the agent's feet stayed there for ~1 s of wall time)."""
    def fresh(seed):
        scene = SceneCfg(world=GeneratedCfg(seed=seed), region=RegionCfg(size=(24, 24)))
        return client.reset(seed=1, scene=scene, agents=[agent("a")])

    r = fresh(88)
    if not r.episode.base_rebuilt:   # 88 was already the generated scene: switch, so the terrain is new
        r = fresh(89)
    assert r.episode.base_rebuilt
    a = r.obs[0].pos
    rcon.command(f'execute in {r.episode.level} run summon minecraft:item {a.x} {a.y + 0.2} {a.z} '
                 '{Item:{id:"minecraft:apple",count:1}}')
    picked = sum(len(_events(client.step(ticks=1).obs[0], "PICKED_UP")) for _ in range(20))
    assert picked == 1
