"""Scene configs to protobuf (no server needed)."""

import pytest

from neurogenesis.mc.agent import agent
from neurogenesis.mc.scene import (
    ArenaCfg,
    Box,
    Feature,
    FoodCfg,
    GeneratedCfg,
    RegionCfg,
    RulesCfg,
    SceneCfg,
    SmellCfg,
    Template,
    relative,
)
from neurogenesis.mc.v1 import control_pb2, scene_pb2


def test_default_scene_is_an_arena_without_food_or_smell():
    s = SceneCfg().to_proto()
    assert s.WhichOneof("kind") == "arena"
    assert (s.arena.size_x, s.arena.size_z, s.arena.wall_height) == (32, 32, 3)
    assert not s.HasField("region") and not s.HasField("food") and not s.smell.enabled
    assert s.rules.time_of_day == 6000 and s.game_mode == scene_pb2.GAME_MODE_SURVIVAL


def test_generated_scene_with_assets():
    scene = SceneCfg(
        world=GeneratedCfg(seed=7, dimension="nether", structures=True),
        region=RegionCfg(center=(10, -20), size=(32, 48)),
        rules=RulesCfg(spawn_mobs=True, difficulty="hard", weather="rain"),
        game_mode="adventure",
        assets=[
            Box("minecraft:stone", (3, 2, 1), hollow=True, at=(1, 64, 2)),
            Feature("minecraft:oak", count=4, min_dist=3),
            Template("neurogenesis:wall_with_gap", rotation="random", at=(5, 0, 5), on_surface=True),
        ],
        food=FoodCfg(id="minecraft:sweet_berry_bush", blocks=True, count=2),
        smell=SmellCfg(decay_length=6),
    )
    s = scene.to_proto()
    assert s.generated.seed == 7 and s.generated.dimension == scene_pb2.DIMENSION_NETHER and s.generated.structures
    assert (s.region.center_x, s.region.center_z, s.region.size_x, s.region.size_z) == (10, -20, 32, 48)
    assert s.rules.spawn_mobs and s.rules.difficulty == scene_pb2.DIFFICULTY_HARD
    assert s.rules.weather == scene_pb2.WEATHER_RAIN
    assert s.game_mode == scene_pb2.GAME_MODE_ADVENTURE
    box, oak, wall = s.assets
    assert box.box.hollow and (box.box.size.x, box.box.size.y, box.box.size.z) == (3, 2, 1)
    assert box.placement.HasField("at") and box.placement.at.z == 2
    assert oak.feature.id == "minecraft:oak" and not oak.placement.HasField("at") and oak.placement.count == 4
    assert wall.template.rotation == scene_pb2.ROTATION_RANDOM and wall.placement.on_surface
    assert s.food.kind == scene_pb2.FoodConfig.KIND_BLOCK
    assert s.smell.enabled and s.smell.decay_length == 6


def test_agent_game_mode_is_optional():
    assert not agent("a").HasField("game_mode")
    a = agent("a", pos=(1, 64, 2), on_surface=True, game_mode="creative")
    assert a.game_mode == scene_pb2.GAME_MODE_CREATIVE and a.on_surface and a.spawn_pos.z == 2


def test_bad_names_are_rejected_in_python():
    with pytest.raises(ValueError):
        GeneratedCfg(dimension="moon").to_proto()
    with pytest.raises(ValueError, match="valid"):
        SceneCfg(game_mode="hardcore").to_proto()
    with pytest.raises(ValueError, match="valid"):
        agent("a", game_mode="hardcore")
    with pytest.raises(ValueError):
        Template("x:y", rotation="sideways").to_proto()


@pytest.mark.parametrize("field", ["diffusion", "decay", "emission", "prewarm_ticks", "band_height",
                                   "antenna_lateral", "antenna_forward", "decay_length"])
def test_smell_values_the_server_would_replace_are_rejected(field):
    """The server reads 0 as "use the default" (and caps decay at 0.99): say so instead of sending them."""
    with pytest.raises(ValueError, match=field):
        SmellCfg(**{field: 0}).to_proto()


def test_smell_decay_above_the_cap_is_rejected():
    with pytest.raises(ValueError, match="decay"):
        SmellCfg(decay=0.995).to_proto()
    SmellCfg(decay=0.99).to_proto()   # the cap itself is fine


def test_relative_positions():
    episode = control_pb2.EpisodeInfo(region_min_x=-24, region_min_z=8)
    pos = control_pb2.StepResult().obs.add().pos
    pos.x, pos.y, pos.z = -20.5, 70.0, 10.0
    assert relative(pos, episode) == (3.5, 70.0, 2.0)


def test_arena_cfg_fields():
    a = ArenaCfg(size=(10, 12), wall_height=5, floor="minecraft:sand").to_proto()
    assert (a.size_x, a.size_z, a.wall_height, a.floor_block) == (10, 12, 5, "minecraft:sand")
