"""Scene configs: what an episode runs in, declared as dataclasses (in the spirit of Isaac Lab's scene configs).

A scene is a *world* (an :class:`ArenaCfg` or a seeded :class:`GeneratedCfg`), a play *region*, world *rules*, a
default game mode, *assets* placed on every reset (boxes, features such as trees, structures such as villages or
ruined portals, templates, entities), *food* and *smell*::

    from neurogenesis.mc.scene import SceneCfg, GeneratedCfg, RegionCfg, Feature, Structure, FoodCfg, SmellCfg

    scene = SceneCfg(
        world=GeneratedCfg(seed=42, dimension="overworld"),
        region=RegionCfg(center=(0, 0), size=(48, 48)),
        assets=[Feature("minecraft:oak", count=5, min_dist=4), Structure("minecraft:ruined_portal", at=(24, 0, 24))],
        food=FoodCfg(count=3, respawn=True),
        smell=SmellCfg(decay_length=8),
    )
    mc.reset(scene=scene, agents=[agent("worm")])

Each scene runs in its own level on the server. The world is generated (or the arena built) once and then restored
from a snapshot on every reset with the same world and region, so resets are exact and fast after the first.

Coordinates: positions given here (``at``, and ``agent(pos=...)``) are relative to the region's min corner in x and
z; y is absolute (or use ``on_surface``). An arena's region starts at x = z = 0 with its floor surface at y = 64, so
arena coordinates are plain world coordinates. Observations are absolute; :func:`relative` converts them.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal

from neurogenesis.mc.v1 import common_pb2, control_pb2, scene_pb2

Dimension = Literal["overworld", "nether", "end"]
GameModeName = Literal["survival", "adventure", "creative", "spectator"]

_DIMENSIONS = {
    "overworld": scene_pb2.DIMENSION_OVERWORLD,
    "nether": scene_pb2.DIMENSION_NETHER,
    "end": scene_pb2.DIMENSION_END,
}
_DIFFICULTIES = {
    "normal": scene_pb2.DIFFICULTY_NORMAL,
    "peaceful": scene_pb2.DIFFICULTY_PEACEFUL,
    "easy": scene_pb2.DIFFICULTY_EASY,
    "hard": scene_pb2.DIFFICULTY_HARD,
}
_WEATHER = {"clear": scene_pb2.WEATHER_CLEAR, "rain": scene_pb2.WEATHER_RAIN, "thunder": scene_pb2.WEATHER_THUNDER}
_ROTATIONS = {
    "none": scene_pb2.ROTATION_NONE,
    "cw90": scene_pb2.ROTATION_CLOCKWISE_90,
    "180": scene_pb2.ROTATION_180,
    "ccw90": scene_pb2.ROTATION_COUNTERCLOCKWISE_90,
    "random": scene_pb2.ROTATION_RANDOM,
}


_GAME_MODES = {name: scene_pb2.GameMode.Value(f"GAME_MODE_{name.upper()}")
               for name in ("survival", "adventure", "creative", "spectator")}


def _lookup(table: dict, key: str, what: str) -> int:
    try:
        return table[key]
    except KeyError:
        raise ValueError(f"unknown {what} {key!r}; valid: {sorted(table)}") from None


def game_mode(name: str) -> int:
    """GameMode enum value for "survival", "adventure", "creative" or "spectator"."""
    return _lookup(_GAME_MODES, name, "game mode")


# ---------------------------------------------------------------------------------------------------------- worlds


@dataclass
class ArenaCfg:
    """A walled rectangle on a flat floor in an empty level (debugging, analysis, demos)."""

    size: tuple[int, int] = (32, 32)
    wall_height: int = 3
    floor: str = "minecraft:grass_block"
    wall: str = "minecraft:stone_bricks"

    def to_proto(self) -> scene_pb2.ArenaScene:
        return scene_pb2.ArenaScene(size_x=self.size[0], size_z=self.size[1], wall_height=self.wall_height,
                                    floor_block=self.floor, wall_block=self.wall)


@dataclass
class GeneratedCfg:
    """Vanilla terrain from a seed, as in a new single-player world.

    ``preset``: "minecraft:normal", "minecraft:large_biomes", "minecraft:amplified", "minecraft:single_biome_surface"
    or "minecraft:flat". ``structures`` generates villages, ruined portals, ... as part of the terrain.
    """

    seed: int = 0
    dimension: Dimension = "overworld"
    preset: str = "minecraft:normal"
    structures: bool = False

    def to_proto(self) -> scene_pb2.GeneratedScene:
        return scene_pb2.GeneratedScene(seed=self.seed, dimension=_lookup(_DIMENSIONS, self.dimension, "dimension"),
                                        preset=self.preset, structures=self.structures)


@dataclass
class RegionCfg:
    """The play area of a generated world; the level's world border keeps agents inside it."""

    center: tuple[int, int] = (0, 0)
    size: tuple[int, int] = (64, 64)

    def to_proto(self) -> scene_pb2.Region:
        return scene_pb2.Region(center_x=self.center[0], center_z=self.center[1],
                                size_x=self.size[0], size_z=self.size[1])


@dataclass
class RulesCfg:
    """World rules; the defaults give a static, quiet world (noon, clear, no natural mob spawning)."""

    time_of_day: int = 6000
    daylight_cycle: bool = False
    weather: Literal["clear", "rain", "thunder"] = "clear"
    weather_cycle: bool = False
    spawn_mobs: bool = False
    difficulty: Literal["normal", "peaceful", "easy", "hard"] = "normal"

    def to_proto(self) -> scene_pb2.WorldRules:
        return scene_pb2.WorldRules(
            time_of_day=self.time_of_day, daylight_cycle=self.daylight_cycle,
            weather=_lookup(_WEATHER, self.weather, "weather"), weather_cycle=self.weather_cycle,
            spawn_mobs=self.spawn_mobs, difficulty=_lookup(_DIFFICULTIES, self.difficulty, "difficulty"),
        )


# ---------------------------------------------------------------------------------------------------------- assets


@dataclass
class _Asset:
    """Where an asset goes: ``at`` (x, y, z) with x/z relative to the region (``on_surface`` replaces y by the ground
    height), or, without ``at``, ``count`` random standable spots at least ``min_dist`` from explicit agent spawns
    and earlier random assets."""

    at: tuple[float, float, float] | None = field(default=None, kw_only=True)
    on_surface: bool = field(default=False, kw_only=True)
    count: int = field(default=1, kw_only=True)
    min_dist: float = field(default=0.0, kw_only=True)

    def _placement(self) -> scene_pb2.Placement:
        p = scene_pb2.Placement(on_surface=self.on_surface, count=self.count, min_dist=self.min_dist)
        if self.at is not None:
            p.at.CopyFrom(common_pb2.Vec3d(x=self.at[0], y=self.at[1], z=self.at[2]))
        return p

    def to_proto(self) -> scene_pb2.Asset:
        raise NotImplementedError


@dataclass
class Box(_Asset):
    """A cuboid of one block, min corner at the placement point (walls, pillars, platforms; air digs pits)."""

    block: str
    size: tuple[int, int, int] = (1, 1, 1)
    hollow: bool = False

    def to_proto(self) -> scene_pb2.Asset:
        box = scene_pb2.BoxAsset(block=self.block, size=common_pb2.Vec3i(x=self.size[0], y=self.size[1], z=self.size[2]),
                                 hollow=self.hollow)
        return scene_pb2.Asset(box=box, placement=self._placement())


@dataclass
class Feature(_Asset):
    """A configured feature, as with /place feature: "minecraft:oak", "minecraft:fancy_oak", "minecraft:lake_lava", ...
    A feature can refuse a spot (e.g. a tree on stone); EpisodeInfo.assets_failed counts those."""

    id: str

    def to_proto(self) -> scene_pb2.Asset:
        return scene_pb2.Asset(feature=scene_pb2.FeatureAsset(id=self.id), placement=self._placement())


@dataclass
class Structure(_Asset):
    """A structure, as with /place structure: "minecraft:village_plains", "minecraft:ruined_portal" (an incomplete
    nether portal), "minecraft:desert_pyramid", ... It is generated in the chunk of the placement point."""

    id: str

    def to_proto(self) -> scene_pb2.Asset:
        return scene_pb2.Asset(structure=scene_pb2.StructureAsset(id=self.id), placement=self._placement())


@dataclass
class Template(_Asset):
    """A structure template (.nbt, built in game with structure blocks), e.g. "neurogenesis:wall_with_gap".
    ``rotation``: "none", "cw90", "180", "ccw90" or "random"."""

    id: str
    rotation: str = "none"

    def to_proto(self) -> scene_pb2.Asset:
        t = scene_pb2.TemplateAsset(id=self.id, rotation=_lookup(_ROTATIONS, self.rotation, "rotation"))
        return scene_pb2.Asset(template=t, placement=self._placement())


@dataclass
class Entity(_Asset):
    """An entity, e.g. "minecraft:cow"."""

    id: str

    def to_proto(self) -> scene_pb2.Asset:
        return scene_pb2.Asset(entity=scene_pb2.EntityAsset(id=self.id), placement=self._placement())


# ---------------------------------------------------------------------------------------------------- food, smell


@dataclass
class FoodCfg:
    """Food on random standable spots in the region: item entities (picked up by walking over them) or blocks."""

    id: str = "minecraft:apple"
    count: int = 0
    blocks: bool = False
    min_dist: float = 0.0
    respawn: bool = False
    respawn_delay: int = 0

    def to_proto(self) -> scene_pb2.FoodConfig:
        kind = scene_pb2.FoodConfig.KIND_BLOCK if self.blocks else scene_pb2.FoodConfig.KIND_ITEM
        return scene_pb2.FoodConfig(kind=kind, id=self.id, count=self.count, min_dist=self.min_dist,
                                    respawn=self.respawn, respawn_delay=self.respawn_delay)


@dataclass
class SmellCfg:
    """Smell emitted by food: 3-D diffusion through the air of the region (solid blocks stop it, so walls block it
    unless there is a way around). ``decay_length`` (blocks) sets how far it reaches and overrides ``decay``.

    Every number must be > 0: the server reads 0 as "use the default", so it is refused here rather than silently
    replaced. ``decay`` must be at most 0.99 (the server's cap; a short ``decay_length`` is capped there too).
    """

    diffusion: float = 0.2
    decay: float = 0.01
    decay_length: float | None = None
    emission: float = 1.0
    prewarm_ticks: int = 400
    band_height: int = 4
    antenna_lateral: float = 0.3
    antenna_forward: float = 0.3

    def to_proto(self) -> scene_pb2.SmellConfig:
        for name in ("diffusion", "decay", "emission", "prewarm_ticks", "band_height", "antenna_lateral",
                     "antenna_forward", "decay_length"):
            value = getattr(self, name)
            if value is not None and value <= 0:
                raise ValueError(f"SmellCfg.{name} must be > 0 (the server reads 0 as its default), got {value}")
        if self.decay > 0.99:
            raise ValueError(f"SmellCfg.decay must be at most 0.99 (the server's cap), got {self.decay}")
        return scene_pb2.SmellConfig(
            enabled=True, diffusion=self.diffusion, decay=self.decay, decay_length=self.decay_length or 0.0,
            emission=self.emission, prewarm_ticks=self.prewarm_ticks, band_height=self.band_height,
            antenna_lateral=self.antenna_lateral, antenna_forward=self.antenna_forward,
        )


# ---------------------------------------------------------------------------------------------------------- scene


@dataclass
class SceneCfg:
    """Everything an episode runs in. ``region`` only applies to generated worlds (an arena's region is its floor)."""

    world: ArenaCfg | GeneratedCfg = field(default_factory=ArenaCfg)
    region: RegionCfg = field(default_factory=RegionCfg)
    rules: RulesCfg = field(default_factory=RulesCfg)
    game_mode: GameModeName = "survival"
    assets: Sequence[_Asset] = ()
    food: FoodCfg | None = None
    smell: SmellCfg | None = None

    def to_proto(self) -> scene_pb2.SceneConfig:
        s = scene_pb2.SceneConfig(rules=self.rules.to_proto(), game_mode=game_mode(self.game_mode))
        if isinstance(self.world, GeneratedCfg):
            s.generated.CopyFrom(self.world.to_proto())
            s.region.CopyFrom(self.region.to_proto())
        else:
            s.arena.CopyFrom(self.world.to_proto())
        for asset in self.assets:
            s.assets.append(asset.to_proto())
        if self.food is not None:
            s.food.CopyFrom(self.food.to_proto())
        if self.smell is not None:
            s.smell.CopyFrom(self.smell.to_proto())
        return s


def relative(pos, episode: control_pb2.EpisodeInfo) -> tuple[float, float, float]:
    """An absolute position (e.g. ``AgentObs.pos``) in region coordinates (x, z from the region's min corner)."""
    return pos.x - episode.region_min_x, pos.y, pos.z - episode.region_min_z
