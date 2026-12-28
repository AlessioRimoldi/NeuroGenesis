"""Agent configs: who takes part in an episode, declared as a dataclass (the agent counterpart of scene.py).

An :class:`AgentCfg` says where an agent spawns and with what body and items; ``McClient.reset`` takes a list of them::

    from neurogenesis.mc.agent import AgentCfg

    worms = [AgentCfg(f"worm{i}", food=10) for i in range(3)]          # random standable spots
    mc.reset(scene=scene, agents=worms)

:func:`agent` is a shortcut that returns the protobuf ``AgentConfig`` directly.

Being plain dataclasses, configs are easy to vary before a reset, e.g. ``dataclasses.replace(cfg, food=6)``.
Coordinates follow the scene's conventions (see scene.py): ``pos`` x and z are relative to the region's min corner,
y is absolute (or ``on_surface`` puts the agent on the ground).
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Literal

from neurogenesis.mc.scene import GameModeName, game_mode
from neurogenesis.mc.v1 import common_pb2, scene_pb2

RecipesName = Literal["all", "vanilla"]

_RECIPES = {"all": scene_pb2.RECIPES_ALL, "vanilla": scene_pb2.RECIPES_VANILLA}

#: An inventory entry: (item_id, count) goes to the first free slot, (item_id, count, slot) to a given slot
#: (0-35 main with 0-8 hotbar, 36-39 armor, 40 offhand).
Item = tuple[str, int] | tuple[str, int, int]


@dataclass
class AgentCfg:
    """One agent of an episode. Fields left as None take the server's defaults.

    ``name``: unique, 1-16 characters of [A-Za-z0-9_]. ``pos``: (x, y, z) spawn point, default a random standable
    spot in the region (at least 1.5 blocks from other agents). ``yaw``: default random. ``health`` (default 20) and
    ``food`` (hunger bar, 0-20, default 20). ``inventory``: :data:`Item` entries. ``respawn_on_death``: True respawns
    the agent at once at a random standable spot in the region (random yaw, full health, empty inventory); False makes
    death terminal until the next reset. ``game_mode``: default the scene's. ``recipes``: ``"all"`` unlocks every recipe
    each episode, ``"vanilla"`` none at start (unlocked by vanilla advancements as ingredients are obtained).
    """

    name: str
    pos: tuple[float, float, float] | None = None
    on_surface: bool = False
    yaw: float | None = None
    health: float | None = None
    food: int | None = None
    inventory: Sequence[Item] = ()
    respawn_on_death: bool = False
    game_mode: GameModeName | None = None
    recipes: RecipesName = "all"

    def to_proto(self) -> scene_pb2.AgentConfig:
        if self.recipes not in _RECIPES:
            raise ValueError(f"unknown recipes {self.recipes!r}; valid: {sorted(_RECIPES)}")
        cfg = scene_pb2.AgentConfig(
            name=self.name,
            on_surface=self.on_surface,
            respawn_on_death=self.respawn_on_death,
            recipes=_RECIPES[self.recipes],
        )
        if self.pos is not None:
            cfg.spawn_pos.CopyFrom(common_pb2.Vec3d(x=self.pos[0], y=self.pos[1], z=self.pos[2]))
        if self.yaw is not None:
            cfg.spawn_yaw = self.yaw
        if self.health is not None:
            cfg.health = self.health
        if self.food is not None:
            cfg.food = self.food
        if self.game_mode is not None:
            cfg.game_mode = game_mode(self.game_mode)
        for item in self.inventory:
            item_id, count, *slot = item
            stack = cfg.inventory.add(id=item_id, count=count)
            if slot:   # unset: the first free slot (slot 0 is a real slot, so it is always sent when given)
                stack.slot = slot[0]
        return cfg


def agent(
    name: str,
    *,
    pos: tuple[float, float, float] | None = None,
    on_surface: bool = False,
    yaw: float | None = None,
    health: float | None = None,
    food: int | None = None,
    inventory: Iterable[Item] = (),
    respawn_on_death: bool = False,
    game_mode: GameModeName | None = None,
    recipes: RecipesName = "all",
) -> scene_pb2.AgentConfig:
    """Shortcut for ``AgentCfg(...).to_proto()``; see :class:`AgentCfg` for the fields."""
    return AgentCfg(name, pos=pos, on_surface=on_surface, yaw=yaw, health=health, food=food,
                    inventory=tuple(inventory), respawn_on_death=respawn_on_death, game_mode=game_mode,
                    recipes=recipes).to_proto()
