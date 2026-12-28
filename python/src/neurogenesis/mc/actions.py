"""Helpers to build agent actions without touching protobuf directly (agent configs: agent.py, scenes: scene.py)."""

from __future__ import annotations

from collections.abc import Iterable, Mapping

from neurogenesis.mc.v1 import action_pb2

#: Held keys, in a fixed order (handy for MultiBinary action spaces).
KEYS = ("forward", "back", "left", "right", "jump", "sneak", "sprint", "attack", "use")

INVENTORY = {
    None: action_pb2.INVENTORY_NONE,
    "open": action_pb2.INVENTORY_OPEN,
    "close": action_pb2.INVENTORY_CLOSE,
    "toggle": action_pb2.INVENTORY_TOGGLE,
}

CLICK_MODES = {
    "pickup": action_pb2.CLICK_PICKUP,
    "quick_move": action_pb2.CLICK_QUICK_MOVE,
    "swap": action_pb2.CLICK_SWAP,
    "clone": action_pb2.CLICK_CLONE,
    "throw": action_pb2.CLICK_THROW,
    "quick_craft": action_pb2.CLICK_QUICK_CRAFT,
    "pickup_all": action_pb2.CLICK_PICKUP_ALL,
}


def _lookup(table: dict, key, what: str) -> int:
    try:
        return table[key]
    except KeyError:
        raise ValueError(f"unknown {what} {key!r}; valid: {sorted(table, key=str)}") from None


def action(
    agent_id: int,
    keys: Iterable[str] | Mapping[str, bool] = (),
    *,
    camera: tuple[float, float] = (0.0, 0.0),
    hotbar: int = 0,
    drop: bool = False,
    drop_stack: bool = False,
    swap_hands: bool = False,
    inventory: str | None = None,
    clicks: Iterable[tuple[int, int] | tuple[int, int, str]] = (),
    recipes: Iterable[int | tuple[int, bool]] = (),
) -> action_pb2.AgentAction:
    """Builds an AgentAction.

    ``keys`` are held for every tick of the step (names from :data:`KEYS`); ``camera`` is (dyaw, dpitch) in
    degrees, the turn over the whole step, spread evenly over its ticks; ``clicks`` are (slot, button[, mode])
    applied in the open container screen; ``recipes`` are recipe display ids (or (id, max) pairs) placed with the
    recipe book before the clicks.
    """
    held = {k for k, v in keys.items() if v} if isinstance(keys, Mapping) else set(keys)
    unknown = held - set(KEYS)
    if unknown:
        raise ValueError(f"unknown keys {sorted(unknown)}; valid keys: {KEYS}")
    a = action_pb2.AgentAction(
        agent_id=agent_id,
        camera_dyaw=camera[0],
        camera_dpitch=camera[1],
        hotbar=hotbar,
        drop=drop,
        drop_stack=drop_stack,
        swap_hands=swap_hands,
        inventory=_lookup(INVENTORY, inventory, "inventory action"),
        **{k: True for k in held},
    )
    for click in clicks:
        slot, button, *mode = click
        a.clicks.add(slot=slot, button=button, mode=_lookup(CLICK_MODES, mode[0] if mode else "pickup", "click mode"))
    for recipe in recipes:
        rid, use_max = (recipe, False) if isinstance(recipe, int) else recipe
        a.recipes.add(recipe=rid, max=use_max)
    return a

