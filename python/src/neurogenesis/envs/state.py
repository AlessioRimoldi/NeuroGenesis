"""Per-agent state as numpy arrays (one row per agent), converted once per step from the server's StepResult."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from neurogenesis.mc.v1 import control_pb2


@dataclass
class Frame:
    # Status
    alive: NDArray[np.bool_]
    terminated: NDArray[np.bool_]
    truncated: NDArray[np.bool_]

    # Body
    pos: NDArray[np.float64]
    rel_pos: NDArray[np.float64]
    vel: NDArray[np.float32]
    yaw: NDArray[np.float32]
    pitch: NDArray[np.float32]
    on_ground: NDArray[np.bool_]
    in_water: NDArray[np.bool_]
    crouching: NDArray[np.bool_]
    sprinting: NDArray[np.bool_]
    using_item: NDArray[np.bool_]

    # Needs
    health: NDArray[np.float32]
    saturation: NDArray[np.float32]
    food: NDArray[np.int32]
    air: NDArray[np.int32]

    # Senses
    smell: NDArray[np.float32]
    crosshair_type: NDArray[np.int32]
    crosshair_block: NDArray[np.int32]
    crosshair_entity: NDArray[np.int32]
    crosshair_face: NDArray[np.int32]
    crosshair_dist: NDArray[np.float32]
    crosshair_pos: NDArray[np.int32]

    # Inventory
    inv_item: NDArray[np.int32]
    inv_count: NDArray[np.int32]
    inv_durability: NDArray[np.float32]
    selected_slot: NDArray[np.int32]
    container_open: NDArray[np.bool_]
    menu_type: NDArray[np.int32]

    # Events (this step): per type, and the raw list (E events, E changes every step)
    event_count: NDArray[np.int32]
    event_amount: NDArray[np.float32]
    ev_agent: NDArray[np.int32]
    ev_type: NDArray[np.int32]
    ev_item: NDArray[np.int32]
    ev_value: NDArray[np.float32]

    # Crafting
    craftable: NDArray[np.bool_]

    # Scalars for this step (fields with defaults must come last in a dataclass)
    episode_tick: int = 0
    server_step_us: int = 0
    has_smell: bool = False

    @classmethod
    def zeros(cls, n: int, n_recipes: int, n_event_types: int) -> "Frame":
        def b(*shape):
            return np.zeros(shape, dtype=np.bool_)

        def i(*shape):
            return np.zeros(shape, dtype=np.int32)

        def f(*shape):
            return np.zeros(shape, dtype=np.float32)

        return cls(
            alive=b(n),
            terminated=b(n),
            truncated=b(n),
            pos=np.zeros((n, 3), dtype=np.float64),
            rel_pos=np.zeros((n, 3), dtype=np.float64),
            vel=f(n, 3),
            yaw=f(n),
            pitch=f(n),
            on_ground=b(n),
            in_water=b(n),
            crouching=b(n),
            sprinting=b(n),
            using_item=b(n),
            health=f(n),
            saturation=f(n),
            food=i(n),
            air=i(n),
            smell=f(n, 2),
            crosshair_type=i(n),
            crosshair_block=i(n),
            crosshair_entity=i(n),
            crosshair_face=i(n),
            crosshair_dist=f(n),
            crosshair_pos=i(n, 3),
            inv_item=i(n, 41),
            inv_count=i(n, 41),
            inv_durability=f(n, 41),
            selected_slot=i(n),
            container_open=b(n),
            menu_type=i(n),
            event_count=i(n, n_event_types),
            event_amount=f(n, n_event_types),
            ev_agent=i(0),
            ev_type=i(0),
            ev_item=i(0),
            ev_value=f(0),
            craftable=b(n, n_recipes),
        )

    def fill(self, result: control_pb2.StepResult, episode: control_pb2.EpisodeInfo):

        assert len(result.obs) == self.alive.shape[0], ValueError(f"Error: result.obs has length {len(result.obs)}, expected {self.alive.shape[0]}")

        