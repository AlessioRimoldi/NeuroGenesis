"""Per-agent state as numpy arrays (one row per agent), converted once per step from the server's StepResult."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from neurogenesis.mc.v1 import control_pb2

FIELDS =  {
    "alive": ((), np.bool_),
    "terminated": ((), np.bool_),
    "truncated" : ((), np.bool_),
    "pos": ((3,), np.float64),
    "rel_pos": ((3,), np.float64),
    "vel": ((3,), np.float32),
    "yaw": ((), np.float32),
    "pitch": ((), np.float32),
    "on_ground": ((), np.bool_),
    "in_water": ((), np.bool_),
    "crouching": ((), np.bool_),
    "sprinting": ((), np.bool_),
    "using_item": ((), np.bool_),
    "health": ((), np.float32),
    "saturation": ((), np.float32),
    "food": ((), np.int32),
    "air": ((), np.int32),
    "smell": ((2,), np.float32),                # left, right
    "crosshair_type": ((), np.int32),
    "crosshair_block": ((), np.int32),
    "crosshair_entity_type": ((), np.int32),
    "crosshair_face": ((), np.int32),
    "crosshair_dist": ((), np.float32),
    "crosshair_pos": ((3,), np.int32),
    "inv_item": ((41,), np.int32),              # 41 inventory slots
    "inv_count": ((41,), np.int32),
    "inv_durability": ((41,), np.float32),
    "selected_slot": ((), np.int32),
    "container_open": ((), np.bool_),
    "menu_type": ((), np.int32),
    "event_count": (("n_event_types",), np.int32),
    "event_amount": (("n_event_types",), np.float32),
    "craftable": (("n_recipes",), np.bool_),
    # ev_agent, ev_type, ev_item, ev_value are not here: they are one flat list over all agents, not one row per agent
}

BY_HAND = [
            "pos", "vel", "rel_pos", "smell", 
            "crosshair_type", "crosshair_block", "crosshair_entity_type", 
            "crosshair_face", "crosshair_dist", "crosshair_pos",
            "container_open", "menu_type", "craftable",
            "event_count", "event_amount", "ev_agent", "ev_type",
            "ev_item", "ev_value"
            ]
SIMPLE = [ n for n in FIELDS if n not in BY_HAND]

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
    crosshair_type: NDArray[np.int32]  # Whether the agent is looking at nothing, entity or block
    crosshair_block: NDArray[np.int32] # Block type
    crosshair_entity_type: NDArray[np.int32]
    crosshair_face: NDArray[np.int32]
    crosshair_dist: NDArray[np.float32]
    crosshair_pos: NDArray[np.int32] # block position in world coordinates, careful to pass it to the agent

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
    def zeros(cls, sizes: dict) -> "Frame":
        def m(shape, dtype):
            return np.zeros((sizes["n"], *(sizes[d] if isinstance(d, str) else d for d in shape)), dtype=dtype)
                
        filled = cls(
            **{name: m(shape, dtype) for name, (shape, dtype) in FIELDS.items()},
            ev_agent = np.empty(0, np.int32),
            ev_type = np.empty(0, np.int32),
            ev_item = np.empty(0, np.int32),
            ev_value = np.empty(0, np.float32)
        )
        return filled

    def fill(self, result: control_pb2.StepResult, episode: control_pb2.EpisodeInfo):

        self.event_count[:] = 0
        self.event_amount[:] = 0
        ev_agent, ev_value, ev_item, ev_type = [], [], [], []
        self.craftable[:] = False

        if len(result.obs) != self.alive.shape[0]: 
            raise ValueError(f"result.obs has length {len(result.obs)}, expected {self.alive.shape[0]}")

        self.has_smell = len(result.obs) > 0 and result.obs[0].HasField("smell")  # per scene: the same for every agent
        for i, obs in enumerate(result.obs):
            if obs.agent_id != i:
                 raise ValueError(f"result.obs[{i}] has agent_id {obs.agent_id}, expected {i}: Frame rows must be in agent_id order")
            for name in SIMPLE: 
                    getattr(self, name)[i] = getattr(obs, name)
            self.pos[i] = (obs.pos.x, obs.pos.y, obs.pos.z)
            self.vel[i] = (obs.vel.x, obs.vel.y, obs.vel.z)
            self.rel_pos[i] = (obs.pos.x - episode.region_min_x,
                               obs.pos.y,
                               obs.pos.z - episode.region_min_z)
            self.smell[i] = (obs.smell.left, obs.smell.right)
            self.crosshair_block[i] = obs.crosshair.block_id
            self.crosshair_dist[i] = obs.crosshair.distance
            self.crosshair_entity_type[i] = obs.crosshair.entity_type
            self.crosshair_face[i] = obs.crosshair.face
            self.crosshair_pos[i] = (obs.crosshair.block_pos.x, 
                                     obs.crosshair.block_pos.y,
                                     obs.crosshair.block_pos.z
            )
            self.crosshair_type[i] = obs.crosshair.type
            self.container_open[i] = obs.container.open
            self.menu_type[i] = obs.container.menu_type
            self.craftable[i, list(obs.craftable)] = True
            for e in obs.events:
                self.event_count[i, e.type] += 1 
                self.event_amount[i, e.type] += e.amount 
                ev_agent.append(i)
                ev_type.append(e.type)
                ev_value.append(e.amount)
                ev_item.append(e.item_id)
        self.ev_value = np.array(ev_value, dtype=np.float32)
        self.ev_type = np.array(ev_type, dtype=np.int32)
        self.ev_agent = np.array(ev_agent, dtype=np.int32)  
        self.ev_item = np.array(ev_item, dtype=np.int32) 
        self.episode_tick = result.episode_tick
        self.server_step_us = result.server_step_us


        