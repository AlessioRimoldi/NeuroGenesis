"""Manages McCLient lifecycle, converts protobuf to numpy"""
import copy
from dataclasses import dataclass, field

from collections.abc import Sequence

import numpy as np

from neurogenesis.mc.client import (McClient, 
                                    DEFAULT_PORT,
                                    DEFAULT_CLIENT_NAME,
                                    DEFAULT_CONNECTION_TIMEOUT,
                                    DEFAULT_HOST,
                                    DEFAULT_TIMEOUT)
from neurogenesis.mc.scene import SceneCfg
from neurogenesis.mc.agent import AgentCfg
from neurogenesis.envs.managers import ObservationCfg, ActionCfg, ObservationManager, ActionManager
from neurogenesis.envs.state import Frame
from neurogenesis.mc.v1 import observation_pb2

@dataclass
class EnvCfg:
    host: str = DEFAULT_HOST
    port: int = DEFAULT_PORT
    connection_timeout: float = DEFAULT_CONNECTION_TIMEOUT
    timeout: float | None = DEFAULT_TIMEOUT
    client_name: str = DEFAULT_CLIENT_NAME
    decimation: int = 10
    seed: int = 42
    craftable: bool = False
    settle_ticks: int = 10
    observations: ObservationCfg = field(default_factory=ObservationCfg)
    scene: SceneCfg = field(default_factory=SceneCfg)
    actions: ActionCfg = field(default_factory=ActionCfg)
    agents: Sequence[AgentCfg] = ()

class Env:
    def __init__(self, cfg: EnvCfg | None = None, client = None):
        # own copy: envs built from one (task) cfg must not share term objects or their state
        self.cfg = copy.deepcopy(cfg) if cfg is not None else EnvCfg()
        if not self.cfg.agents:
            raise ValueError("cfg.agents is empty: an env needs at least one agent")
        self.client = client if client is not None else McClient(
            host = self.cfg.host,
            port= self.cfg.port,
            connect_timeout=self.cfg.connection_timeout,
            timeout=self.cfg.timeout,
            client_name=self.cfg.client_name,
                               )
        self.sizes = {
            "n_recipes": len(self.client.spec.recipe_vocab),
            "n_event_types": len(observation_pb2.Event.Type.values()),
            "n": 0
        }
        self.prev_frame = Frame.zeros({**self.sizes, "n": 1}) 
        self.frame = Frame.zeros({**self.sizes, "n": 1})
        self.observation_manager = ObservationManager(self.cfg.observations, self)
        self.action_manager = ActionManager(self.cfg.actions, self)
        self.episode_length = 0
        self.episode = None  # EpisodeInfo of the current episode, from the last reset
        self.next_seed = self.cfg.seed
        self.rng = np.random.default_rng(self.cfg.seed)  # re-seeded with the episode's seed at every reset
    
    def  __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    @property
    def n_agents(self):
        return len(self.frame.alive)
    
    @property
    def step_dt(self):
        return self.cfg.decimation*0.05

    def reset(self,seed = None):
        # a given seed restarts the sequence: the resets after reset(seed=s) use s+1, s+2, ...
        seed = self.next_seed if seed is None else seed
        self.next_seed = seed + 1
        result = self.client.reset(
            seed=seed,
            scene=self.cfg.scene,
            agents = self.cfg.agents,
            settle_ticks=self.cfg.settle_ticks,
            craftable=self.cfg.craftable,
            max_episode_ticks=0,
            )
        self.episode = result.episode
        self.sizes["n"] = len(result.obs)
        self.frame = Frame.zeros(self.sizes)
        self.frame.fill(result, result.episode)
        self.prev_frame = Frame.zeros(self.sizes)
        self.prev_frame.fill(result, result.episode)
        self.episode_length = 0
        self.rng = np.random.default_rng(seed)
        self.observation_manager.reset()
        return self.observation_manager.compute(), {}
        
    def check_reset(self):
        if self.episode is None:
            raise RuntimeError("call reset() before step()")

    def step(self, actions):
        self.check_reset()
        msgs = self.action_manager.process(actions)
        result = self.client.step(msgs, ticks=self.cfg.decimation)
        self.frame, self.prev_frame = self.prev_frame, self.frame
        self.frame.fill(result, self.episode)
        self.episode_length += 1
        return self.observation_manager.compute(), {}

    def close(self):
        self.client.close()

