from dataclasses import dataclass, field
import math
import numpy as np

from neurogenesis.envs.core import EnvCfg, Env
from neurogenesis.envs.managers import (RewardCfg,
                                        RewardManager,
                                        TerminationCfg,
                                        TerminationManager
                                        )
from neurogenesis.mc.v1.observation_pb2 import Event

@dataclass
class RLEnvCfg(EnvCfg):
    rewards: RewardCfg = field(default_factory=RewardCfg)
    terminations: TerminationCfg = field(default_factory=TerminationCfg)
    episode_length_s: float = 60.0

class RLEnv(Env):
    def __init__(self, cfg: RLEnvCfg | None = None, client = None):
        cfg = cfg or RLEnvCfg()
        super().__init__(cfg, client)
        self.reward_manager = RewardManager(self.cfg.rewards, self)
        self.termination_manager = TerminationManager(self.cfg.terminations, self)
        self.max_episode_length = math.ceil(self.cfg.episode_length_s/self.step_dt)
        self.active = np.ones(self.n_agents, dtype=bool)

    def step(self, actions):
        self.check_reset()
        info = {}
        masked_actions = np.array(actions, dtype=np.float32)
        masked_actions[~self.active] = 0.0 
        obs, _ = super().step(masked_actions)
        rewards = self.reward_manager.compute(self.active)
        terminated, truncated = self.termination_manager.compute()
        terminated = (terminated | self.frame.terminated) & self.active
        truncated = truncated & self.active
        ended = terminated | truncated
        if ended.any():
            info["episode"] = self.reward_manager.reset(ended)
            self.observation_manager.reset(ended)
        died_this_step = self.frame.event_count[:, Event.DEATH] > 0
        respawned = ended & died_this_step & self.frame.alive
        self.active = self.active &(~ended | respawned)
        if not self.active.any():
            info["final_obs"] = obs
            obs, _ = self.reset()
        info["active"] = self.active.copy()
        return (obs, rewards, terminated, truncated, info)
    
    def reset(self, seed=None):
        obs, _ = super().reset(seed)
        self.active = np.ones(self.n_agents, dtype=bool)
        self.reward_manager.reset()
        return obs, {"active": self.active.copy()}