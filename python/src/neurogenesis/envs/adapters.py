import gymnasium
from gymnasium.spaces import Dict
from pettingzoo import ParallelEnv
import numpy as np

from neurogenesis.envs.rl_env import RLEnv


def row(obs, i):
    """Agent i's observation, copied; dict groups (and dicts of groups) keep their keys."""
    if isinstance(obs, dict):
        return {key: row(value, i) for key, value in obs.items()}
    return np.array(obs[i], copy=True)  # an array even for one value per agent (obs[i] alone is a numpy scalar)


class GymnasiumAdapter(gymnasium.Env):
    metadata = {"render_modes": []}
    render_mode = None

    def __init__(self, env: RLEnv, group ="policy"):
        self.env = env
        # cfg, not n_agents: before the first reset the frame is a one-agent placeholder
        if len(env.cfg.agents) != 1:
            raise ValueError(f"Gymnasium needs exactly one agent, env has {len(env.cfg.agents)}")
        self.group = group
        self.action_space = env.action_manager.space
        self.observation_space = env.observation_manager.spaces[self.group] if self.group is not None else Dict(env.observation_manager.spaces, sort_keys=False)
        self.pending_obs = None  # first obs of the episode the RLEnv auto-reset into

    def pick(self, obs):
        """The group's observation (all groups for group=None) of the only agent."""
        return row(obs if self.group is None else obs[self.group], 0)

    def step(self, action):
        action = np.asarray(action, dtype=np.float32).reshape(1, -1)
        (obs, rewards, terminated, truncated, info) = self.env.step(action)
        if "final_obs" in info:
            self.pending_obs, obs = obs, info["final_obs"]
        out = {}
        if "episode" in info:
            out["episode"] = {term: float(v[0]) for term, v in info["episode"].items()}
        return self.pick(obs), float(rewards[0]), bool(terminated[0]), bool(truncated[0]), out

    def reset(self, *, seed = None, options = None):
        super().reset(seed=seed)
        if seed is None and self.pending_obs is not None:
            obs = self.pending_obs
        else:
            obs, _ = self.env.reset(seed=seed)
        self.pending_obs = None
        return self.pick(obs), {}

    def close(self):
        self.env.close()


class PettingZooAdapter(ParallelEnv):
    metadata = {"name": "neurogenesis", "render_modes": []}

    def __init__(self, env: RLEnv, group="policy"):
        self.env = env
        self.group = group
        self.possible_agents = [agent.name for agent in env.cfg.agents]
        self.ntoi = {name: i for i, name in enumerate(self.possible_agents)}
        # built once: parallel_api_test wants the same space object on every call
        self._observation_space = env.observation_manager.spaces[self.group] if self.group is not None else Dict(env.observation_manager.spaces, sort_keys=False)
        self._action_space = env.action_manager.space
        self.agents = []
        self.pending_obs = None  # first obs of the episode the RLEnv auto-reset into

    def observation_space(self, agent):
        return self._observation_space

    def action_space(self, agent):
        return self._action_space

    def pick(self, obs, name):
        """The group's observation (all groups for group=None) of the named agent."""
        return row(obs if self.group is None else obs[self.group], self.ntoi[name])

    def reset(self, seed=None, options=None):
        if seed is None and self.pending_obs is not None:
            obs = self.pending_obs
        else:
            obs, _ = self.env.reset(seed=seed)
        self.pending_obs = None
        self.agents = self.possible_agents.copy()
        return {name: self.pick(obs, name) for name in self.agents}, {name: {} for name in self.agents}

    def step(self, actions):
        act = np.zeros((len(self.possible_agents), self.env.action_manager.dim), dtype=np.float32)
        for name, action in actions.items():
            i = self.ntoi[name]  # KeyError for an unknown agent
            if name in self.agents:  # agents that left send zeros
                act[i] = action
        (obs, rewards, terminated, truncated, info) = self.env.step(act)
        if "final_obs" in info:
            self.pending_obs, obs = obs, info["final_obs"]

        live = self.agents
        out_obs = {name: self.pick(obs, name) for name in live}
        out_rewards = {name: float(rewards[self.ntoi[name]]) for name in live}
        out_terminated = {name: bool(terminated[self.ntoi[name]]) for name in live}
        out_truncated = {name: bool(truncated[self.ntoi[name]]) for name in live}
        out_infos = {name: {} for name in live}

        # info["episode"] holds one entry per ended agent, in agent order: the k-th ended agent gets entry k
        ended = np.flatnonzero(terminated | truncated)
        for k, i in enumerate(ended):
            name = self.possible_agents[i]
            if name in out_infos:
                out_infos[name]["episode"] = {term: float(v[k]) for term, v in info["episode"].items()}

        # every agent that ended leaves for good, respawned ones too: PettingZoo never revives an agent
        self.agents = [name for name in live if not (out_terminated[name] or out_truncated[name])]
        return out_obs, out_rewards, out_terminated, out_truncated, out_infos

    def close(self):
        self.env.close()
