from dataclasses import dataclass, field
from typing import Callable

from gymnasium.spaces import Box, Dict
import numpy as np

from neurogenesis.mc.v1.action_pb2 import AgentAction

@dataclass
class ObsTerm:
    func: Callable
    params: dict = field(default_factory=dict)
    noise: Callable | None = None
    clip: tuple[float, float] | None = None
    scale: float = 1.0

    def __post_init__(self):
        if self.scale <= 0:
            raise ValueError(f"Scale must be positive, scale: {self.scale} was passed")
@dataclass
class ObsGroup:
    terms: dict[str, ObsTerm]
    concatenate: bool = True
    noisy: bool = False

@dataclass
class ObservationCfg:
    groups: dict[str, ObsGroup] = field(default_factory=dict)

class ObservationManager:
    def __init__(self, cfg: ObservationCfg, env):
        self.cfg = cfg
        self.env = env
        self.spaces = {}
        self.term_spaces = {}
        for group_name, group in self.cfg.groups.items():
            boxes = {}
            for term_name, term in group.terms.items():
                out = term.func(self.env, **term.params)
                per_agent_shape = out.shape[1:]
                clip = (-np.inf, np.inf) if term.clip is None else term.clip
                low, high = clip[0]*term.scale, clip[1]*term.scale
                boxes[term_name] = Box(low, high, shape = per_agent_shape, dtype=np.float32)
            self.term_spaces[group_name] = boxes
            if group.concatenate:
                if [b.high.ravel() for b in boxes.values()] == []:
                    raise ValueError(f"Empty group in concatenation for {group_name}")
                low = np.concatenate([b.low.ravel() for b in boxes.values()])
                high = np.concatenate([b.high.ravel() for b in boxes.values()])
                self.spaces[group_name] = Box(low, high, dtype=np.float32)
            else:
                self.spaces[group_name] = Dict(boxes, sort_keys=False)

    def compute(self):
        group_out = {}
        for group_name, group in self.cfg.groups.items():
            terms_out = {}
            for term_name, term in group.terms.items():
                out = term.func(self.env, **term.params)
                out = np.array(out, dtype=np.float32)
                if group.noisy and term.noise:
                    out = term.noise(out, self.env.rng)
                    out = np.array(out, dtype=np.float32)
                if term.clip is not None:
                    np.clip(out, *term.clip, out = out)
                out *= term.scale
                terms_out[term_name] = out
            if group.concatenate:
                group_out[group_name] = np.concatenate([o.reshape(self.env.n_agents, -1) for o in terms_out.values()], axis=1)
            else:
                group_out[group_name] = terms_out
        return group_out

    def reset(self, agents=None):
        """Starts terms and noise with state (objects with a reset(agents) method, e.g. a history) over.

        agents: None for every agent, else a bool mask or indices. Plain functions have no state and are skipped.
        Returns {}: nothing to log, like the other managers' reset.
        """
        for group in self.cfg.groups.values():
            for term in group.terms.values():
                for part in (term.func, term.noise):
                    if hasattr(part, "reset"):
                        part.reset(agents)
        return {}

@dataclass
class ActTerm:
    func: Callable
    dim: int = 1
    params: dict = field(default_factory=dict)
    clip: tuple[float, float] | None = None
    scale: float = 1.0

    def __post_init__(self):
        if self.scale <= 0:
            raise ValueError(f"Scale must be positive, scale: {self.scale} was passed")
        if self.dim < 1:
            raise ValueError(f"Dimension cannot be < 1, dim: {self.dim} was passed")

@dataclass
class ActionCfg:
    terms: dict[str, ActTerm] = field(default_factory = dict)

class ActionManager:
    def __init__(self, cfg: ActionCfg, env):
        self.cfg = cfg
        self.env = env
        self.term_spaces = {}
        self.slices = {}
        self.dim = 0
        for term_name, term in self.cfg.terms.items():
            clip = (-np.inf, np.inf) if term.clip is None else term.clip
            low, high = clip[0], clip[1]
            self.slices[term_name] = slice(self.dim, self.dim + term.dim)
            self.term_spaces[term_name] = Box(low, high, shape = (term.dim,), dtype=np.float32)
            self.dim += term.dim
        if self.dim == 0:
            self.space = Box(-np.inf, np.inf, shape=(0,), dtype=np.float32)
        else:
            low = np.concatenate([b.low for b in self.term_spaces.values()])
            high = np.concatenate([b.high for b in self.term_spaces.values()])
            self.space = Box(low = low, high = high, shape = (self.dim,), dtype = np.float32)

    def process(self, actions):
        self.raw = np.array(actions, dtype=np.float32)
        self.processed = self.raw.copy()
        if self.raw.shape != (self.env.n_agents, self.dim):
            raise ValueError(f"Wrong action dimensions (n_agents, dim) expected: {(self.env.n_agents, self.dim)}, received: {self.raw.shape}")
        if not np.isfinite(self.raw).all():
            # the server would drop a NaN turn silently: a diverged policy must not look like an idle agent
            raise ValueError(f"Actions must be finite, received NaN or inf for agents {np.flatnonzero(~np.isfinite(self.raw).all(axis=1)).tolist()}")
        msgs = []
        for i in range(self.env.n_agents):
            msgs.append(AgentAction(agent_id=i))
        for term_name, term in self.cfg.terms.items():
            a = self.processed[:,self.slices[term_name]]
            if term.clip is not None:
                np.clip(a, term.clip[0], term.clip[1], out=a)
            a *= term.scale
            term.func(self.env, a, msgs, **term.params)
        return msgs

@dataclass
class RewTerm:
    func: Callable
    weight: float 
    rate: bool = False
    params: dict = field(default_factory=dict)

@dataclass
class RewardCfg:
    terms: dict[str, RewTerm] = field(default_factory=dict)

class RewardManager:
    def __init__(self, cfg: RewardCfg ,env):
        self.env = env
        self.cfg = cfg
        self.step_reward = {}
        self.episode_sums = {term_name: np.zeros(self.env.n_agents,dtype=np.float32) for term_name in self.cfg.terms.keys()}

    def compute(self, active = None):
        if active is None:
            active = np.ones(self.env.n_agents, dtype=bool)
        r = np.zeros(self.env.n_agents, dtype=np.float32)
        for term_name, term in self.cfg.terms.items():
            out = term.func(self.env, **term.params)
            out = np.asarray(out, dtype=np.float32)
            if out.shape != (self.env.n_agents,):
                raise ValueError(f"Received reward shape {out.shape}, expected {(self.env.n_agents,)}")
            dt = self.env.step_dt if term.rate else 1.0
            reward = out*term.weight*dt
            masked_rewards = np.where(active, reward, 0.0).astype(np.float32)  # not reward*active: NaN*0 is NaN
            self.step_reward[term_name] = masked_rewards
            self.episode_sums[term_name] += masked_rewards
            r += masked_rewards   
        return r

    def reset(self, agents=None):
        out = {}
        if agents is None:
            out = self.episode_sums
            self.episode_sums = {n: np.zeros(self.env.n_agents, dtype=np.float32) for n in self.cfg.terms.keys()}
        else:
            for term_name in self.cfg.terms.keys():
                out[term_name] = self.episode_sums[term_name][agents]
                self.episode_sums[term_name][agents] = 0.0
        return out

@dataclass
class DoneTerm:
    func: Callable
    params: dict = field(default_factory=dict)
    time_out: bool = False

@dataclass
class TerminationCfg:
    terms: dict[str, DoneTerm] = field(default_factory=dict)

class TerminationManager:
    def __init__(self, cfg: TerminationCfg, env):
        self.cfg = cfg
        self.env = env
        self.fired = {}

    def compute(self):
        self.terminated = np.zeros(self.env.n_agents, dtype=bool)
        self.truncated = np.zeros(self.env.n_agents, dtype=bool)
        for term_name, term in self.cfg.terms.items():
            out = np.asarray(term.func(self.env, **term.params), dtype=bool)
            if out.shape != (self.env.n_agents,):
                raise ValueError(f"Termination function returned wrong shape {out.shape}, expected {(self.env.n_agents,)}.")
            self.fired[term_name] = out
            if term.time_out:
                self.truncated |= out
            else:
                self.terminated |= out
        return (self.terminated, self.truncated)
