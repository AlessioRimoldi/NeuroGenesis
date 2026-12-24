from dataclasses import dataclass, field
from typing import Callable
from gymnasium.spaces import Box, Dict
import numpy as np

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
                    out = term.noise(out)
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

    def reset(self):
        pass 