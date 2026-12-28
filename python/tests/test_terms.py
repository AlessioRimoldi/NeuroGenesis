"""Every MDP term and every task config, checked by contract: no term names, so new terms are tested as they appear.

Found by looking, not by name:
- terms: every public function defined in envs/mdp/{observations,actions,rewards,terminations}.py, called with its
  default params (a term that needs params is skipped here and tested through the task configs that use it);
- task configs: every ObservationCfg, ActionCfg, RewardCfg and TerminationCfg in the neurogenesis.tasks modules.

Each is run on the placeholder the env builds its managers on (one agent, all zeros) and on busy Frames (random
values in every field) with 1 and 4 agents. Contracts:
- observation term func(env, **params) -> (N, *shape) finite numbers; shape the same on every Frame (spaces are
  probed once, on the placeholder);
- action term func(env, a, msgs, **params), a (N, dim) float32 -> writes into the given messages in place: still N
  messages with agent ids 0..N-1; a ±1 action changes some message; agent i's message depends on row i only; a is
  left alone; a slice of the wrong width (e.g. one column more than its params use) raises ValueError. A bare
  action term runs as ActTerm(func) does: dim 1, default params;
- reward term func(env, **params) -> (N,) finite numbers;
- termination term func(env, **params) -> (N,) values that turn into bools;
- no term changes the Frames it reads;
- a task config builds its manager on the placeholder and, after a reset to N agents, computes outputs of the right
  shapes and dtypes (observations inside their spaces).
"""

import importlib
import inspect
import pkgutil

import numpy as np
import pytest
from gymnasium.spaces import Box

import neurogenesis.tasks
from neurogenesis.envs import managers
from neurogenesis.envs.state import FIELDS, Frame
from neurogenesis.mc.v1 import observation_pb2
from neurogenesis.mc.v1.action_pb2 import AgentAction

N_EVENT_TYPES = len(observation_pb2.Event.Type.values())
N_RECIPES = 4
LONG_EPISODE = 10   # max_episode_length of the fake env


# ------------------------------------------------------------------------------------------------------- discovery


def mdp_terms(kind: str) -> list:
    """Every public function defined in envs/mdp/<kind>.py (none while the module does not exist yet)."""
    name = f"neurogenesis.envs.mdp.{kind}"
    try:
        module = importlib.import_module(name)
    except ModuleNotFoundError as e:
        if e.name != name:
            raise   # the module exists but something it imports is missing: that is a real error
        return []
    return [
        pytest.param(func, id=func_name)
        for func_name, func in inspect.getmembers(module, inspect.isfunction)
        if func.__module__ == name and not func_name.startswith("_")
    ]


def task_configs(cfg_class: str) -> list:
    """Every instance of managers.<cfg_class> in the neurogenesis.tasks modules (none while the class does not exist)."""
    cls = getattr(managers, cfg_class, None)
    if cls is None:
        return []
    found = []
    for info in pkgutil.iter_modules(neurogenesis.tasks.__path__):
        module = importlib.import_module(f"neurogenesis.tasks.{info.name}")
        found += [
            pytest.param(value, id=f"{info.name}.{name}") for name, value in vars(module).items() if isinstance(value, cls)
        ]
    return found


def manager_class(name: str):
    cls = getattr(managers, name, None)
    if cls is None:
        pytest.fail(f"not implemented yet: managers.{name}")
    return cls


def call_with_defaults(func, *args):
    """func(*args) with its default params; skip a term that needs params (its task configs test it)."""
    params = list(inspect.signature(func).parameters.values())[len(args):]
    needed = [p.name for p in params if p.default is p.empty and p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)]
    if needed:
        pytest.skip(f"{func.__name__} needs params {needed}: tested through the task configs that use it")
    return func(*args)


# -------------------------------------------------------------------------------------------------------- fake env


class FakeEnv:
    """Stands in for the env without a server: what terms read (frame, prev_frame, n_agents, step_dt, episode)."""

    def __init__(self):
        self.step_dt = 0.25
        self.max_episode_length = LONG_EPISODE
        self.placeholder()

    def placeholder(self) -> None:
        """As the env is before its first reset: one agent, all zeros."""
        sizes = {"n": 1, "n_recipes": N_RECIPES, "n_event_types": N_EVENT_TYPES}
        self.frame, self.prev_frame = Frame.zeros(sizes), Frame.zeros(sizes)
        self.episode_length = 0

    def busy(self, n: int, seed: int = 0) -> None:
        """As after a reset with n agents and some steps: random values everywhere, at the end of the episode."""
        rng = np.random.default_rng(seed)
        self.frame, self.prev_frame = busy_frame(n, rng), busy_frame(n, rng)
        self.episode_length = self.max_episode_length

    @property
    def n_agents(self) -> int:
        return len(self.frame.alive)


def busy_frame(n: int, rng: np.random.Generator) -> Frame:
    frame = Frame.zeros({"n": n, "n_recipes": N_RECIPES, "n_event_types": N_EVENT_TYPES})
    for name in FIELDS:
        a = getattr(frame, name)
        if a.dtype == np.bool_:
            a[...] = rng.random(a.shape) < 0.5
        elif np.issubdtype(a.dtype, np.integer):
            a[...] = rng.integers(0, 20, a.shape)
        else:
            a[...] = rng.uniform(0.0, 20.0, a.shape)
    k = 5   # a few events, each for a real agent
    frame.ev_agent = rng.integers(0, n, k).astype(np.int32)
    frame.ev_type = rng.integers(0, N_EVENT_TYPES, k).astype(np.int32)
    frame.ev_item = rng.integers(0, 20, k).astype(np.int32)
    frame.ev_value = rng.uniform(0.0, 5.0, k).astype(np.float32)
    frame.episode_tick = 123
    return frame


def env_in(state: str) -> FakeEnv:
    env = FakeEnv()
    if state != "placeholder":
        env.busy(int(state.split("-")[1]))
    return env


STATES = ["placeholder", "busy-1", "busy-4"]


def snapshot(env) -> dict:
    return {f"{which}.{name}": np.array(value, copy=True)
            for which in ("frame", "prev_frame") for name, value in vars(getattr(env, which)).items()}


def assert_unchanged(before: dict, env) -> None:
    after = snapshot(env)
    changed = [k for k in before if not np.array_equal(before[k], after[k], equal_nan=True)]
    assert not changed, f"the term changed {changed}"


def per_agent(out, n: int, what: str) -> np.ndarray:
    out = np.asarray(out)
    assert out.ndim >= 1 and out.shape[0] == n, f"{what}: expected one row per agent ({n}), got shape {out.shape}"
    assert out.dtype.kind in "biuf", f"{what}: expected numbers, got dtype {out.dtype}"
    return out


OBSERVATION_TERMS = mdp_terms("observations")
ACTION_TERMS = mdp_terms("actions")
REWARD_TERMS = mdp_terms("rewards")
TERMINATION_TERMS = mdp_terms("terminations")


# ------------------------------------------------------------------------------------------------ observation terms


@pytest.mark.parametrize("state", STATES)
@pytest.mark.parametrize("term", OBSERVATION_TERMS)
def test_observation_term_is_finite_rows_per_agent(term, state):
    env = env_in(state)
    out = per_agent(call_with_defaults(term, env), env.n_agents, term.__name__)
    assert np.isfinite(out).all()


@pytest.mark.parametrize("term", OBSERVATION_TERMS)
def test_observation_term_shape_does_not_depend_on_the_frame(term):
    shapes = {state: np.shape(call_with_defaults(term, env_in(state)))[1:] for state in STATES}
    assert len(set(shapes.values())) == 1, f"per-agent shape changes with the Frame: {shapes}"


@pytest.mark.parametrize("state", STATES)
@pytest.mark.parametrize("term", OBSERVATION_TERMS)
def test_observation_term_leaves_the_frames_alone(term, state):
    env = env_in(state)
    before = snapshot(env)
    call_with_defaults(term, env)
    assert_unchanged(before, env)


# ----------------------------------------------------------------------------------------------------- action terms


def assert_rows_do_not_mix(process, a) -> None:
    """process(a) -> messages; flipping row j may change message j only."""
    before = process(a)
    for j in range(len(a)):
        b = a.copy()
        b[j] = -a[j]
        after = process(b)
        others = [i for i in range(len(a)) if i != j and after[i] != before[i]]
        assert not others, f"agent {j}'s action changed the messages of agents {others}"


def run_action_term(term, env, a):
    msgs = [AgentAction(agent_id=i) for i in range(env.n_agents)]
    call_with_defaults(term, env, np.asarray(a, dtype=np.float32), msgs)
    return msgs


@pytest.mark.parametrize("state", STATES)
@pytest.mark.parametrize("term", ACTION_TERMS)
def test_action_term_writes_into_the_messages_it_is_given(term, state):
    env = env_in(state)
    n = env.n_agents
    for value in (1.0, -1.0):
        msgs = run_action_term(term, env, np.full((n, 1), value))
        assert len(msgs) == n and all(isinstance(m, AgentAction) for m in msgs)
        assert [m.agent_id for m in msgs] == list(range(n))
    changed = any(m != AgentAction(agent_id=i)
                  for value in (1.0, -1.0) for i, m in enumerate(run_action_term(term, env, np.full((n, 1), value))))
    assert changed, "neither +1 nor -1 changed any message: the term must write into the messages in place"


@pytest.mark.parametrize("term", ACTION_TERMS)
def test_action_term_agents_do_not_mix(term):
    """Agent i's message depends on row i only: flipping one row changes no other agent's message."""
    env = env_in("busy-4")
    a = np.random.default_rng(0).uniform(-1, 1, (4, 1)).astype(np.float32)
    assert_rows_do_not_mix(lambda x: run_action_term(term, env, x), a)


@pytest.mark.parametrize("term", ACTION_TERMS)
def test_action_term_rejects_a_slice_of_the_wrong_width(term):
    """An ActTerm dim that does not match the term's params is a config mistake: no silent ignored or missing columns."""
    env = env_in("busy-4")
    with pytest.raises(ValueError):
        run_action_term(term, env, np.zeros((4, 2)))


@pytest.mark.parametrize("term", ACTION_TERMS)
def test_action_term_leaves_its_input_and_the_frames_alone(term):
    env = env_in("busy-4")
    a = np.random.default_rng(1).uniform(-1, 1, (4, 1)).astype(np.float32)
    a_before, frames_before = a.copy(), snapshot(env)
    call_with_defaults(term, env, a, [AgentAction(agent_id=i) for i in range(4)])
    np.testing.assert_array_equal(a, a_before)
    assert_unchanged(frames_before, env)


# ----------------------------------------------------------------------------------------------------- reward terms


@pytest.mark.parametrize("state", STATES)
@pytest.mark.parametrize("term", REWARD_TERMS)
def test_reward_term_is_one_finite_value_per_agent(term, state):
    env = env_in(state)
    out = per_agent(call_with_defaults(term, env), env.n_agents, term.__name__)
    assert out.shape == (env.n_agents,)
    assert np.isfinite(out).all()


@pytest.mark.parametrize("state", STATES)
@pytest.mark.parametrize("term", REWARD_TERMS)
def test_reward_term_leaves_the_frames_alone(term, state):
    env = env_in(state)
    before = snapshot(env)
    call_with_defaults(term, env)
    assert_unchanged(before, env)


# ------------------------------------------------------------------------------------------------ termination terms


@pytest.mark.parametrize("state", STATES)
@pytest.mark.parametrize("term", TERMINATION_TERMS)
def test_termination_term_is_one_flag_per_agent(term, state):
    env = env_in(state)
    out = per_agent(call_with_defaults(term, env), env.n_agents, term.__name__)
    assert out.shape == (env.n_agents,)
    out.astype(bool)


@pytest.mark.parametrize("state", STATES)
@pytest.mark.parametrize("term", TERMINATION_TERMS)
def test_termination_term_leaves_the_frames_alone(term, state):
    env = env_in(state)
    before = snapshot(env)
    call_with_defaults(term, env)
    assert_unchanged(before, env)


# ------------------------------------------------------------------------------------------------- each term alone
# A bare term with its defaults in its own manager: the config is built as a task would build it.


@pytest.mark.parametrize("term", OBSERVATION_TERMS)
def test_observation_term_works_in_a_manager(term):
    call_with_defaults(term, env_in("placeholder"))   # skips a term that needs params
    cfg = managers.ObservationCfg({"policy": managers.ObsGroup({"x": managers.ObsTerm(term)})})
    assert_observations_fit(cfg)


@pytest.mark.parametrize("term", ACTION_TERMS)
def test_action_term_works_in_a_manager(term):
    run_action_term(term, env_in("placeholder"), np.zeros((1, 1)))   # skips a term that needs params
    assert_actions_fit(managers.ActionCfg({"x": managers.ActTerm(term)}))


@pytest.mark.parametrize("term", REWARD_TERMS)
def test_reward_term_works_in_a_manager(term):
    call_with_defaults(term, env_in("placeholder"))
    assert_rewards_fit(manager_class("RewardCfg")({"x": manager_class("RewTerm")(term, 1.0)}))


@pytest.mark.parametrize("term", TERMINATION_TERMS)
def test_termination_term_works_in_a_manager(term):
    call_with_defaults(term, env_in("placeholder"))
    assert_terminations_fit(manager_class("TerminationCfg")({"x": manager_class("DoneTerm")(term)}))


# ---------------------------------------------------------------------------------------------------- task configs
# Built on the placeholder, as the env builds its managers; used after a reset with 4 agents.


def built(manager_name: str, cfg):
    env = env_in("placeholder")
    m = manager_class(manager_name)(cfg, env)
    env.busy(4)
    if hasattr(m, "reset"):   # the env resets its managers after the world reset (the number of agents may change)
        m.reset()
    return m, env


def assert_observations_fit(cfg) -> None:
    m, env = built("ObservationManager", cfg)
    out = m.compute()
    assert list(out) == list(m.spaces)
    for group, space in m.spaces.items():
        if isinstance(space, Box):
            parts = {group: (out[group], space)}
        else:
            assert list(out[group]) == list(space.spaces)
            parts = {f"{group}.{k}": (out[group][k], space[k]) for k in space.spaces}
        for name, (x, box) in parts.items():
            assert isinstance(x, np.ndarray) and x.dtype == np.float32, f"{name}: {type(x)} {getattr(x, 'dtype', '')}"
            assert x.shape == (env.n_agents, *box.shape), f"{name}: shape {x.shape}, space {box.shape}"
            assert all(box.contains(row) for row in x), f"{name}: outside its space"


def assert_actions_fit(cfg) -> None:
    m, env = built("ActionManager", cfg)
    assert isinstance(m.space, Box) and m.space.dtype == np.float32 and len(m.space.shape) == 1
    n, dim = env.n_agents, m.space.shape[0]
    rng = np.random.default_rng(0)
    a = np.clip(rng.uniform(-1, 1, (n, dim)), m.space.low, m.space.high).astype(np.float32)
    msgs = m.process(a)
    assert [x.agent_id for x in msgs] == list(range(n))
    if dim:
        assert_rows_do_not_mix(m.process, a)
        changed = any(x != AgentAction(agent_id=i)
                      for value in (1.0, -1.0) for i, x in enumerate(m.process(np.full((n, dim), value))))
        assert changed, "neither +1 nor -1 changed any message"


def assert_rewards_fit(cfg) -> None:
    m, env = built("RewardManager", cfg)
    reward = m.compute()
    assert isinstance(reward, np.ndarray) and reward.dtype == np.float32 and reward.shape == (env.n_agents,)
    assert np.isfinite(reward).all()


def assert_terminations_fit(cfg) -> None:
    m, env = built("TerminationManager", cfg)
    terminated, truncated = m.compute()
    for flags in (terminated, truncated):
        assert isinstance(flags, np.ndarray) and flags.dtype == np.bool_ and flags.shape == (env.n_agents,)


@pytest.mark.parametrize("cfg", task_configs("ObservationCfg"))
def test_task_observations(cfg):
    assert_observations_fit(cfg)


@pytest.mark.parametrize("cfg", task_configs("ActionCfg"))
def test_task_actions(cfg):
    assert_actions_fit(cfg)


@pytest.mark.parametrize("cfg", task_configs("RewardCfg"))
def test_task_rewards(cfg):
    assert_rewards_fit(cfg)


@pytest.mark.parametrize("cfg", task_configs("TerminationCfg"))
def test_task_terminations(cfg):
    assert_terminations_fit(cfg)
