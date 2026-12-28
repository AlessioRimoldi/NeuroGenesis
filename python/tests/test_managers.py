"""ObservationManager: observation terms to per-agent spaces and batched arrays (no server needed).

Written from the manager's contract, not from its code:
- a term is func(env, **params) and returns one row per agent: an array (N, *shape);
- each term goes noise (only in noisy groups) -> clip -> scale, and comes out as float32; noise is noise(x, rng)
  with rng the env's numpy Generator (env.rng, seeded by the env at every reset), so noisy runs are reproducible;
- a concatenated group is one (N, D) array, each term flattened per agent, in config order;
  any other group is a dict of the terms' arrays, in config order;
- spaces describe one agent and are known as soon as the manager exists;
  a term's bounds are clip * scale (unbounded without clip);
- the manager never changes the data it reads, and what it returns is the caller's to keep;
- scale must be > 0, and a concatenated group needs at least one term;
- reset(agents=None) -> {}: a term or noise with state between steps (e.g. a history) is an object with __call__ and
  reset(agents); the manager passes agents on (None: every agent, else a bool mask or indices), in every group.
  Plain functions have no state and need nothing.
"""

import numpy as np
import pytest
from gymnasium.spaces import Box, Dict

from neurogenesis.envs.managers import ObservationCfg, ObservationManager, ObsGroup, ObsTerm
from neurogenesis.envs.state import Frame
from neurogenesis.mc.v1 import observation_pb2

N_EVENT_TYPES = len(observation_pb2.Event.Type.values())
INF = np.inf


class FakeEnv:
    """Stands in for envs.core.Env without a server: the parts terms read (frame, prev_frame, n_agents)."""

    def __init__(self, n: int = 3):
        self.rng = np.random.default_rng(0)
        self.set_agents(n)

    def set_agents(self, n: int) -> None:
        """Like a reset with n agents: fresh, zeroed Frames."""
        sizes = {"n": n, "n_recipes": 4, "n_event_types": N_EVENT_TYPES}
        self.frame = Frame.zeros(sizes)
        self.prev_frame = Frame.zeros(sizes)

    @property
    def n_agents(self) -> int:
        return len(self.frame.alive)


def fake_env(n: int = 3) -> FakeEnv:
    """A FakeEnv whose smell and food differ per agent, so mixed-up rows or columns are caught."""
    env = FakeEnv(n)
    env.frame.smell[:] = [[0.1 * (i + 1), 0.2 * (i + 1)] for i in range(n)]
    env.frame.food[:] = [5 * i for i in range(n)]
    return env


# Test terms: shapes (2,), (1,) and (2, 3) per agent, from float, int and computed data.

def smell(env):
    return env.frame.smell


def food(env):
    return env.frame.food[:, None]


def grid(env):
    return np.arange(env.n_agents * 6, dtype=np.float32).reshape(env.n_agents, 2, 3)


def const(env, value):
    return np.full((env.n_agents, 1), value)


def manager(env, concatenate=True, noisy=False, **terms) -> ObservationManager:
    """A manager with a single group, "policy", holding the given terms."""
    return ObservationManager(ObservationCfg({"policy": ObsGroup(terms, concatenate=concatenate, noisy=noisy)}), env)


def policy(env, concatenate=True, noisy=False, **terms):
    """The "policy" observation of a single-group manager."""
    return manager(env, concatenate, noisy, **terms).compute()["policy"]


# --------------------------------------------------------------------------------------------------------- config


def test_config_defaults():
    t = ObsTerm(smell)
    assert t.params == {} and t.noise is None and t.clip is None and t.scale == 1.0
    g = ObsGroup({"smell": t})
    assert g.concatenate is True and g.noisy is False
    assert ObservationCfg().groups == {}


def test_configs_share_no_defaults():
    a, b = ObsTerm(smell), ObsTerm(food)
    a.params["x"] = 1
    assert b.params == {}
    c, d = ObservationCfg(), ObservationCfg()
    c.groups["policy"] = ObsGroup({"smell": a})
    assert d.groups == {}


@pytest.mark.parametrize("scale", [0, 0.0, -1, -0.05])
def test_scale_must_be_positive(scale):
    with pytest.raises(ValueError):
        ObsTerm(smell, scale=scale)


@pytest.mark.parametrize("scale", [1e-6, 0.05, 1, 20.0])
def test_positive_scales_are_accepted(scale):
    assert ObsTerm(smell, scale=scale).scale == scale


# --------------------------------------------------------------------------------------------------------- spaces


def test_concatenated_group_space():
    m = manager(fake_env(), smell=ObsTerm(smell), food=ObsTerm(food), grid=ObsTerm(grid))
    space = m.spaces["policy"]
    assert isinstance(space, Box)
    assert space.shape == (2 + 1 + 6,)
    assert space.dtype == np.float32


def test_dict_group_space():
    m = manager(fake_env(), concatenate=False, smell=ObsTerm(smell), food=ObsTerm(food), grid=ObsTerm(grid))
    space = m.spaces["policy"]
    assert isinstance(space, Dict)
    assert list(space.keys()) == ["smell", "food", "grid"]
    assert [space[k].shape for k in space.keys()] == [(2,), (1,), (2, 3)]
    assert all(space[k].dtype == np.float32 for k in space.keys())


def test_term_spaces():
    m = manager(fake_env(), smell=ObsTerm(smell, clip=(0, 1), scale=2.0), grid=ObsTerm(grid))
    terms = m.term_spaces["policy"]
    assert list(terms) == ["smell", "grid"]
    assert terms["smell"].shape == (2,) and terms["grid"].shape == (2, 3)
    np.testing.assert_array_equal(terms["smell"].low, [0, 0])
    np.testing.assert_array_equal(terms["smell"].high, [2, 2])


def test_bounds_are_unbounded_without_clip():
    space = manager(fake_env(), smell=ObsTerm(smell), food=ObsTerm(food, scale=0.5)).spaces["policy"]
    assert np.all(space.low == -INF) and np.all(space.high == INF)


def test_bounds_are_clip_times_scale():
    m = manager(
        fake_env(),
        smell=ObsTerm(smell, clip=(0, 1), scale=2.0),
        food=ObsTerm(food, clip=(-4, 20), scale=0.5),
        grid=ObsTerm(grid),
    )
    space = m.spaces["policy"]
    np.testing.assert_array_equal(space.low, [0, 0, -2] + [-INF] * 6)
    np.testing.assert_array_equal(space.high, [2, 2, 10] + [INF] * 6)


def test_half_open_clip():
    space = manager(fake_env(), smell=ObsTerm(smell, clip=(0, INF), scale=3.0)).spaces["policy"]
    np.testing.assert_array_equal(space.low, [0, 0])
    np.testing.assert_array_equal(space.high, [INF, INF])


def test_spaces_are_per_agent():
    """The probe sees however many agents there are (one before the first reset); spaces must not depend on it."""
    terms = dict(smell=ObsTerm(smell, clip=(0, 1)), food=ObsTerm(food), grid=ObsTerm(grid))
    one, many = manager(fake_env(1), **terms), manager(fake_env(5), **terms)
    assert one.spaces == many.spaces


def test_same_term_name_in_two_groups():
    cfg = ObservationCfg({
        "policy": ObsGroup({"smell": ObsTerm(smell, clip=(0, 0.25), scale=2.0)}),
        "critic": ObsGroup({"smell": ObsTerm(smell)}),
    })
    env = fake_env()
    m = ObservationManager(cfg, env)
    np.testing.assert_array_equal(m.spaces["policy"].high, [0.5, 0.5])
    np.testing.assert_array_equal(m.spaces["critic"].high, [INF, INF])
    out = m.compute()
    np.testing.assert_allclose(out["policy"], np.minimum(env.frame.smell, 0.25) * 2)
    np.testing.assert_allclose(out["critic"], env.frame.smell)


def test_empty_concatenated_group_raises():
    with pytest.raises(ValueError):
        manager(fake_env())


def test_no_groups():
    m = ObservationManager(ObservationCfg(), fake_env())
    assert m.spaces == {}
    assert m.compute() == {}


# -------------------------------------------------------------------------------------------------------- compute


def test_concatenated_layout():
    env = fake_env()
    out = policy(env, smell=ObsTerm(smell), food=ObsTerm(food), grid=ObsTerm(grid))
    assert out.shape == (3, 9) and out.dtype == np.float32
    np.testing.assert_allclose(out[:, 0:2], env.frame.smell)
    np.testing.assert_allclose(out[:, 2], env.frame.food)
    np.testing.assert_allclose(out[:, 3:9], grid(env).reshape(3, 6))   # row-major, per agent


def test_concatenated_layout_follows_config_order():
    env = fake_env()
    out = policy(env, food=ObsTerm(food), smell=ObsTerm(smell))
    np.testing.assert_allclose(out[:, 0], env.frame.food)
    np.testing.assert_allclose(out[:, 1:3], env.frame.smell)


def test_dict_group():
    env = fake_env()
    out = policy(env, concatenate=False, smell=ObsTerm(smell), food=ObsTerm(food), grid=ObsTerm(grid))
    assert list(out) == ["smell", "food", "grid"]
    assert [a.shape for a in out.values()] == [(3, 2), (3, 1), (3, 2, 3)]
    assert all(a.dtype == np.float32 for a in out.values())
    np.testing.assert_allclose(out["smell"], env.frame.smell)
    np.testing.assert_allclose(out["food"][:, 0], env.frame.food)
    np.testing.assert_allclose(out["grid"], grid(env))


def test_int_and_bool_terms_come_out_float32():
    env = fake_env()
    env.frame.alive[:] = [True, False, True]
    out = policy(env, concatenate=False, food=ObsTerm(food, scale=0.05), alive=ObsTerm(lambda e: e.frame.alive[:, None]))
    assert out["food"].dtype == np.float32 and out["alive"].dtype == np.float32
    np.testing.assert_allclose(out["food"][:, 0], [0, 0.25, 0.5], rtol=1e-6)
    np.testing.assert_array_equal(out["alive"][:, 0], [1, 0, 1])


def test_params_are_passed_to_the_term():
    out = policy(fake_env(), seven=ObsTerm(const, params={"value": 7}), two=ObsTerm(const, params={"value": 2}))
    np.testing.assert_array_equal(out, [[7, 2]] * 3)


def test_term_receives_the_env():
    env, seen = fake_env(), []

    def spy(e):
        seen.append(e)
        return smell(e)

    manager(env, spy=ObsTerm(spy)).compute()
    assert seen and all(e is env for e in seen)


def test_clip_then_scale():
    env = fake_env(2)
    env.frame.smell[:] = [[-1.0, 0.5], [3.0, 0.25]]
    out = policy(env, smell=ObsTerm(smell, clip=(0, 1), scale=2.0))
    np.testing.assert_allclose(out, [[0.0, 1.0], [2.0, 0.5]])   # scaling first would give [[0, 1], [1, 0.5]]


def test_noise_then_clip():
    env = fake_env(2)
    env.frame.smell[:] = [[0.5, 0.0], [0.25, 0.75]]
    out = policy(env, noisy=True, smell=ObsTerm(smell, noise=lambda x, rng: x + 10, clip=(0, 1), scale=2.0))
    np.testing.assert_allclose(out, [[2.0, 2.0], [2.0, 2.0]])   # noise after the clip would leave the bounds


def test_noise_only_in_noisy_groups():
    env = fake_env()
    add_one = lambda x, rng: x + 1
    quiet = policy(env, noisy=False, smell=ObsTerm(smell, noise=add_one))
    np.testing.assert_allclose(quiet, env.frame.smell)
    noisy = policy(env, noisy=True, smell=ObsTerm(smell, noise=add_one), food=ObsTerm(food))
    np.testing.assert_allclose(noisy[:, 0:2], env.frame.smell + 1, rtol=1e-6)
    np.testing.assert_allclose(noisy[:, 2], env.frame.food)   # a term without noise stays exact


def test_noise_gets_the_envs_rng():
    env = fake_env()
    seen = []
    policy(env, noisy=True, smell=ObsTerm(smell, noise=lambda x, rng: seen.append(rng) or x))
    assert seen and all(r is env.rng for r in seen)


def test_noise_keeps_float32():
    out = policy(fake_env(), noisy=True, smell=ObsTerm(smell, noise=lambda x, rng: x + np.ones(x.shape, np.float64)))
    assert out.dtype == np.float32


@pytest.mark.parametrize("concatenate", [True, False])
def test_output_stays_inside_the_spaces(concatenate):
    rng = np.random.default_rng(0)
    env = fake_env(64)
    env.frame.smell[:] = rng.normal(0, 5, size=(64, 2))
    env.frame.food[:] = rng.integers(-5, 30, size=64)
    m = manager(
        env, concatenate=concatenate,
        smell=ObsTerm(smell, clip=(0, INF)), food=ObsTerm(food, clip=(0, 20), scale=1 / 20), grid=ObsTerm(grid),
    )
    out, space = m.compute()["policy"], m.spaces["policy"]
    for i in range(env.n_agents):
        row = out[i] if concatenate else {k: v[i] for k, v in out.items()}
        assert space.contains(row), i


def test_compute_reflects_the_current_data():
    env = fake_env()
    m = manager(env, smell=ObsTerm(smell))
    m.compute()
    env.frame.smell[:] = 0.75
    np.testing.assert_allclose(m.compute()["policy"], 0.75)


def test_agents_can_change_after_the_manager_is_built():
    """Built on a one-agent placeholder, used after a reset with more agents."""
    env = fake_env(1)
    m = manager(env, smell=ObsTerm(smell), grid=ObsTerm(grid))
    space = m.spaces["policy"]
    env.set_agents(4)
    out = m.compute()["policy"]
    assert out.shape == (4, 8)
    assert m.spaces["policy"] == space


# ------------------------------------------------------------------------------------- data in, data out: no sharing


@pytest.mark.parametrize("concatenate", [True, False])
def test_compute_does_not_change_the_data_it_reads(concatenate):
    env = fake_env()
    smell_before, food_before = env.frame.smell.copy(), env.frame.food.copy()
    m = manager(
        env, concatenate=concatenate, noisy=True,
        smell=ObsTerm(smell, noise=lambda x, rng: x + 1, clip=(0, 0.3), scale=2.0), food=ObsTerm(food, scale=0.05),
    )
    for _ in range(3):
        m.compute()
    np.testing.assert_array_equal(env.frame.smell, smell_before)
    np.testing.assert_array_equal(env.frame.food, food_before)


@pytest.mark.parametrize("concatenate", [True, False])
def test_output_does_not_follow_later_data(concatenate):
    """Frames are reused (the swap overwrites a Frame two steps later): outputs must not be views of them."""
    env = fake_env()
    m = manager(env, concatenate=concatenate, smell=ObsTerm(smell), food=ObsTerm(food))
    out = m.compute()["policy"]
    kept = {k: v.copy() for k, v in out.items()} if not concatenate else out.copy()
    env.frame.smell[:] = 99
    env.frame.food[:] = 99
    if concatenate:
        np.testing.assert_array_equal(out, kept)
    else:
        for k in out:
            np.testing.assert_array_equal(out[k], kept[k])


@pytest.mark.parametrize("concatenate", [True, False])
def test_changing_the_output_leaves_the_data_alone(concatenate):
    env = fake_env()
    smell_before = env.frame.smell.copy()
    out = policy(env, concatenate=concatenate, smell=ObsTerm(smell))
    (out if concatenate else out["smell"])[:] = -1
    np.testing.assert_array_equal(env.frame.smell, smell_before)


def test_two_computes_share_no_arrays():
    env = fake_env()
    m = manager(env, concatenate=False, smell=ObsTerm(smell))
    a = m.compute()["policy"]["smell"]
    b = m.compute()["policy"]["smell"]
    a[:] = -1
    np.testing.assert_allclose(b, env.frame.smell)


# ---------------------------------------------------------------------------------------------------------- reset


class Steps:
    """A term with state: how many computes each agent has seen since its last reset."""

    def __init__(self):
        self.count = None

    def __call__(self, env):
        if self.count is None or len(self.count) != env.n_agents:
            self.count = np.zeros(env.n_agents)
        self.count += 1
        return self.count[:, None].copy()

    def reset(self, agents=None):
        if agents is None:
            self.count = None
        else:
            self.count[agents] = 0


class Drift:
    """Noise with state: adds 1 more on every call since its last reset (same for every agent)."""

    def __init__(self):
        self.calls = 0
        self.resets = []

    def __call__(self, x, rng):
        self.calls += 1
        return x + self.calls

    def reset(self, agents=None):
        self.resets.append(agents)
        self.calls = 0


def test_reset_returns_an_empty_dict():
    m = manager(fake_env(), smell=ObsTerm(smell), food=ObsTerm(food))
    assert m.reset() == {}
    assert m.reset(np.array([True, False, True])) == {}


def test_reset_starts_stateful_terms_over():
    env = fake_env()
    m = manager(env, steps=ObsTerm(Steps()))
    for _ in range(3):
        m.compute()
    m.reset()
    np.testing.assert_array_equal(m.compute()["policy"], [[1], [1], [1]])


@pytest.mark.parametrize("agents", [np.array([False, True, False]), np.array([1])])
def test_reset_of_some_agents(agents):
    env = fake_env()
    m = manager(env, steps=ObsTerm(Steps()))
    for _ in range(3):
        before = m.compute()["policy"][:, 0]
    m.reset(agents)
    np.testing.assert_array_equal(m.compute()["policy"], [[before[0] + 1], [1], [before[2] + 1]])


def test_reset_reaches_stateful_noise():
    env = fake_env()
    drift = Drift()
    m = manager(env, noisy=True, food=ObsTerm(food, noise=drift))
    m.compute()
    m.compute()
    mask = np.array([True, True, False])
    m.reset(mask)
    assert len(drift.resets) == 1 and drift.resets[0] is mask
    np.testing.assert_allclose(m.compute()["policy"][:, 0], env.frame.food + 1)


def test_reset_reaches_every_group():
    env = fake_env()
    a, b = Steps(), Steps()
    m = ObservationManager(ObservationCfg({
        "policy": ObsGroup({"steps": ObsTerm(a)}),
        "critic": ObsGroup({"steps": ObsTerm(b)}, concatenate=False),
    }), env)
    m.compute()
    m.reset()
    out = m.compute()
    np.testing.assert_array_equal(out["policy"], [[1], [1], [1]])
    np.testing.assert_array_equal(out["critic"]["steps"], [[1], [1], [1]])
