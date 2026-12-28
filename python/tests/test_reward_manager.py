"""RewardManager: reward terms to one reward per agent (no server needed). Written before the code (test-first).

Contract:
- RewTerm(func, weight, params={}, rate=False); RewardCfg(terms={}).
- A term is func(env, **params) -> (N,) values, one per agent; any other shape -> ValueError.
- compute(active=None) -> (N,) float32 = sum of weight * value * (env.step_dt if rate else 1). Agents not in
  `active` get 0 and their episode sums do not grow. No terms -> zeros.
- step_reward[name]: each term's weighted contribution in the last compute, (N,); they add up to the reward.
- episode_sums[name]: per-agent sums of those contributions since the last reset, (N,).
- reset(agents=None) -> {name: the sums of those agents} (indices or a boolean mask; all agents when None), and
  zeroes them.
- The manager never changes the data it reads, and what it returns is the caller's.
"""

import numpy as np
import pytest

from neurogenesis.envs.state import Frame
from neurogenesis.mc.v1 import observation_pb2

try:
    from neurogenesis.envs.managers import RewardCfg, RewardManager, RewTerm
except ImportError as e:   # not written yet: fail every test with this message instead of breaking collection
    MISSING = e
else:
    MISSING = None

Event = observation_pb2.Event
N_EVENT_TYPES = len(Event.Type.values())


@pytest.fixture(autouse=True)
def _implemented():
    if MISSING is not None:
        pytest.fail(f"not implemented yet: {MISSING}")


class FakeEnv:
    """Stands in for the RL env without a server: what reward terms read."""

    def __init__(self, n: int = 3, step_dt: float = 0.5):
        sizes = {"n": n, "n_recipes": 4, "n_event_types": N_EVENT_TYPES}
        self.frame = Frame.zeros(sizes)
        self.prev_frame = Frame.zeros(sizes)
        self.step_dt = step_dt
        self.episode_length = 0
        self.max_episode_length = 100

    @property
    def n_agents(self) -> int:
        return len(self.frame.alive)


def fake_env(n: int = 3, step_dt: float = 0.5) -> FakeEnv:
    """A FakeEnv whose health and food differ per agent."""
    env = FakeEnv(n, step_dt)
    env.frame.health[:] = [20.0 - 5 * i for i in range(n)]
    env.frame.food[:] = [4 * i for i in range(n)]
    return env


def health(env):
    return env.frame.health


def food(env):
    return env.frame.food


def const(env, value):
    return np.full(env.n_agents, value, dtype=np.float64)


def manager(env, **terms):
    return RewardManager(RewardCfg(terms), env)


# --------------------------------------------------------------------------------------------------------- config


def test_config_defaults():
    t = RewTerm(health, 1.0)
    assert t.weight == 1.0 and t.params == {} and t.rate is False
    assert RewardCfg().terms == {}


def test_weight_is_required():
    with pytest.raises(TypeError):
        RewTerm(health)


def test_configs_share_no_defaults():
    a, b = RewTerm(health, 1.0), RewTerm(food, 1.0)
    a.params["x"] = 1
    assert b.params == {}
    c, d = RewardCfg(), RewardCfg()
    c.terms["health"] = a
    assert d.terms == {}


# -------------------------------------------------------------------------------------------------------- compute


def test_weighted_sum():
    env = fake_env()
    r = manager(env, health=RewTerm(health, 2.0), food=RewTerm(food, -0.5)).compute()
    assert r.shape == (3,) and r.dtype == np.float32
    np.testing.assert_allclose(r, 2.0 * env.frame.health - 0.5 * env.frame.food)


def test_rate_terms_are_multiplied_by_step_dt():
    env = fake_env(step_dt=0.5)
    r = manager(env, alive=RewTerm(const, 2.0, params={"value": 1.0}, rate=True)).compute()
    np.testing.assert_allclose(r, [1.0, 1.0, 1.0])   # 2 per second for half a second


def test_per_step_terms_are_not():
    for step_dt in (0.05, 0.5):
        r = manager(fake_env(step_dt=step_dt), apple=RewTerm(const, 1.0, params={"value": 3.0})).compute()
        np.testing.assert_allclose(r, [3.0, 3.0, 3.0])


def test_rate_and_per_step_together():
    env = fake_env(step_dt=0.05)
    m = manager(
        env,
        apple=RewTerm(const, 1.0, params={"value": 2.0}),
        alive=RewTerm(const, 1.0, params={"value": 1.0}, rate=True),
    )
    np.testing.assert_allclose(m.compute(), [2.05, 2.05, 2.05], rtol=1e-6)


def test_zero_weight_contributes_nothing():
    r = manager(fake_env(), health=RewTerm(health, 0.0), food=RewTerm(food, 1.0)).compute()
    np.testing.assert_allclose(r, [0.0, 4.0, 8.0])


def test_params_are_passed_to_the_term():
    r = manager(fake_env(), seven=RewTerm(const, 1.0, params={"value": 7.0})).compute()
    np.testing.assert_allclose(r, [7.0, 7.0, 7.0])


def test_term_receives_the_env():
    env, seen = fake_env(), []

    def spy(e):
        seen.append(e)
        return health(e)

    manager(env, spy=RewTerm(spy, 1.0)).compute()
    assert seen and all(e is env for e in seen)


def test_bool_and_int_terms():
    env = fake_env()
    env.frame.alive[:] = [True, False, True]
    r = manager(env, alive=RewTerm(lambda e: e.frame.alive, 1.0), food=RewTerm(food, 0.25)).compute()
    np.testing.assert_allclose(r, [1.0, 1.0, 3.0])


@pytest.mark.parametrize("bad", [
    lambda e: np.ones((e.n_agents, 1)),      # one column too many
    lambda e: np.ones(e.n_agents + 1),       # one agent too many
    lambda e: np.float64(1.0),               # a scalar
])
def test_term_must_return_one_value_per_agent(bad):
    with pytest.raises(ValueError):
        manager(fake_env(), bad=RewTerm(bad, 1.0)).compute()


def test_no_terms():
    r = RewardManager(RewardCfg(), fake_env(4)).compute()
    assert r.shape == (4,) and r.dtype == np.float32
    assert not r.any()


def test_compute_reflects_the_current_data():
    env = fake_env()
    m = manager(env, health=RewTerm(health, 1.0))
    m.compute()
    env.frame.health[:] = 1.0
    np.testing.assert_allclose(m.compute(), [1.0, 1.0, 1.0])


# --------------------------------------------------------------------------------------------------- active mask


def test_inactive_agents_get_zero():
    r = manager(fake_env(), food=RewTerm(food, 1.0), one=RewTerm(const, 1.0, params={"value": 1.0})).compute(
        active=np.array([True, False, True])
    )
    np.testing.assert_allclose(r, [1.0, 0.0, 9.0])


def test_inactive_agents_sums_do_not_grow():
    m = manager(fake_env(), one=RewTerm(const, 1.0, params={"value": 1.0}))
    m.compute()
    m.compute(active=np.array([True, False, False]))
    np.testing.assert_allclose(m.episode_sums["one"], [2.0, 1.0, 1.0])


def test_inactive_agents_get_zero_even_from_nan():
    """An inactive agent's Frame row can hold anything: its reward is 0, not NaN (NaN * 0 is NaN)."""
    env = fake_env()
    m = manager(env, bad=RewTerm(lambda e: np.array([1.0, np.nan, np.inf]), 1.0))
    r = m.compute(active=np.array([True, False, False]))
    np.testing.assert_array_equal(r, [1.0, 0.0, 0.0])
    np.testing.assert_array_equal(m.episode_sums["bad"], [1.0, 0.0, 0.0])


def test_active_none_means_everyone():
    m = manager(fake_env(), food=RewTerm(food, 1.0))
    np.testing.assert_allclose(m.compute(active=None), m.compute(active=np.ones(3, dtype=bool)))


# ------------------------------------------------------------------------------------------------- logging, sums


def test_step_reward_per_term_adds_up_to_the_reward():
    env = fake_env(step_dt=0.5)
    m = manager(env, health=RewTerm(health, 2.0), alive=RewTerm(const, 4.0, params={"value": 1.0}, rate=True))
    r = m.compute(active=np.array([True, True, False]))
    assert set(m.step_reward) == {"health", "alive"}
    np.testing.assert_allclose(m.step_reward["health"], [40.0, 30.0, 0.0])
    np.testing.assert_allclose(m.step_reward["alive"], [2.0, 2.0, 0.0])
    np.testing.assert_allclose(m.step_reward["health"] + m.step_reward["alive"], r)


def test_episode_sums_accumulate_per_term():
    env = fake_env()
    m = manager(env, food=RewTerm(food, 1.0), one=RewTerm(const, -1.0, params={"value": 1.0}))
    total = np.zeros(3)
    for _ in range(4):
        total += m.compute()
    np.testing.assert_allclose(m.episode_sums["food"], 4 * env.frame.food)
    np.testing.assert_allclose(m.episode_sums["one"], [-4.0, -4.0, -4.0])
    np.testing.assert_allclose(m.episode_sums["food"] + m.episode_sums["one"], total)


def test_reset_returns_the_sums_and_zeroes_them():
    m = manager(fake_env(), food=RewTerm(food, 1.0))
    m.compute()
    m.compute()
    out = m.reset()
    np.testing.assert_allclose(out["food"], [0.0, 8.0, 16.0])
    np.testing.assert_allclose(m.episode_sums["food"], [0.0, 0.0, 0.0])
    m.compute()
    np.testing.assert_allclose(m.episode_sums["food"], [0.0, 4.0, 8.0])


@pytest.mark.parametrize("agents", [[1], np.array([1]), np.array([False, True, False])])
def test_reset_some_agents(agents):
    m = manager(fake_env(), food=RewTerm(food, 1.0))
    m.compute()
    out = m.reset(agents)
    np.testing.assert_allclose(out["food"], [4.0])
    np.testing.assert_allclose(m.episode_sums["food"], [0.0, 0.0, 8.0])   # only agent 1 was zeroed


def test_reset_without_terms():
    assert RewardManager(RewardCfg(), fake_env()).reset() == {}


# --------------------------------------------------------------------------------------------- no shared arrays


def test_compute_does_not_change_the_data_it_reads():
    env = fake_env()
    health_before, food_before = env.frame.health.copy(), env.frame.food.copy()
    m = manager(env, health=RewTerm(health, 3.0), food=RewTerm(food, -2.0, rate=True))
    for _ in range(3):
        m.compute(active=np.array([True, False, True]))
    np.testing.assert_array_equal(env.frame.health, health_before)
    np.testing.assert_array_equal(env.frame.food, food_before)


def test_returned_reward_is_the_callers():
    env = fake_env()
    m = manager(env, health=RewTerm(health, 1.0))
    r = m.compute()
    r[:] = -99
    np.testing.assert_allclose(m.episode_sums["health"], env.frame.health)
    np.testing.assert_allclose(m.step_reward["health"], env.frame.health)


def test_reset_output_does_not_follow_later_sums():
    m = manager(fake_env(), food=RewTerm(food, 1.0))
    m.compute()
    out = m.reset()
    kept = out["food"].copy()
    m.compute()
    np.testing.assert_array_equal(out["food"], kept)
