"""TerminationManager: termination terms to per-agent terminated/truncated flags (no server needed).
Written before the code (test-first).

Contract:
- DoneTerm(func, params={}, time_out=False); TerminationCfg(terms={}).
- A term is func(env, **params) -> (N,) truthy values, one per agent; any other shape -> ValueError.
- compute() -> (terminated, truncated), both (N,) bool: terminated is the OR of the terms without time_out,
  truncated the OR of the time_out terms (an agent can be both).
- fired[name]: which agents each term ended in the last compute, (N,) bool.
- No terms -> all False. The manager never changes the data it reads; what it returns is the caller's.
"""

import numpy as np
import pytest

from neurogenesis.envs.state import Frame
from neurogenesis.mc.v1 import observation_pb2

try:
    from neurogenesis.envs.managers import DoneTerm, TerminationCfg, TerminationManager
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
    """Stands in for the RL env without a server: what termination terms read."""

    def __init__(self, n: int = 3, episode_length: int = 0, max_episode_length: int = 100):
        sizes = {"n": n, "n_recipes": 4, "n_event_types": N_EVENT_TYPES}
        self.frame = Frame.zeros(sizes)
        self.prev_frame = Frame.zeros(sizes)
        self.step_dt = 0.5
        self.episode_length = episode_length
        self.max_episode_length = max_episode_length

    @property
    def n_agents(self) -> int:
        return len(self.frame.alive)


def flags(*values):
    """A term returning fixed per-agent values."""
    return lambda env: np.array(values)


def manager(env, **terms):
    return TerminationManager(TerminationCfg(terms), env)


# --------------------------------------------------------------------------------------------------------- config


def test_config_defaults():
    t = DoneTerm(flags(0, 0, 0))
    assert t.params == {} and t.time_out is False
    assert TerminationCfg().terms == {}


def test_configs_share_no_defaults():
    a, b = DoneTerm(flags(0)), DoneTerm(flags(0))
    a.params["x"] = 1
    assert b.params == {}
    c, d = TerminationCfg(), TerminationCfg()
    c.terms["a"] = a
    assert d.terms == {}


# -------------------------------------------------------------------------------------------------------- compute


def test_terminated_is_the_or_of_the_terms():
    m = manager(FakeEnv(), a=DoneTerm(flags(True, False, False)), b=DoneTerm(flags(False, False, True)))
    terminated, truncated = m.compute()
    assert terminated.dtype == np.bool_ and truncated.dtype == np.bool_
    assert terminated.tolist() == [True, False, True]
    assert truncated.tolist() == [False, False, False]


def test_time_out_terms_only_truncate():
    m = manager(FakeEnv(), died=DoneTerm(flags(False, True, False)), limit=DoneTerm(flags(True, True, False), time_out=True))
    terminated, truncated = m.compute()
    assert terminated.tolist() == [False, True, False]
    assert truncated.tolist() == [True, True, False]   # agent 1 is both


def test_truthy_values_become_bool():
    terminated, _ = manager(FakeEnv(4), a=DoneTerm(flags(0, 1, 2.5, 0.0))).compute()
    assert terminated.dtype == np.bool_
    assert terminated.tolist() == [False, True, True, False]


def test_fired_records_which_term_ended_whom():
    m = manager(FakeEnv(), died=DoneTerm(flags(1, 0, 0)), fell=DoneTerm(flags(1, 1, 0)), limit=DoneTerm(flags(0, 0, 1), time_out=True))
    m.compute()
    assert set(m.fired) == {"died", "fell", "limit"}
    assert m.fired["died"].tolist() == [True, False, False]
    assert m.fired["fell"].tolist() == [True, True, False]
    assert m.fired["limit"].tolist() == [False, False, True]


def test_fired_is_about_the_last_compute_only():
    env, state = FakeEnv(2), {"v": [1, 0]}
    m = manager(env, a=DoneTerm(lambda e: np.array(state["v"])))
    m.compute()
    state["v"] = [0, 0]
    terminated, _ = m.compute()
    assert terminated.tolist() == [False, False]
    assert m.fired["a"].tolist() == [False, False]


def test_params_and_env_are_passed():
    env, seen = FakeEnv(2), []

    def spy(e, who):
        seen.append(e)
        out = np.zeros(e.n_agents, dtype=bool)
        out[who] = True
        return out

    terminated, _ = manager(env, a=DoneTerm(spy, params={"who": 1})).compute()
    assert terminated.tolist() == [False, True]
    assert seen and all(e is env for e in seen)


@pytest.mark.parametrize("bad", [
    lambda e: np.zeros((e.n_agents, 1), dtype=bool),
    lambda e: np.zeros(e.n_agents + 1, dtype=bool),
    lambda e: np.bool_(False),
])
def test_term_must_return_one_value_per_agent(bad):
    with pytest.raises(ValueError):
        manager(FakeEnv(), bad=DoneTerm(bad)).compute()


def test_no_terms():
    terminated, truncated = TerminationManager(TerminationCfg(), FakeEnv(4)).compute()
    assert terminated.shape == (4,) and truncated.shape == (4,)
    assert not terminated.any() and not truncated.any()


def test_returned_flags_are_the_callers():
    m = manager(FakeEnv(), a=DoneTerm(flags(1, 0, 0)))
    terminated, truncated = m.compute()
    terminated[:] = False
    truncated[:] = True
    assert m.fired["a"].tolist() == [True, False, False]
    again, _ = m.compute()
    assert again.tolist() == [True, False, False]


def test_compute_does_not_change_the_data_it_reads():
    env = FakeEnv()
    env.frame.alive[:] = [True, False, True]
    before = env.frame.alive.copy()
    manager(env, dead=DoneTerm(lambda e: ~e.frame.alive), alive=DoneTerm(lambda e: e.frame.alive)).compute()
    np.testing.assert_array_equal(env.frame.alive, before)
