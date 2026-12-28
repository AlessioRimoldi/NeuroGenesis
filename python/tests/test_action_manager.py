"""ActionManager: one flat action vector per agent to AgentAction messages (no server needed).

Written from the manager's contract, not from its code:
- the policy's action is one array (N, D): D is the sum of the terms' dims, each term owns a slice, in config order;
- the action space describes one agent: Box((D,)), bounds = each term's clip (before scale), unbounded without clip;
- process(actions) checks the shape and that every value is finite (ValueError otherwise), clips then scales each slice, builds one AgentAction
  per agent (agent_id 0..N-1, everything else off/zero) and lets each term write its fields into them in place;
- it keeps raw (the input, float32) and processed (after clip and scale), and never changes the caller's array;
- term functions are func(env, a, msgs, **params) (the terms themselves are tested in test_terms.py);
- scale must be > 0 and dim >= 1.
"""

import numpy as np
import pytest
from gymnasium.spaces import Box

from neurogenesis.envs.managers import ActionCfg, ActionManager, ActTerm
from neurogenesis.envs.state import Frame
from neurogenesis.mc.v1 import observation_pb2
from neurogenesis.mc.v1.action_pb2 import AgentAction

N_EVENT_TYPES = len(observation_pb2.Event.Type.values())
INF = np.inf
STEP_DT = 0.5   # seconds per step: decimation 10


class FakeEnv:
    """Stands in for envs.core.Env without a server: frame, prev_frame, n_agents and step_dt."""

    def __init__(self, n: int = 3, step_dt: float = STEP_DT):
        self.step_dt = step_dt
        self.set_agents(n)

    def set_agents(self, n: int) -> None:
        """Like a reset with n agents."""
        sizes = {"n": n, "n_recipes": 4, "n_event_types": N_EVENT_TYPES}
        self.frame = Frame.zeros(sizes)
        self.prev_frame = Frame.zeros(sizes)

    @property
    def n_agents(self) -> int:
        return len(self.frame.alive)


class Spy:
    """A term that records what it was called with and writes nothing."""

    def __init__(self):
        self.calls = []

    def __call__(self, env, a, msgs, **params):
        self.calls.append({"env": env, "a": np.array(a), "msgs": msgs, "params": params})


def nothing(env, a, msgs, **params):
    pass


def turn(env, a, msgs):
    """A term that writes its column into each agent's message."""
    for i, msg in enumerate(msgs):
        msg.camera_dyaw = float(a[i, 0])


def manager(env=None, **terms) -> ActionManager:
    return ActionManager(ActionCfg(terms), env if env is not None else FakeEnv())


# --------------------------------------------------------------------------------------------------------- config


def test_config_defaults():
    t = ActTerm(nothing, dim=2)
    assert t.dim == 2 and t.params == {} and t.clip is None and t.scale == 1.0
    assert ActionCfg().terms == {}


def test_configs_share_no_defaults():
    a, b = ActTerm(nothing, dim=1), ActTerm(nothing, dim=1)
    a.params["x"] = 1
    assert b.params == {}
    c, d = ActionCfg(), ActionCfg()
    c.terms["move"] = a
    assert d.terms == {}


@pytest.mark.parametrize("scale", [0, 0.0, -1, -30.0])
def test_scale_must_be_positive(scale):
    with pytest.raises(ValueError):
        ActTerm(nothing, dim=1, scale=scale)


@pytest.mark.parametrize("dim", [0, -1])
def test_dim_must_be_at_least_one(dim):
    with pytest.raises(ValueError):
        ActTerm(nothing, dim=dim)


# ---------------------------------------------------------------------------------------------------------- space


def test_space_is_one_flat_box():
    m = manager(move=ActTerm(nothing, dim=1), look=ActTerm(nothing, dim=2), other=ActTerm(nothing, dim=3))
    assert isinstance(m.space, Box)
    assert m.space.shape == (6,)
    assert m.space.dtype == np.float32


def test_space_bounds_are_the_clip_in_config_order():
    m = manager(
        move=ActTerm(nothing, dim=1),
        turn=ActTerm(nothing, dim=1, clip=(-1, 1), scale=30.0),
        look=ActTerm(nothing, dim=2, clip=(-0.5, 2), scale=10.0),
    )
    np.testing.assert_array_equal(m.space.low, [-INF, -1, -0.5, -0.5])
    np.testing.assert_array_equal(m.space.high, [INF, 1, 2, 2])   # the policy's range: scale comes after


def test_term_spaces():
    m = manager(move=ActTerm(nothing, dim=1), look=ActTerm(nothing, dim=2, clip=(-1, 1), scale=5.0))
    assert list(m.term_spaces) == ["move", "look"]
    assert m.term_spaces["move"].shape == (1,) and m.term_spaces["look"].shape == (2,)
    np.testing.assert_array_equal(m.term_spaces["look"].low, [-1, -1])
    np.testing.assert_array_equal(m.term_spaces["look"].high, [1, 1])


def test_space_does_not_depend_on_the_number_of_agents():
    terms = dict(move=ActTerm(nothing, dim=1), turn=ActTerm(nothing, dim=1, clip=(-1, 1)))
    assert manager(FakeEnv(1), **terms).space == manager(FakeEnv(7), **terms).space


def test_no_terms():
    env = FakeEnv(3)
    m = ActionManager(ActionCfg(), env)
    assert m.space.shape == (0,)
    msgs = m.process(np.zeros((3, 0)))
    assert [x.agent_id for x in msgs] == [0, 1, 2]
    assert all(x == AgentAction(agent_id=x.agent_id) for x in msgs)


# -------------------------------------------------------------------------------------------------------- process


@pytest.mark.parametrize("shape", [(3, 1), (3, 3), (2, 2), (4, 2), (2,), (3, 2, 1)])
def test_wrong_shape_raises(shape):
    m = manager(FakeEnv(3), move=ActTerm(nothing, dim=1), turn=ActTerm(nothing, dim=1))
    with pytest.raises(ValueError):
        m.process(np.zeros(shape))


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_non_finite_actions_raise(bad):
    """A diverged policy must not reach the server (it drops a NaN turn silently), even where a clip would hide it."""
    m = manager(FakeEnv(3), move=ActTerm(nothing, dim=1, clip=(-1, 1)), turn=ActTerm(nothing, dim=1))
    a = np.zeros((3, 2))
    a[1, 0] = bad
    with pytest.raises(ValueError):
        m.process(a)


def test_one_message_per_agent_in_order():
    msgs = manager(FakeEnv(4), move=ActTerm(nothing, dim=1)).process(np.zeros((4, 1)))
    assert len(msgs) == 4
    assert all(isinstance(x, AgentAction) for x in msgs)
    assert [x.agent_id for x in msgs] == [0, 1, 2, 3]


def test_messages_start_empty():
    """A term that writes nothing leaves every field off or zero (no keys, no camera, no one-shots)."""
    msgs = manager(move=ActTerm(nothing, dim=2)).process(np.ones((3, 2)))
    assert all(x == AgentAction(agent_id=i) for i, x in enumerate(msgs))


def test_each_term_gets_its_own_columns_in_config_order():
    first, second, third = Spy(), Spy(), Spy()
    actions = np.arange(3 * 6, dtype=np.float32).reshape(3, 6)
    manager(a=ActTerm(first, dim=1), b=ActTerm(second, dim=3), c=ActTerm(third, dim=2)).process(actions)
    np.testing.assert_array_equal(first.calls[0]["a"], actions[:, 0:1])
    np.testing.assert_array_equal(second.calls[0]["a"], actions[:, 1:4])
    np.testing.assert_array_equal(third.calls[0]["a"], actions[:, 4:6])


def test_term_receives_env_messages_and_params():
    env, spy = FakeEnv(2), Spy()
    msgs = manager(env, move=ActTerm(spy, dim=1, params={"speed": 2, "name": "x"})).process(np.zeros((2, 1)))
    (call,) = spy.calls
    assert call["env"] is env
    assert call["msgs"] is msgs   # the same messages it returns: terms write into them in place
    assert call["params"] == {"speed": 2, "name": "x"}


def test_every_term_is_called_once_per_process():
    a, b = Spy(), Spy()
    m = manager(a=ActTerm(a, dim=1), b=ActTerm(b, dim=1))
    m.process(np.zeros((3, 2)))
    m.process(np.zeros((3, 2)))
    assert len(a.calls) == 2 and len(b.calls) == 2


def test_clip_then_scale():
    spy = Spy()
    m = manager(FakeEnv(4), turn=ActTerm(spy, dim=1, clip=(-1, 1), scale=30.0))
    m.process(np.array([[3.0], [-0.5], [0.25], [-7.0]]))
    np.testing.assert_allclose(spy.calls[0]["a"][:, 0], [30.0, -15.0, 7.5, -30.0])   # scale first would give ±1


def test_no_clip_only_scales():
    spy = Spy()
    manager(FakeEnv(2), turn=ActTerm(spy, dim=1, scale=2.0)).process(np.array([[100.0], [-3.0]]))
    np.testing.assert_allclose(spy.calls[0]["a"][:, 0], [200.0, -6.0])


def test_raw_and_processed_are_kept():
    m = manager(
        FakeEnv(2),
        move=ActTerm(nothing, dim=1),
        turn=ActTerm(nothing, dim=1, clip=(-1, 1), scale=30.0),
    )
    actions = np.array([[0.5, 2.0], [-1.0, -0.5]])
    m.process(actions)
    assert m.raw.dtype == np.float32 and m.processed.dtype == np.float32
    np.testing.assert_allclose(m.raw, actions)
    np.testing.assert_allclose(m.processed, [[0.5, 30.0], [-1.0, -15.0]])


def test_callers_array_is_never_changed():
    m = manager(FakeEnv(2), turn=ActTerm(nothing, dim=1, clip=(-1, 1), scale=30.0))
    actions = np.array([[3.0], [-0.5]], dtype=np.float32)
    before = actions.copy()
    m.process(actions)
    np.testing.assert_array_equal(actions, before)
    actions[:] = 99   # and what the manager kept does not follow later changes
    np.testing.assert_allclose(m.raw, before)


def test_array_likes_and_integers_are_accepted():
    m = manager(FakeEnv(2), move=ActTerm(nothing, dim=1), turn=ActTerm(nothing, dim=1))
    msgs = m.process([[1, 0], [0, -1]])
    assert len(msgs) == 2
    assert m.raw.dtype == np.float32


def test_every_process_builds_new_messages():
    m = manager(FakeEnv(2), turn=ActTerm(turn, dim=1))
    first = m.process(np.array([[0.5], [1.0]]))
    second = m.process(np.array([[-0.5], [0.0]]))
    assert [x.camera_dyaw for x in first] == [0.5, 1.0]
    assert [x.camera_dyaw for x in second] == [-0.5, 0.0]


def test_works_with_more_agents_after_a_reset():
    """Built on a one-agent placeholder, used after a reset with more agents."""
    env = FakeEnv(1)
    m = manager(env, move=ActTerm(nothing, dim=1))
    env.set_agents(5)
    assert [x.agent_id for x in m.process(np.zeros((5, 1)))] == [0, 1, 2, 3, 4]
    with pytest.raises(ValueError):
        m.process(np.zeros((1, 1)))
