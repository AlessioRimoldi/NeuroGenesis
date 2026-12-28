"""RLEnv: the env as an RL environment, with rewards, terminations and auto-reset (no server: a scripted fake client).
Written before the code (test-first).

Contract:
- RLEnvCfg(EnvCfg) adds rewards (RewardCfg), terminations (TerminationCfg) and episode_length_s (60.0).
  RLEnv(Env); both take a client: Env(cfg, client=None) and RLEnv(cfg, client=None) use it instead of connecting.
- max_episode_length = ceil(episode_length_s / step_dt) steps.
- reset(seed=None) -> (obs, info): a new world episode; info["active"] (N,) bool, everyone True. Nothing that
  happened during the reset (settle ticks) is rewarded, and every episode sum starts at zero.
- Episode seeds: cfg.seed, then +1 for every following reset (auto-resets included); reset(seed=s) restarts the
  sequence at s, so the resets after a seeded one are reproducible.
- Env(cfg) needs at least one agent (ValueError, before connecting); it works on its own copy of cfg, so envs built
  from one cfg share no term state. step() before the first reset() raises RuntimeError.
- Env.reset(seed=None) -> (obs, info) and Env.step(actions) -> (obs, info), info {} (IsaacLab's base env).
- env.rng: a numpy Generator seeded with each episode's seed at reset (observation noise draws from it), so the same
  seed gives the same noisy observations.
- Observation terms with state (see ObservationManager.reset) start over for everyone at every reset, before the
  first observation, and for an agent that ended, from its next observation on.
- step(actions) -> (obs, reward, terminated, truncated, info): reward (N,) float32, terminated and truncated (N,) bool.
  - Only agents active before the step take part: the others send no input (no keys, no turn), get reward 0 and are
    neither terminated nor truncated.
  - terminated: the termination terms without time_out, or the server reporting the agent dead for good
    (AgentObs.terminated); truncated: the time_out terms.
  - An agent that ended (terminated or truncated) has its episode sums in info["episode"] ({reward term: sums of the
    agents that ended this step, in agent order}; only on steps where some agent ended), and its sums start over.
  - It stays active only if it respawned (died this step and is alive again): a new trajectory. Otherwise (dead for
    good, or ended by any other term) it is inactive until the world resets.
  - When no agent is active any more (e.g. everyone timed out), the world resets: info["final_obs"] is this step's
    observation and obs the new episode's first one (info["final_obs"] only on such steps).
  - info["active"]: which agents the returned obs belongs to (all True after a world reset).
"""

import numpy as np
import pytest

from neurogenesis.envs.core import Env, EnvCfg
from neurogenesis.envs.managers import (
    ActionCfg,
    ActTerm,
    DoneTerm,
    ObservationCfg,
    ObsGroup,
    ObsTerm,
    RewardCfg,
    RewTerm,
    TerminationCfg,
)
from neurogenesis.mc.agent import AgentCfg
from neurogenesis.mc.v1 import observation_pb2
from neurogenesis.mc.v1.action_pb2 import AgentAction

from fake_server import UNREACHABLE, FakeClient, sent

try:
    from neurogenesis.envs.rl_env import RLEnv, RLEnvCfg
except ImportError as e:   # not written yet: fail every test with this message instead of breaking collection
    MISSING = e
else:
    MISSING = None

Event = observation_pb2.Event


@pytest.fixture(autouse=True)
def _implemented():
    if MISSING is not None:
        pytest.fail(f"not implemented yet: {MISSING}")


# ---------------------------------------------------------------------------------------------- terms and configs
# Local terms, so these tests do not depend on the mdp library.


def tick(env):
    return np.full((env.n_agents, 1), env.frame.episode_tick, dtype=np.float32)


def health(env):
    return env.frame.health[:, None]


def go(env, a, msgs):
    for i, m in enumerate(msgs):
        m.forward = bool(a[i, 0] > 0)


def turn(env, a, msgs):
    for i, m in enumerate(msgs):
        m.camera_dyaw = 10.0 * float(a[i, 0])


def items(env):
    return env.frame.event_amount[:, Event.PICKED_UP]


def ones(env):
    return np.ones(env.n_agents)


def deaths(env):
    return env.frame.event_count[:, Event.DEATH] > 0


def hurt(env):
    """A termination that is not a death: it keeps firing while the agent stays hurt."""
    return env.frame.health < 5


def late(env):
    return np.full(env.n_agents, env.episode_length >= env.max_episode_length)


class Steps:
    """An observation term with state: how many observations each agent has had since its last reset."""

    def __init__(self):
        self.count = None

    def __call__(self, env):
        if self.count is None or len(self.count) != env.n_agents:
            self.count = np.zeros(env.n_agents, dtype=np.float32)
        self.count += 1
        return self.count[:, None].copy()

    def reset(self, agents=None):
        if agents is None:
            self.count = None
        else:
            self.count[agents] = 0


def with_steps():
    return ObservationCfg({"policy": ObsGroup({"steps": ObsTerm(Steps())})})


OBSERVATIONS = ObservationCfg({"policy": ObsGroup({"tick": ObsTerm(tick), "health": ObsTerm(health)})})
ACTIONS = ActionCfg({"go": ActTerm(go), "turn": ActTerm(turn)})
ITEMS = RewardCfg({"items": RewTerm(items, 1.0)})
DEATHS_AND_TIME_OUT = TerminationCfg({"deaths": DoneTerm(deaths), "late": DoneTerm(late, time_out=True)})


def make_cfg(n=2, cfg_class=None, **kw):
    cfg_class = cfg_class or RLEnvCfg
    base = dict(host="127.0.0.1", port=UNREACHABLE, connection_timeout=0.2, decimation=10,
                agents=[AgentCfg(f"a{i}") for i in range(n)], observations=OBSERVATIONS, actions=ACTIONS)
    if cfg_class is RLEnvCfg:
        base.update(rewards=ITEMS, terminations=DEATHS_AND_TIME_OUT, episode_length_s=60.0)
    return cfg_class(**{**base, **kw})


def make_env(n=2, **kw):
    fake = FakeClient()
    return RLEnv(make_cfg(n, **kw), client=fake), fake


def idle(env):
    """A step in which every agent does nothing."""
    return env.step(np.zeros((env.n_agents, 2)))


# ---------------------------------------------------------------------------------------------------- config, client


def test_cfg_extends_the_env_cfg():
    assert issubclass(RLEnvCfg, EnvCfg) and issubclass(RLEnv, Env)
    cfg = RLEnvCfg()
    assert cfg.episode_length_s == 60.0
    assert cfg.rewards.terms == {} and cfg.terminations.terms == {}


def test_cfgs_share_no_defaults():
    a, b = RLEnvCfg(), RLEnvCfg()
    assert a.rewards is not b.rewards and a.terminations is not b.terminations


def test_env_uses_the_given_client():
    fake = FakeClient()
    env = Env(make_cfg(2, cfg_class=EnvCfg), client=fake)
    obs, info = env.reset()
    assert fake.resets and obs["policy"].shape == (2, 2) and info == {}
    obs, info = env.step(np.zeros((2, 2)))
    assert len(fake.steps) == 1 and obs["policy"].shape == (2, 2) and info == {}


@pytest.mark.parametrize("cfg_class", [EnvCfg, None])
def test_an_env_needs_agents(cfg_class):
    env_class = Env if cfg_class is EnvCfg else RLEnv
    with pytest.raises(ValueError):
        env_class(make_cfg(0, cfg_class=cfg_class))   # no client given: must fail before trying to connect


@pytest.mark.parametrize("cfg_class", [EnvCfg, None])
def test_step_before_reset_raises(cfg_class):
    env_class = Env if cfg_class is EnvCfg else RLEnv
    env = env_class(make_cfg(2, cfg_class=cfg_class), client=FakeClient())
    with pytest.raises(RuntimeError):
        env.step(np.zeros((2, 2)))


def test_envs_built_from_one_cfg_share_no_state():
    cfg = make_cfg(2, observations=with_steps())
    a, b = RLEnv(cfg, client=FakeClient()), RLEnv(cfg, client=FakeClient())
    assert a.cfg is not cfg and b.cfg is not cfg
    a.reset()
    b.reset()
    for _ in range(3):
        idle(a)
    obs, *_ = idle(b)
    np.testing.assert_array_equal(obs["policy"], [[2], [2]])


def noisy():
    def jitter(x, rng):
        return x + rng.normal(size=x.shape)
    return ObservationCfg({"policy": ObsGroup({"health": ObsTerm(health, noise=jitter)}, noisy=True)})


def test_noise_is_reproducible_with_the_seed():
    env, _ = make_env(2, observations=noisy())
    first, _ = env.reset(seed=3)
    then, *_ = idle(env)
    again, _ = env.reset(seed=3)
    np.testing.assert_array_equal(again["policy"], first["policy"])
    np.testing.assert_array_equal(idle(env)[0]["policy"], then["policy"])
    other, _ = env.reset(seed=4)
    assert not np.array_equal(other["policy"], first["policy"])


def test_rl_env_uses_the_given_client():
    env, fake = make_env(2)
    env.reset()
    idle(env)
    assert len(fake.resets) == 1 and len(fake.steps) == 1
    assert fake.steps[0]["ticks"] == 10   # decimation


@pytest.mark.parametrize("decimation, seconds, steps", [(10, 2.0, 4), (10, 2.2, 5), (1, 1.0, 20), (5, 60.0, 240), (3, 0.6, 4)])
def test_max_episode_length(decimation, seconds, steps):
    env, _ = make_env(1, decimation=decimation, episode_length_s=seconds)
    assert env.max_episode_length == steps


# ----------------------------------------------------------------------------------------------------------- reset


def test_reset_returns_obs_and_info():
    env, _ = make_env(3)
    obs, info = env.reset()
    assert obs["policy"].shape == (3, 2) and obs["policy"].dtype == np.float32
    assert info["active"].dtype == np.bool_ and info["active"].tolist() == [True] * 3


def test_reset_passes_the_seed():
    env, fake = make_env(1)
    env.reset(seed=7)
    assert fake.resets[-1]["seed"] == 7


def test_seeds_count_up_from_the_cfg_seed():
    env, fake = make_env(1, seed=5)
    for _ in range(3):
        env.reset()
    assert [r["seed"] for r in fake.resets] == [5, 6, 7]


def test_a_seeded_reset_restarts_the_sequence():
    env, fake = make_env(1, seed=5, episode_length_s=0.5)   # one step
    env.reset()
    env.reset(seed=100)
    env.reset()
    idle(env)   # time-out: the auto-reset goes on with the sequence
    env.reset(seed=100)
    env.reset()
    assert [r["seed"] for r in fake.resets] == [5, 100, 101, 102, 100, 101]


def test_what_happens_during_the_reset_is_not_rewarded():
    env, fake = make_env(2, episode_length_s=1.0)   # two steps
    fake.give(0, 5)                                  # picked up while settling
    env.reset()
    _, reward, *_ = idle(env)
    assert reward.tolist() == [0.0, 0.0]
    *_, info = idle(env)                             # time-out
    np.testing.assert_allclose(info["episode"]["items"], [0.0, 0.0])


def test_reset_starts_the_sums_over():
    env, fake = make_env(1, episode_length_s=1.0)
    env.reset()
    fake.give(0, 2)
    idle(env)
    env.reset()
    idle(env)
    *_, info = idle(env)
    np.testing.assert_allclose(info["episode"]["items"], [0.0])


def test_reset_starts_the_observations_over():
    env, _ = make_env(2, observations=with_steps())
    env.reset()
    for _ in range(3):
        idle(env)
    obs, _ = env.reset()
    np.testing.assert_array_equal(obs["policy"], [[1], [1]])


def test_env_reset_starts_the_observations_over():
    fake = FakeClient()
    env = Env(make_cfg(2, cfg_class=EnvCfg, observations=with_steps()), client=fake)
    env.reset()
    env.step(np.zeros((2, 2)))
    np.testing.assert_array_equal(env.reset()[0]["policy"], [[1], [1]])


# ------------------------------------------------------------------------------------------------------------ step


def test_step_returns_one_value_per_agent():
    env, _ = make_env(3)
    env.reset()
    obs, reward, terminated, truncated, info = idle(env)
    assert obs["policy"].shape == (3, 2)
    assert reward.shape == (3,) and reward.dtype == np.float32
    assert terminated.shape == (3,) and terminated.dtype == np.bool_ and not terminated.any()
    assert truncated.shape == (3,) and truncated.dtype == np.bool_ and not truncated.any()
    assert info["active"].tolist() == [True] * 3
    assert "final_obs" not in info and "episode" not in info


def test_actions_reach_the_server():
    env, fake = make_env(2)
    env.reset()
    env.step(np.array([[1.0, 0.5], [-1.0, -1.0]]))
    assert (sent(fake, 0).forward, sent(fake, 0).camera_dyaw) == (True, 5.0)
    assert (sent(fake, 1).forward, sent(fake, 1).camera_dyaw) == (False, -10.0)


def test_reward_comes_from_what_happened_in_the_step():
    env, fake = make_env(3)
    env.reset()
    fake.give(1, 2)
    _, reward, *_ = idle(env)
    np.testing.assert_allclose(reward, [0, 2, 0])
    _, reward, *_ = idle(env)
    np.testing.assert_allclose(reward, [0, 0, 0])


@pytest.mark.parametrize("decimation", [1, 5, 10])
def test_rate_terms_are_per_second(decimation):
    env, _ = make_env(2, decimation=decimation, rewards=RewardCfg({"alive": RewTerm(ones, 2.0, rate=True)}))
    env.reset()
    _, reward, *_ = idle(env)
    np.testing.assert_allclose(reward, [2.0 * env.step_dt] * 2, rtol=1e-6)


# -------------------------------------------------------------------------------------------- time-out, auto-reset


def test_time_out_truncates_everyone_and_resets_the_world():
    env, fake = make_env(2, episode_length_s=1.5)   # three steps
    env.reset()
    for _ in range(2):
        _, _, terminated, truncated, info = idle(env)
        assert not truncated.any() and "final_obs" not in info
    obs, _, terminated, truncated, info = idle(env)
    assert truncated.tolist() == [True, True] and not terminated.any()
    assert len(fake.resets) == 2
    np.testing.assert_allclose(info["final_obs"]["policy"][:, 0], [40, 40])   # the last: 10 settle ticks + 3 x 10
    np.testing.assert_allclose(obs["policy"][:, 0], [10, 10])                 # the new episode's first: settle ticks
    assert info["active"].tolist() == [True, True]
    assert env.episode_length == 0


def test_the_new_episode_counts_from_zero():
    env, _ = make_env(1, episode_length_s=1.0)   # two steps
    env.reset()
    idle(env)
    idle(env)   # time-out and reset
    _, _, _, truncated, _ = idle(env)
    assert not truncated.any()
    _, _, _, truncated, _ = idle(env)
    assert truncated.all()


def test_each_world_episode_gets_a_new_seed():
    env, fake = make_env(1, episode_length_s=0.5)   # one step
    env.reset()
    idle(env)
    idle(env)
    seeds = [r["seed"] for r in fake.resets]
    assert len(seeds) == 3 and len(set(seeds)) == 3


def test_episode_sums_at_the_time_out():
    env, fake = make_env(3, episode_length_s=1.5)
    env.reset()
    fake.give(0, 1)
    idle(env)
    fake.give(0, 2)
    fake.give(2, 4)
    *_, info = idle(env)
    assert "episode" not in info
    fake.give(1, 1)   # in the last step: still counts
    _, reward, _, _, info = idle(env)
    np.testing.assert_allclose(reward, [0, 1, 0])
    np.testing.assert_allclose(info["episode"]["items"], [3, 1, 4])


def test_sums_start_over_in_the_next_world_episode():
    env, fake = make_env(1, episode_length_s=1.0)
    env.reset()
    fake.give(0, 5)
    idle(env)
    idle(env)   # time-out and reset
    fake.give(0, 1)
    idle(env)
    *_, info = idle(env)
    np.testing.assert_allclose(info["episode"]["items"], [1])


# ---------------------------------------------------------------------------------------------------------- deaths


def test_death_with_respawn_starts_a_new_trajectory():
    env, fake = make_env(2, episode_length_s=2.0)   # four steps
    env.reset()
    fake.give(0, 1)
    idle(env)
    fake.die(0, respawn=True)
    _, _, terminated, truncated, info = idle(env)
    assert terminated.tolist() == [True, False] and not truncated.any()
    np.testing.assert_allclose(info["episode"]["items"], [1])   # agent 0's trajectory, the only one that ended
    assert info["active"].tolist() == [True, True] and "final_obs" not in info
    assert len(fake.resets) == 1
    fake.give(0, 2)
    _, reward, terminated, _, info = idle(env)
    np.testing.assert_allclose(reward, [2, 0])                  # still playing
    assert not terminated.any() and "episode" not in info
    *_, info = idle(env)                                          # time-out
    np.testing.assert_allclose(info["episode"]["items"], [2, 0])   # the new trajectory counted from zero


def test_an_agent_that_ended_starts_its_observations_over():
    env, fake = make_env(2, observations=with_steps())
    env.reset()                                                   # steps [1, 1]
    idle(env)                                                     # [2, 2]
    fake.die(0, respawn=True)
    obs, _, terminated, _, _ = idle(env)                          # [3, 3]: a0's last obs of the old trajectory
    assert terminated.tolist() == [True, False]
    np.testing.assert_array_equal(obs["policy"], [[3], [3]])
    obs, *_ = idle(env)
    np.testing.assert_array_equal(obs["policy"], [[1], [4]])


def test_death_for_good_ends_the_agent():
    env, fake = make_env(2, rewards=RewardCfg({"items": RewTerm(items, 1.0), "alive": RewTerm(ones, 1.0)}))
    env.reset()
    fake.die(1, respawn=False)
    _, reward, terminated, _, info = idle(env)
    assert terminated.tolist() == [False, True]
    assert info["active"].tolist() == [True, False]
    assert reward[1] == 1.0   # the death step itself still counts
    for _ in range(3):
        fake.give(1, 5)       # whatever the server says about it now, it is out
        _, reward, terminated, truncated, info = idle(env)
        assert reward[1] == 0.0 and not terminated[1] and not truncated[1]   # terminated once, not every step
        assert info["active"].tolist() == [True, False]
    assert len(fake.resets) == 1   # the world goes on while agent 0 plays


def test_inactive_agents_send_no_input():
    env, fake = make_env(2)
    env.reset()
    fake.die(1, respawn=False)
    idle(env)
    env.step(np.ones((2, 2)))
    assert sent(fake, 0).forward
    msg = sent(fake, 1)
    assert msg is None or msg == AgentAction(agent_id=1)


def test_server_termination_ends_an_agent_without_a_death_term():
    env, fake = make_env(2, terminations=TerminationCfg({"late": DoneTerm(late, time_out=True)}))
    env.reset()
    fake.set(1, alive=False, terminated=True)
    _, _, terminated, _, info = idle(env)
    assert terminated.tolist() == [False, True]
    assert info["active"].tolist() == [True, False]
    _, _, terminated, _, _ = idle(env)
    assert not terminated.any()


def test_other_terminations_end_the_agent_until_the_world_resets():
    """An agent ended by a term that is not a death cannot start over on its own: it waits for the world reset."""
    env, fake = make_env(2, terminations=TerminationCfg({"hurt": DoneTerm(hurt)}))
    env.reset()
    fake.set(0, health=3.0)   # stays hurt: the term keeps firing
    _, _, terminated, _, info = idle(env)
    assert terminated.tolist() == [True, False]
    assert info["active"].tolist() == [False, True]
    for _ in range(2):
        _, reward, terminated, _, info = idle(env)
        assert not terminated.any() and info["active"].tolist() == [False, True]


def test_the_world_resets_when_no_agent_is_left():
    env, fake = make_env(2, episode_length_s=60.0)
    env.reset()
    fake.die(0, respawn=False)
    _, _, terminated, _, info = idle(env)
    assert "final_obs" not in info and len(fake.resets) == 1
    fake.die(1, respawn=False)
    obs, _, terminated, truncated, info = idle(env)
    assert terminated.tolist() == [False, True] and not truncated.any()
    assert "final_obs" in info and len(fake.resets) == 2
    np.testing.assert_allclose(info["final_obs"]["policy"][:, 1], [0, 0])   # both dead in the last observation
    np.testing.assert_allclose(obs["policy"][:, 1], [20, 20])               # back in the new episode
    assert info["active"].tolist() == [True, True]


def test_one_agent_dying_for_good_resets_the_world_at_once():
    env, fake = make_env(1)
    env.reset()
    fake.die(0, respawn=False)
    _, _, terminated, _, info = idle(env)
    assert terminated.tolist() == [True]
    assert "final_obs" in info and info["active"].tolist() == [True]
    assert len(fake.resets) == 2


def test_an_agent_that_ended_is_not_reported_again_at_the_time_out():
    env, fake = make_env(3, episode_length_s=1.5)
    env.reset()
    fake.give(1, 2)
    fake.die(1, respawn=False)
    *_, info = idle(env)
    np.testing.assert_allclose(info["episode"]["items"], [2])
    fake.give(0, 1)
    idle(env)
    _, _, terminated, truncated, info = idle(env)   # time-out
    assert truncated.tolist() == [True, False, True] and not terminated.any()
    np.testing.assert_allclose(info["episode"]["items"], [1, 0])   # agents 0 and 2, in agent order
