"""Gymnasium and PettingZoo adapters on the RLEnv (no server: the scripted fake client). Written before the code.

Contract (envs/adapters.py):
- GymnasiumAdapter(env, group="policy") and PettingZooAdapter(env, group="policy") wrap an RLEnv. `group` picks the
  observation group: its per-agent space from env.observation_manager.spaces; group=None gives a Dict of all groups.
  The action space is env.action_manager.space. close() closes the env.
- No double reset: when a step ended the world episode (the RLEnv reset it on its own), it returns the final
  observation, and the next reset() without a seed returns the new episode's first observation without resetting the
  server again. reset(seed=s) always resets. Every returned observation and info is new data.
- Gymnasium: exactly one agent (else ValueError); metadata {"render_modes": []}, render_mode None;
  reset(seed=None, options=None) -> (obs, info) calls super().reset(seed=seed); step(action (dim,)) ->
  (obs, float reward, bool terminated, bool truncated, info); info["episode"] = {term: float} when the trajectory
  ends. After a death with respawn (terminated), the next reset() resets the world.
- PettingZoo: possible_agents = the AgentCfg names, agents = the live ones; observation_space(agent) and
  action_space(agent) return the same object every call; reset(seed=None, options=None) -> (obs, infos);
  step(actions) -> (obs, rewards, terminations, truncations, infos), dicts keyed by the agents live before the step.
  Agents missing from `actions`, and agents that left, send zeros; an unknown name raises KeyError. An agent that ended gets its final
  observation and infos[agent]["episode"] and leaves `agents` for good (PettingZoo never revives agents, so a
  respawned agent leaves too). When `agents` is empty, reset() reuses the world the RLEnv already reset, or resets it.
"""

import warnings

import numpy as np
import pytest
from gymnasium.spaces import Dict
from gymnasium.utils.env_checker import check_env
from pettingzoo.test import parallel_api_test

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
from neurogenesis.envs.rl_env import RLEnv, RLEnvCfg
from neurogenesis.mc.agent import AgentCfg
from neurogenesis.mc.v1 import observation_pb2
from neurogenesis.mc.v1.action_pb2 import AgentAction

from fake_server import UNREACHABLE, FakeClient, sent

try:
    from neurogenesis.envs.adapters import GymnasiumAdapter, PettingZooAdapter
except ImportError as e:   # not written yet: fail every test with this message instead of breaking collection
    MISSING = e
else:
    MISSING = None

Event = observation_pb2.Event


@pytest.fixture(autouse=True)
def _implemented():
    if MISSING is not None:
        pytest.fail(f"not implemented yet: {MISSING}")


# ------------------------------------------------------------------------------------------------ terms and configs
# Bounded spaces (clip), so the checkers have nothing to warn about.


def tick(env):
    return np.full((env.n_agents, 1), env.frame.episode_tick, dtype=np.float32)


def health(env):
    return env.frame.health[:, None]


def food(env):
    return env.frame.food[:, None]


def go(env, a, msgs):
    for i, m in enumerate(msgs):
        m.forward = bool(a[i, 0] > 0)


def turn(env, a, msgs):
    for i, m in enumerate(msgs):
        m.camera_dyaw = 10.0 * float(a[i, 0])


def items(env):
    return env.frame.event_amount[:, Event.PICKED_UP]


def deaths(env):
    return env.frame.event_count[:, Event.DEATH] > 0


def late(env):
    return np.full(env.n_agents, env.episode_length >= env.max_episode_length)


def flat_health(env):
    """One value per agent, shape (N,): each agent's observation is a 0-d array."""
    return env.frame.health


OBSERVATIONS = ObservationCfg({
    "policy": ObsGroup({"tick": ObsTerm(tick, clip=(0, 1e6)), "health": ObsTerm(health, clip=(0, 20))}),
    "extra": ObsGroup({"food": ObsTerm(food, clip=(0, 20))}, concatenate=False),
})
FLAT = ObservationCfg({"policy": ObsGroup({"health": ObsTerm(flat_health, clip=(0, 20))}, concatenate=False)})
ACTIONS = ActionCfg({"go": ActTerm(go, clip=(-1, 1)), "turn": ActTerm(turn, clip=(-1, 1))})


def make_rl_env(n, episode_length_s=1.5, respawn=False, observations=OBSERVATIONS):
    """An RLEnv on the fake server; 1.5 s at decimation 10 is three steps."""
    fake = FakeClient()
    cfg = RLEnvCfg(
        host="127.0.0.1", port=UNREACHABLE, connection_timeout=0.2, decimation=10, seed=5,
        agents=[AgentCfg(f"a{i}", respawn_on_death=respawn) for i in range(n)],
        observations=observations, actions=ACTIONS,
        rewards=RewardCfg({"items": RewTerm(items, 1.0)}),
        terminations=TerminationCfg({"deaths": DoneTerm(deaths), "late": DoneTerm(late, time_out=True)}),
        episode_length_s=episode_length_s,
    )
    return RLEnv(cfg, client=fake), fake


def gym(**kw):
    env, fake = make_rl_env(1, **kw)
    return GymnasiumAdapter(env), env, fake


def pz(n=3, **kw):
    env, fake = make_rl_env(n, **kw)
    return PettingZooAdapter(env), env, fake


def no_input(msg, i):
    return msg is None or msg == AgentAction(agent_id=i)


# --------------------------------------------------------------------------------------------------------- Gymnasium


def test_gym_passes_check_env():
    adapter, _, _ = gym()
    with warnings.catch_warnings():   # the checkers report most problems as warnings
        warnings.simplefilter("error")
        check_env(adapter, skip_render_check=True)   # nothing to render


def test_gym_one_value_per_agent_terms_pass_check_env():
    adapter, _, _ = gym(observations=FLAT)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        check_env(adapter, skip_render_check=True)
    obs, _ = adapter.reset()
    assert isinstance(obs["health"], np.ndarray) and obs["health"].shape == ()


def test_gym_spaces_are_the_group_and_action_spaces():
    adapter, env, _ = gym()
    assert adapter.observation_space == env.observation_manager.spaces["policy"]
    assert adapter.action_space == env.action_manager.space
    assert adapter.metadata["render_modes"] == [] and adapter.render_mode is None


def test_gym_reset_and_step_types():
    adapter, _, _ = gym()
    obs, info = adapter.reset(seed=1)
    assert isinstance(obs, np.ndarray) and obs.shape == (2,) and obs.dtype == np.float32
    assert obs in adapter.observation_space and isinstance(info, dict)
    obs, reward, terminated, truncated, info = adapter.step(np.zeros(2, dtype=np.float32))
    assert obs.shape == (2,) and obs in adapter.observation_space
    assert isinstance(reward, float)
    assert isinstance(terminated, (bool, np.bool_)) and isinstance(truncated, (bool, np.bool_))
    assert not terminated and not truncated
    assert isinstance(info, dict) and "episode" not in info


def test_gym_actions_and_rewards():
    adapter, _, fake = gym()
    adapter.reset()
    fake.give(0, 3)
    _, reward, *_ = adapter.step(np.array([1.0, 0.5]))
    assert (sent(fake, 0).forward, sent(fake, 0).camera_dyaw) == (True, 5.0)
    assert reward == 3.0


def test_gym_time_out_returns_the_final_obs_and_reset_reuses_the_world():
    adapter, _, fake = gym()
    adapter.reset()
    fake.give(0, 2)
    for _ in range(2):
        adapter.step(np.zeros(2))
    obs, _, terminated, truncated, info = adapter.step(np.zeros(2))
    assert truncated and not terminated
    assert obs[0] == 40                      # the last observation: 10 settle ticks + 3 steps x 10
    assert info["episode"] == {"items": 2.0}
    assert len(fake.resets) == 2             # the RLEnv already reset the world
    obs, _ = adapter.reset()
    assert obs[0] == 10                      # the new episode's first observation: its settle ticks
    assert len(fake.resets) == 2             # without resetting the server again
    obs, _ = adapter.reset()
    assert len(fake.resets) == 3             # nothing to reuse any more


def test_gym_seeded_reset_always_resets():
    adapter, _, fake = gym()
    adapter.reset()
    for _ in range(3):
        adapter.step(np.zeros(2))            # time-out: the world was reset already
    adapter.reset(seed=9)
    assert len(fake.resets) == 3 and fake.resets[-1]["seed"] == 9


def test_gym_death_for_good():
    adapter, _, fake = gym()
    adapter.reset()
    fake.die(0, respawn=False)
    obs, _, terminated, truncated, info = adapter.step(np.zeros(2))
    assert terminated and not truncated
    assert obs[1] == 0                       # the final observation: dead
    assert info["episode"] == {"items": 0.0}
    obs, _ = adapter.reset()
    assert obs[1] == 20 and len(fake.resets) == 2


def test_gym_death_with_respawn_ends_the_episode():
    adapter, _, fake = gym(respawn=True)
    adapter.reset()
    fake.die(0, respawn=True)
    _, _, terminated, _, info = adapter.step(np.zeros(2))
    assert terminated and "episode" in info
    assert len(fake.resets) == 1             # the agent respawned: the RLEnv world goes on
    adapter.reset()
    assert len(fake.resets) == 2             # a Gymnasium episode is a world episode


def test_gym_needs_exactly_one_agent():
    env, _ = make_rl_env(2)
    with pytest.raises(ValueError):
        GymnasiumAdapter(env)


def test_gym_all_groups_as_a_dict():
    env, _ = make_rl_env(1)
    adapter = GymnasiumAdapter(env, group=None)
    assert isinstance(adapter.observation_space, Dict)
    assert list(adapter.observation_space.spaces) == ["policy", "extra"]
    obs, _ = adapter.reset()
    assert obs["policy"].shape == (2,) and obs["extra"]["food"].shape == (1,)
    assert obs in adapter.observation_space
    obs, *_ = adapter.step(np.zeros(2))
    assert obs in adapter.observation_space


def test_gym_other_group():
    env, _ = make_rl_env(1)
    adapter = GymnasiumAdapter(env, group="extra")
    obs, _ = adapter.reset()
    assert obs["food"].shape == (1,) and obs in adapter.observation_space


def test_gym_close():
    adapter, _, fake = gym()
    adapter.reset()
    adapter.close()
    assert fake.closed


# --------------------------------------------------------------------------------------------------------- PettingZoo


def test_pz_passes_the_parallel_api_test():
    adapter, _, _ = pz(3)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        parallel_api_test(adapter, num_cycles=20)


def test_pz_one_value_per_agent_terms_pass_the_parallel_api_test():
    adapter, _, _ = pz(observations=FLAT)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        parallel_api_test(adapter, num_cycles=20)
    obs, _ = adapter.reset()
    assert all(isinstance(o["health"], np.ndarray) and o["health"].shape == () for o in obs.values())


def test_pz_agents_are_the_agent_names():
    adapter, _, _ = pz(3)
    assert adapter.possible_agents == ["a0", "a1", "a2"]
    adapter.reset()
    assert adapter.agents == ["a0", "a1", "a2"]


def test_pz_spaces_are_the_same_objects():
    adapter, env, _ = pz(2)
    assert adapter.observation_space("a0") is adapter.observation_space("a0")
    assert adapter.action_space("a1") is adapter.action_space("a1")
    assert adapter.observation_space("a1") == env.observation_manager.spaces["policy"]
    assert adapter.action_space("a0") == env.action_manager.space


def test_pz_reset_and_step_dicts():
    adapter, _, fake = pz(3)
    obs, infos = adapter.reset(seed=1)
    assert set(obs) == set(infos) == {"a0", "a1", "a2"}
    for o in obs.values():
        assert o.shape == (2,) and o.dtype == np.float32 and o in adapter.observation_space("a0")
    fake.give(2, 4)
    obs, rewards, terminations, truncations, infos = adapter.step({a: np.zeros(2) for a in adapter.agents})
    for d in (obs, rewards, terminations, truncations, infos):
        assert set(d) == {"a0", "a1", "a2"}
    assert rewards == {"a0": 0.0, "a1": 0.0, "a2": 4.0} and all(isinstance(r, float) for r in rewards.values())
    assert not any(terminations.values()) and not any(truncations.values())
    assert all(isinstance(infos[a], dict) and "episode" not in infos[a] for a in infos)


def test_pz_actions_by_name_and_zeros_for_the_others():
    adapter, _, fake = pz(3)
    adapter.reset()
    adapter.step({"a1": np.array([1.0, 0.5])})
    assert (sent(fake, 1).forward, sent(fake, 1).camera_dyaw) == (True, 5.0)
    assert no_input(sent(fake, 0), 0) and no_input(sent(fake, 2), 2)


def test_pz_unknown_agent_raises():
    adapter, _, _ = pz(2)
    adapter.reset()
    with pytest.raises(KeyError):
        adapter.step({"nobody": np.zeros(2)})


def test_pz_an_agent_dead_for_good_leaves():
    adapter, _, fake = pz(3)
    adapter.reset()
    fake.die(1, respawn=False)
    obs, _, terminations, _, infos = adapter.step({})
    assert terminations == {"a0": False, "a1": True, "a2": False}
    assert obs["a1"][1] == 0 and infos["a1"]["episode"] == {"items": 0.0}
    assert adapter.agents == ["a0", "a2"]
    obs, rewards, *_ = adapter.step({})
    assert set(obs) == set(rewards) == {"a0", "a2"}


def test_pz_a_respawned_agent_leaves_and_is_not_revived():
    adapter, _, fake = pz(2, episode_length_s=60.0)
    adapter.reset()
    fake.die(0, respawn=True)
    _, _, terminations, _, _ = adapter.step({})
    assert terminations == {"a0": True, "a1": False}
    assert adapter.agents == ["a1"]
    for _ in range(2):
        fake.give(0, 5)   # still in the RLEnv world, but no longer in the PettingZoo episode
        obs, rewards, terminations, truncations, infos = adapter.step({"a0": np.ones(2), "a1": np.ones(2)})
        assert set(obs) == set(rewards) == set(terminations) == set(truncations) == set(infos) == {"a1"}
        assert adapter.agents == ["a1"]
        assert no_input(sent(fake, 0), 0)


def test_pz_time_out_ends_everyone_with_the_final_obs():
    adapter, _, fake = pz(2)
    adapter.reset()
    fake.give(1, 2)
    for _ in range(2):
        adapter.step({})
    obs, _, terminations, truncations, infos = adapter.step({})
    assert truncations == {"a0": True, "a1": True} and not any(terminations.values())
    assert obs["a0"][0] == 40 and obs["a1"][0] == 40   # the final observations: 10 settle ticks + 3 x 10
    assert infos["a1"]["episode"] == {"items": 2.0}
    assert adapter.agents == []
    assert len(fake.resets) == 2                       # the RLEnv already reset the world
    obs, _ = adapter.reset()
    assert len(fake.resets) == 2                       # reused, not reset again
    assert adapter.agents == ["a0", "a1"] and obs["a0"][0] == 10   # the new episode's first: its settle ticks


def test_pz_reset_resets_the_world_when_the_rl_env_did_not():
    """Respawned agents keep the RLEnv world going after the PettingZoo episode is over."""
    adapter, _, fake = pz(2)
    adapter.reset()
    fake.die(0, respawn=True)
    fake.die(1, respawn=False)
    adapter.step({})
    assert adapter.agents == [] and len(fake.resets) == 1
    adapter.reset()
    assert len(fake.resets) == 2 and adapter.agents == ["a0", "a1"]


def test_pz_reset_mid_episode_brings_everyone_back():
    adapter, _, fake = pz(3, episode_length_s=60.0)
    adapter.reset()
    fake.die(1, respawn=False)
    adapter.step({})
    assert adapter.agents == ["a0", "a2"]
    obs, infos = adapter.reset()
    assert adapter.agents == ["a0", "a1", "a2"] and set(obs) == set(infos) == {"a0", "a1", "a2"}
    assert len(fake.resets) == 2


def test_pz_seeded_reset_always_resets():
    adapter, _, fake = pz(2)
    adapter.reset()
    for _ in range(3):
        adapter.step({})
    adapter.reset(seed=9)
    assert len(fake.resets) == 3 and fake.resets[-1]["seed"] == 9


def test_pz_all_groups_as_a_dict():
    env, _ = make_rl_env(2)
    adapter = PettingZooAdapter(env, group=None)
    space = adapter.observation_space("a0")
    assert isinstance(space, Dict) and list(space.spaces) == ["policy", "extra"]
    obs, _ = adapter.reset()
    assert obs["a1"]["policy"].shape == (2,) and obs["a1"]["extra"]["food"].shape == (1,) and obs["a1"] in space


def test_pz_close():
    adapter, _, fake = pz(2)
    adapter.reset()
    adapter.close()
    assert fake.closed
