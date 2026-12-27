"""RLEnv against a live server (pytest -m server): time-out and auto-reset, rewards from real pickups, real deaths.
Written before the code (test-first); the contract is in test_rl_env.py.
"""

import os

import numpy as np
import pytest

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
from neurogenesis.mc.scene import SceneCfg
from neurogenesis.mc.v1 import observation_pb2

try:
    from neurogenesis.envs.rl_env import RLEnv, RLEnvCfg
except ImportError as e:
    MISSING = e
else:
    MISSING = None

pytestmark = pytest.mark.server

HOST = os.environ.get("NG_HOST", "127.0.0.1")
PORT = int(os.environ.get("NG_CONTROL_PORT", "25570"))
Event = observation_pb2.Event

ON_GROUND = (16.5, 64.0, 16.5)
FALLING = (12.5, 84.0, 12.5)   # with 4 health: dies on landing, about 2 steps in


@pytest.fixture(autouse=True)
def _implemented():
    if MISSING is not None:
        pytest.fail(f"not implemented yet: {MISSING}")


def tick(env):
    return np.full((env.n_agents, 1), env.frame.episode_tick, dtype=np.float32)


def health(env):
    return env.frame.health[:, None]


def go(env, a, msgs):
    for i, m in enumerate(msgs):
        m.forward = bool(a[i, 0] > 0)


def items(env):
    return env.frame.event_amount[:, Event.PICKED_UP]


def ones(env):
    return np.ones(env.n_agents)


def deaths(env):
    return env.frame.event_count[:, Event.DEATH] > 0


def late(env):
    return np.full(env.n_agents, env.episode_length >= env.max_episode_length)


def make_env(agents, episode_length_s=10.0, rewards=None):
    cfg = RLEnvCfg(
        host=HOST, port=PORT, connection_timeout=10.0, timeout=60.0, decimation=10, seed=1, scene=SceneCfg(),
        agents=agents,
        observations=ObservationCfg({"policy": ObsGroup({"tick": ObsTerm(tick), "health": ObsTerm(health)})}),
        actions=ActionCfg({"go": ActTerm(go)}),
        rewards=rewards or RewardCfg({"items": RewTerm(items, 1.0)}),
        terminations=TerminationCfg({"deaths": DoneTerm(deaths), "late": DoneTerm(late, time_out=True)}),
        episode_length_s=episode_length_s,
    )
    return RLEnv(cfg)


def idle(env):
    return env.step(np.zeros((env.n_agents, 1)))


def test_time_out_resets_the_world():
    with make_env([AgentCfg("a", pos=ON_GROUND)], episode_length_s=1.0) as env:   # two steps
        env.reset()
        _, _, _, truncated, info = idle(env)
        assert not truncated.any() and "final_obs" not in info
        obs, _, terminated, truncated, info = idle(env)
        assert truncated.tolist() == [True] and not terminated.any()
        assert info["final_obs"]["policy"][0, 0] > obs["policy"][0, 0]   # the new episode started over
        assert info["active"].tolist() == [True] and env.episode_length == 0


def test_items_picked_up_are_the_reward(rcon):
    with make_env([AgentCfg("a", pos=ON_GROUND)], episode_length_s=1.5) as env:   # three steps
        env.reset()
        x, y, z = env.frame.pos[0]
        out = rcon.command(f"execute in {env.client.episode.level} run summon minecraft:item {x} {y + 0.5} {z} "
                           '{Item:{id:"minecraft:apple",count:3}}')
        assert "Summoned" in out, out
        _, reward, *_ = idle(env)
        assert reward.tolist() == [3.0]
        apple = list(env.client.spec.item_vocab).index("minecraft:apple")
        assert env.frame.inv_count[0][env.frame.inv_item[0] == apple].sum() == 3   # the inventory agrees
        idle(env)
        *_, info = idle(env)   # time-out
        np.testing.assert_allclose(info["episode"]["items"], [3.0])


def test_death_for_good_ends_only_that_agent():
    agents = [AgentCfg("faller", pos=FALLING, health=4), AgentCfg("stander", pos=ON_GROUND)]
    with make_env(agents, rewards=RewardCfg({"alive": RewTerm(ones, 1.0)})) as env:
        env.reset()
        ended_at = []
        for k in range(8):
            _, reward, terminated, truncated, info = idle(env)
            assert not truncated.any() and "final_obs" not in info
            assert not terminated[1]
            if terminated[0]:
                ended_at.append(k)
            elif ended_at:
                assert reward.tolist() == [0.0, 1.0]
                assert info["active"].tolist() == [False, True]
        assert len(ended_at) == 1, "the faller should be terminated exactly once"


def test_death_with_respawn_continues():
    with make_env([AgentCfg("faller", pos=FALLING, health=4, respawn_on_death=True)]) as env:
        env.reset()
        ended_at = []
        for k in range(8):
            _, _, terminated, _, info = idle(env)
            assert info["active"].tolist() == [True] and "final_obs" not in info
            if terminated[0]:
                ended_at.append(k)
                assert info["episode"]["items"].shape == (1,)
        assert len(ended_at) == 1, "the faller should die exactly once"


def test_the_last_agent_dying_resets_the_world():
    with make_env([AgentCfg("faller", pos=FALLING, health=4)]) as env:
        env.reset()
        for _ in range(8):
            obs, _, terminated, _, info = idle(env)
            if terminated[0]:
                break
        assert terminated[0], "the faller never died"
        assert "final_obs" in info and info["active"].tolist() == [True]
        assert env.episode_length == 0 and obs["policy"][0, 1] > 0   # alive in the new episode
