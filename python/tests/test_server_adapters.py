"""Gymnasium and PettingZoo adapters against a live server (pytest -m server), with the worm task's configs.
Written before the code; the contract is in test_adapters.py. check_env also checks that the server is deterministic:
the same seed and action give the same observation.
"""

import os
import warnings

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env
from pettingzoo.test import parallel_api_test

from neurogenesis.envs.rl_env import RLEnv, RLEnvCfg
from neurogenesis.mc.agent import AgentCfg
from neurogenesis.mc.scene import ArenaCfg, FoodCfg, SceneCfg, SmellCfg
from neurogenesis.tasks.worm import WORM_ACTIONS, WORM_OBSERVATIONS, WORM_REWARDS, WORM_TERMINATIONS

try:
    from neurogenesis.envs.adapters import GymnasiumAdapter, PettingZooAdapter
except ImportError as e:
    MISSING = e
else:
    MISSING = None

pytestmark = pytest.mark.server

HOST = os.environ.get("NG_HOST", "127.0.0.1")
PORT = int(os.environ.get("NG_CONTROL_PORT", "25570"))


@pytest.fixture(autouse=True)
def _implemented():
    if MISSING is not None:
        pytest.fail(f"not implemented yet: {MISSING}")


def worms(n, episode_length_s=1.5):
    """n worms in a 24 x 24 arena with food and smell; 1.5 s at decimation 10 is three steps."""
    return RLEnv(RLEnvCfg(
        host=HOST, port=PORT, connection_timeout=10.0, timeout=60.0, decimation=10, seed=3,
        scene=SceneCfg(world=ArenaCfg(size=(24, 24)), food=FoodCfg(count=4, respawn=True, respawn_delay=40),
                       smell=SmellCfg()),
        agents=[AgentCfg(f"worm{i}", pos=(10.5 + 2 * i, 64, 12.5), food=10) for i in range(n)],
        observations=WORM_OBSERVATIONS, actions=WORM_ACTIONS, rewards=WORM_REWARDS, terminations=WORM_TERMINATIONS,
        episode_length_s=episode_length_s,
    ))


def strict_but_unbounded():
    """Every checker warning is an error, except infinite bounds: the worm's smell and move are not clipped."""
    warnings.simplefilter("error")
    warnings.filterwarnings("ignore", message=".*infinity.*")
    warnings.filterwarnings("ignore", message=".*symmetric and normalized.*")


def test_gym_check_env_on_the_server():
    with GymnasiumAdapter(worms(1)) as adapter, warnings.catch_warnings():
        strict_but_unbounded()
        check_env(adapter, skip_render_check=True)


def test_gym_same_seed_same_start():
    with GymnasiumAdapter(worms(1)) as adapter:
        a, _ = adapter.reset(seed=11)
        adapter.step(np.ones(adapter.action_space.shape, dtype=np.float32))
        b, _ = adapter.reset(seed=11)
        np.testing.assert_array_equal(a, b)


def test_gym_episode_round_trip_on_the_server():
    with GymnasiumAdapter(worms(1)) as adapter:
        adapter.reset(seed=1)
        truncated = False
        for _ in range(3):
            _, _, terminated, truncated, info = adapter.step(np.zeros(adapter.action_space.shape, dtype=np.float32))
            assert not terminated
        assert truncated and "episode" in info
        assert adapter.env.episode_length == 0   # the world was reset on the time-out
        obs, _ = adapter.reset()                  # reused: no second reset
        assert adapter.env.episode_length == 0 and obs in adapter.observation_space


def test_pz_parallel_api_test_on_the_server():
    with warnings.catch_warnings():
        strict_but_unbounded()
        adapter = PettingZooAdapter(worms(3))
        try:
            parallel_api_test(adapter, num_cycles=10)
        finally:
            adapter.close()
