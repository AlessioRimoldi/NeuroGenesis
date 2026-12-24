"""The hand-coded worm on the env layer: checks envs.core.Env (reset, step, Frame) against a live server.

Same behaviour as watch.py (always forward, turn toward the stronger antenna), but it reads the numpy Frame instead
of protobuf. Start the server first (make up); join localhost:25565 and use /ng watch to see the worms.

    python scripts/worm_env.py --agents 3 --decimation 1 --tps 20
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from neurogenesis.envs.core import Env, EnvCfg
from neurogenesis.mc.actions import action
from neurogenesis.mc.agent import AgentCfg
from neurogenesis.mc.rcon import Rcon
from neurogenesis.mc.scene import ArenaCfg, FoodCfg, SceneCfg, SmellCfg
from neurogenesis.mc.v1.observation_pb2 import Event
from neurogenesis.tasks.worm import WORM_OBSERVATIONS

TURN = 15.0  # degrees per step


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=25570, help="control port")
    p.add_argument("--rcon-port", type=int, default=25575)
    p.add_argument("--rcon-password", default="neurogenesis")
    p.add_argument("--agents", type=int, default=3)
    p.add_argument("--food", type=int, default=4, help="food items in the arena (respawn when picked up)")
    p.add_argument("--size", type=int, default=24, help="arena side in blocks")
    p.add_argument("--decimation", type=int, default=1, help="ticks per step")
    p.add_argument("--tps", type=float, default=20.0, help="ticks per second (20 = real time, 0 = unlimited)")
    p.add_argument("--seed", type=int, default=3)
    p.add_argument("--steps", type=int, default=0, help="stop after this many steps (0 = run until Ctrl+C)")
    args = p.parse_args()

    half = args.size / 2
    cfg = EnvCfg(
        host=args.host,
        port=args.port,
        decimation=args.decimation,
        seed=args.seed,
        observations = WORM_OBSERVATIONS,
        scene=SceneCfg(
            world=ArenaCfg(size=(args.size, args.size)),
            food=FoodCfg(count=args.food, respawn=True, respawn_delay=40),
            smell=SmellCfg(),
        ),
        agents=[AgentCfg(f"worm{i}", pos=(half + 0.5 + 2 * (i - args.agents // 2), 64, half + 0.5), food=10)
                for i in range(args.agents)],
    )

    rcon = None
    try:
        rcon = Rcon(args.host, args.rcon_port, args.rcon_password)
        print(rcon.command(f"ng pace {args.tps:g}"))
    except OSError as e:
        print(f"RCON unavailable ({e}); pacing in Python instead")

    try:
        with Env(cfg) as env:
            obs = env.reset()
            print(f"{env.n_agents} worm(s) in {env.episode.level}, {args.decimation} tick(s) per step - Ctrl+C to stop")
            collected = np.zeros(env.n_agents, dtype=np.int64)
            last_print = time.monotonic()
            while args.steps == 0 or env.episode_length < args.steps:
                turn = np.where(obs["policy"][:, 0] > obs["policy"][:, 1], -TURN, TURN)   # toward the stronger antenna
                acts = [action(i, ["forward"], camera=(float(turn[i]), 0.0)) for i in range(env.n_agents)]

                t0, tick_before = time.monotonic(), env.frame.episode_tick
                obs = env.step(acts)
                if env.frame.episode_tick != tick_before + args.decimation:
                    raise RuntimeError(f"episode_tick went {tick_before} -> {env.frame.episode_tick}, "
                                       f"expected +{args.decimation}")
                collected += env.frame.event_count[:, Event.PICKED_UP]

                if rcon is None and args.tps > 0:   # fallback pacing
                    time.sleep(max(0.0, args.decimation / args.tps - (time.monotonic() - t0)))
                if time.monotonic() - last_print > 5:
                    last_print = time.monotonic()
                    xz = env.frame.rel_pos[:, [0, 2]]
                    inside = bool(((xz >= 0) & (xz <= args.size)).all())
                    print(f"tick {env.frame.episode_tick:6d}  food collected: {collected.tolist()}  "
                          f"all inside the arena: {inside}")
            print(f"done after {env.episode_length} steps, food collected: {collected.tolist()}")
    except KeyboardInterrupt:
        pass
    finally:
        if rcon is not None:
            try:
                print(rcon.command("ng pace 0"))
            finally:
                rcon.close()


if __name__ == "__main__":
    main()
