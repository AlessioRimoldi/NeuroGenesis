"""The hand-coded worm on the env layer: exercises the Env, its managers and the client emulator on a live server.

Each worm walks forward and steers toward the stronger antenna, proportionally to the difference
(tasks/worm.py: WORM_OBSERVATIONS in, WORM_ACTIONS out). A touch reflex gets it away from walls, like C. elegans
backing off when its nose touches something: walking forward but barely moving for STUCK_TICKS ticks makes it stop
and turn at full rate for ESCAPE_TICKS ticks, toward the stronger antenna (or a random side if both read the same),
then steer again. Without it, a worm pressed into a wall or a corner can read the same smell on both antennas and
stay there for good.

Start the server first (make up); join localhost:25565 and use /ng watch to see the worms.

    python scripts/worm_env.py --agents 3 --decimation 1 --tps 20
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from neurogenesis.envs.core import Env, EnvCfg
from neurogenesis.mc.agent import AgentCfg
from neurogenesis.mc.rcon import Rcon
from neurogenesis.mc.scene import ArenaCfg, FoodCfg, SceneCfg, SmellCfg
from neurogenesis.mc.v1.observation_pb2 import Event
from neurogenesis.tasks.worm import WORM_OBSERVATIONS, WORM_ACTIONS

GAIN = 10.0          # turn per unit of normalised antenna difference, (right - left) / (right + left)
STUCK_SPEED = 0.02   # blocks/tick: walking forward slower than this counts as touching something
STUCK_TICKS = 10     # touching for this long starts the reflex
ESCAPE_TICKS = 12    # reflex: stop and turn at full rate for this long (about 180 degrees at 300 degrees/s)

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
    p.add_argument("--gain", type=float, default=GAIN, help="steering gain")
    p.add_argument("--no-reflex", action="store_true", help="turn the touch reflex off (to see worms get stuck)")
    args = p.parse_args()

    half = args.size / 2
    cfg = EnvCfg(
        host=args.host,
        port=args.port,
        decimation=args.decimation,
        seed=args.seed,
        actions = WORM_ACTIONS,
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
            n, dec = env.n_agents, args.decimation
            rng = np.random.default_rng(args.seed)
            collected = np.zeros(n, dtype=np.int64)
            stuck = np.zeros(n, dtype=np.int64)        # ticks spent walking forward without moving
            escape = np.zeros(n, dtype=np.int64)       # reflex ticks still to go
            escape_dir = np.ones(n)                    # +1 = right, -1 = left
            escapes = np.zeros(n, dtype=np.int64)
            last_print = time.monotonic()
            while args.steps == 0 or env.episode_length < args.steps:
                left, right = obs["policy"][:, 0], obs["policy"][:, 1]   # WORM_OBSERVATIONS: smell first
                diff = (right - left) / (right + left + 1e-6)

                start = (stuck >= STUCK_TICKS) & (escape == 0) & (not args.no_reflex)
                if start.any():
                    side = np.where(diff != 0, np.sign(diff), rng.choice([-1.0, 1.0], size=n))
                    escape_dir[start] = side[start]
                    escape[start] = ESCAPE_TICKS
                    escapes += start
                    stuck[start] = 0
                escaping = escape > 0
                move = np.where(escaping, 0.0, 1.0)
                # Full rate while escaping; on the last step only the ticks still left (the turn is spread over the step).
                turn = np.where(escaping, escape_dir * np.minimum(1.0, escape / dec), args.gain * diff)
                acts = np.stack([move, turn], axis=1)          # WORM_ACTIONS columns: move, turn (clipped there)

                t0, tick_before = time.monotonic(), env.frame.episode_tick
                obs = env.step(acts)
                if env.frame.episode_tick != tick_before + dec:
                    raise RuntimeError(f"episode_tick went {tick_before} -> {env.frame.episode_tick}, expected +{dec}")
                collected += env.frame.event_count[:, Event.PICKED_UP]

                escape = np.maximum(escape - dec, 0)
                speed = np.hypot(env.frame.vel[:, 0], env.frame.vel[:, 2])
                stuck = np.where(~escaping & (speed < STUCK_SPEED), stuck + dec, 0)

                if rcon is None and args.tps > 0:   # fallback pacing
                    time.sleep(max(0.0, args.decimation / args.tps - (time.monotonic() - t0)))
                if time.monotonic() - last_print > 5:
                    last_print = time.monotonic()
                    xz = env.frame.rel_pos[:, [0, 2]]
                    inside = bool(((xz >= 0) & (xz <= args.size)).all())
                    print(f"tick {env.frame.episode_tick:6d}  food collected: {collected.tolist()}  "
                          f"reflexes: {escapes.tolist()}  all inside the arena: {inside}")
            print(f"done after {env.episode_length} steps, food collected: {collected.tolist()}, "
                  f"reflexes: {escapes.tolist()}")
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
