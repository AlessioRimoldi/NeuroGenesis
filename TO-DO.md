# TO-DO

Milestones of NeuroGenesis. Done items are ticked; the current one is marked **(next)**.

## Infrastructure

### M1: Headless simulation core ✅
- [x] Fabric 26.3 mod, Gradle build with automatic JDK 25
- [x] Lockstep barrier in the server loop (exact tick counts, paused between steps, console and RCON still served)
- [x] TCP + protobuf protocol and the Python client
- [x] Server-side agents with vanilla physics (adapted from Carpet)
- [x] Client emulator: MineRL-style keys, camera, hotbar, drop, swap hands, inventory, `click_slot`
- [x] Seeded walled arena, food (items or blocks) with respawn
- [x] Smell field and bilateral smell sense
- [x] Observations and events
- [x] Docker Compose server
- [x] Unit tests, live-server integration tests, throughput benchmark

### M1.5: Inventory and crafting ✅
- [x] Recipe-book action (`PlaceRecipe`) through the vanilla handler
- [x] Per-agent recipe unlock flag: `all` / `vanilla`
- [x] Recipe list in the handshake, optional "craftable now" list (cached), durability per slot
- [x] Python crafting helpers (`RecipeBook`, slot layouts, `craft()`)
- [x] Tests: 2×2 grid, crafting table, furnace, craftable list, vanilla progression, tool wear

### Tooling for watching ✅
- [x] `/ng status` and `/ng pace` (also `NG_PACE`)
- [x] `scripts/watch.py` / `make watch`

### M3a: Steering, the first learned breakthrough **(next)**
- [ ] Gymnasium (single agent) and PettingZoo `ParallelEnv` wrappers around `McClient`
- [ ] Observation and action spaces: smell (left/right), hunger, optionally body state; forward and turning
- [ ] Task module "worm": food-collection reward, hunger, episode limits
- [ ] PPO training script (CleanRL-style or Stable-Baselines3); compare with the hand-coded worm
- [ ] Watch the trained policy with `make watch`-style pacing

### M2: Vision
- [ ] Agree target numbers first (e.g. 8 agents at 128×128 at ≥ 20 steps/s on the laptop)
- [ ] "Host client": the same mod inside a client's built-in server (`--quickPlaySingleplayer`)
- [ ] Per tick: one client tick, then render each vision agent's view at its exact pose into an offscreen
      target, read it back asynchronously, return it in `StepResult` (new `pov` observation, same API)
- [ ] Fidelity fixes: entity updates every tick, no smoothing, chunks rebuilt before rendering, no fade-in,
      view bobbing or FOV effects, agent's own body hidden
- [ ] Measure: steps/s, GPU memory, RAM and CPU for 1/2/4/8/16 agents × 64/128/256 px; pose accuracy;
      how far agents can spread before the world goes missing; headless under Xvfb
- [ ] Decision: keep the host client, or build separate camera clients that join the Docker server
- [ ] Licence care: write our own code (Freecam MIT and Immersive Portals Apache-2 reusable; CraftGround,
      ReplayMod and Flashback reference only)

### M3: RL framework integration
- [ ] More task modules (reward functions, curricula)
- [ ] Vectorisation across several server containers (one port per replica)
- [ ] Experiment tracking (e.g. MLflow or Weights & Biases)
- [ ] Training and evaluation scripts, saved policies

## Research: the five breakthroughs

| # | Breakthrough | In the book | Needs |
|---|---|---|---|
| 1 | Steering | Bilaterians: valence, approach and avoid, internal state (hunger) | Smell, hunger (done); M3a |
| 2 | Reinforcing | Early vertebrates: trial-and-error learning, curiosity | Vision (M2), richer arenas, TD-learning agents |
| 3 | Simulating | Early mammals: world models, planning, imagination | Vision, model-based RL (e.g. world models) |
| 4 | Mentalizing | Primates: theory of mind, imitation, teaching | Many agents, social tasks |
| 5 | Speaking | Humans: language, shared knowledge | A language channel between agents (e.g. chat) |

## Backlog
- [ ] Choose a project licence
- [ ] Self-contained Docker image (no downloads at startup, world on tmpfs) for running many servers
- [ ] Determinism replay test and a 1M-tick soak test
- [ ] Test with Carpet installed alongside (`-PwithCarpet`)
- [ ] Viewer timeout: keep watching clients connected during long Python pauses
- [ ] Spears (piercing attacks) and custom attack ranges in the client emulator
- [ ] `/ng smell show` (particles) to visualise the smell field
- [ ] Recipe-book support for stonecutter, smithing table and campfire (raw clicks work today)
