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
- [x] `make watch` (since the review: `scripts/worm_env.py --tps 20`, the steering worm with the touch reflex)

### M1.6: Scenes (world-agnostic episodes) ✅
- [x] `SceneConfig` replaces `ArenaConfig` (protocol 3): arena or seeded generated world, region, rules, default game
      mode, assets, food, smell; `EpisodeInfo` in the reset result
- [x] Every scene runs in its own runtime level (NucleoidMC Fantasy); the server's own world is only a lobby
- [x] Generated worlds from a seed and world preset, in the Overworld, the Nether or the End (no dragon); structures
      per scene
- [x] Snapshot of the scene base (blocks, block entities, entities); resets restore only the changed chunk sections
- [x] Region with world border; terrain-aware spawns and food (`SpawnFinder`, Nether roof aware)
- [x] Assets: boxes, features (trees, ...), structures (villages, ruined portals, ...), templates (.nbt), entities;
      at a point or at random spots
- [x] Smell as 3-D diffusion through air: solid blocks block it, gaps and low obstacles let it around
- [x] Per-scene world rules (time, daylight cycle, weather, mob spawning, difficulty) and default game mode
- [x] `/ng watch [agent]`; Python `scene.py` config dataclasses; scene integration tests

### M3a: Steering, the first learned breakthrough **(next)**
A manager-based env layer (IsaacLab style) in `python/src/neurogenesis/envs/`, tasks in `tasks/`; training stays
algorithm-agnostic.
- [ ] `envs/state.py` `Frame` (the data buffer every manager term reads; finish it before the managers)
  - [x] Finish `fill()`; raise errors instead of `assert` (asserts vanish under `python -O`); check `obs[i].agent_id == i`
  - [x] One field table (name → shape, dtype) drives both `zeros()` and `fill()`, so they cannot drift apart
  - [x] Unit tests: fill from a fake `StepResult`; every `AgentObs` field is in the table or listed as ignored
  - [x] `crosshair_entity` → the entity *type* (the entity id is a runtime number, useless to a policy)
  - [ ] `alive` / `terminated` / `truncated` are server facts, inputs to termination terms (e.g. rename to `died`)
  - [x] Keep the previous step's Frame and swap the two each step, so "change since last step" terms stay plain functions
  - [x] New Frame on every reset (the agent count can change)
- [x] `mc/agent.py` `AgentCfg`: declarative agent configs
- [x] Env core (`envs/core.py`): `EnvCfg`, `reset`/`step`, decimation (ticks per step), Frame swap; `scripts/worm_env.py`
- [x] ObservationManager (groups, concatenated or dict; noise → clip → scale; spaces probed at start), `smell` and
      `food` terms, worm observations (`tasks/worm.py`), unit tests
- [x] Camera turns spread evenly over the step's ticks, like a mouse (protocol 4)
- [x] ActionManager: one flat Box per agent, each term takes its slice; `keys` (pressed when > 0) and `camera`
      (turn rate in degrees per second × `step_dt`, the same at any decimation) terms; tests first
- [x] Worm actions (forward + continuous yaw) and proportional steering in the hand-coded worm (no fixed ±15°), with
      a touch reflex: proportional steering alone leaves worms pressed into walls and corners (food 14 → 134 in 6000
      ticks with the reflex)
- [x] RewardManager (weighted terms, rate terms × `step_dt`, per-agent episode sums) and TerminationManager
      (terminated / time-out terms); `picked_up`, `died`, `time_out` terms; worm rewards and terminations; tests first
- [x] Term tests by contract (`test_terms.py`): every mdp term and task config is found and checked, no names
- [x] `RLEnv` (`envs/rl_env.py`): step → (obs, reward, terminated, truncated, info) per agent; time-out and
      auto-reset with `info["final_obs"]`; agents that respawn start a new trajectory, agents dead for good (or ended
      by another term) wait, inactive, for the world reset; `Env` takes a client (tests use a scripted fake);
      `worm_env.py` on it, at decimation 1 and 10 (returns checked against the pickup events)
- [ ] Event manager (randomisation edits `SceneCfg`/`AgentCfg` before each reset)
- [ ] Worm task as a full `RLEnvCfg`: scene, agents, observations, actions, food reward, hunger, episode limits; a
      touch or speed observation, so a learned worm can find the same way out of walls
- [x] Gymnasium (single agent) and PettingZoo `ParallelEnv` adapters on the RLEnv (`envs/adapters.py`): no double
      reset after an auto-reset, agents that ended leave PettingZoo for good; `check_env` and `parallel_api_test` pass,
      on the fake and on the server; `reset(seed=s)` restarts the seed sequence (s, s+1, ...); tests first
- [x] `ObservationManager.reset(agents)`: terms or noise with state (objects with `reset`) start over at every reset
      and, per agent, when its trajectory ends
- [x] Code review (env layer, Python client, protocol, mod, tests and scripts): fixes tested first; open findings are
      in the backlog marked "(review)"; protocol 5
- [ ] Learner interface and our own training loop: TD actor-critic first, PPO as a baseline; compare with the
      hand-coded worm **(next)**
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
| 2 | Reinforcing | Early vertebrates: trial-and-error learning, curiosity | Vision (M2), generated scenes (done), TD-learning agents |
| 3 | Simulating | Early mammals: world models, planning, imagination | Vision, model-based RL (e.g. world models) |
| 4 | Mentalizing | Primates: theory of mind, imitation, teaching | Many agents, social tasks |
| 5 | Speaking | Humans: language, shared knowledge | A language channel between agents (e.g. chat) |

## Backlog
- [x] Step with an unknown `agent_id`: every action is validated before any is applied, `BAD_REQUEST` (review)
- [ ] Spear attacks (`PIERCING_WEAPON`) are not emulated by `ClientEmulator` (marked TODO there): holding a spear,
      `attack` does nothing (review)
- [x] `ATTACKED` event: the target entity type in `item_id`, as `observation.proto` says (review)
- [ ] Food positions in the observation or `EpisodeInfo` (privileged critic input, distance-shaped rewards)
- [x] Stray item entities survive resets: a false alarm (review). The arena level has none; `execute in <level> ... @e[...]`
      without a position argument selects entities in every level, so the count included a generated scene's food in its
      own level. Count entities of one level with a position argument, e.g. `@e[x=0,y=0,z=0,distance=..100000]`
- [x] Entities inactive after terrain generation (review): a new base's chunks reach the entity system a moment after
      they are generated, and lockstep outran that, so for ~1 s of wall time the first episode's entities were hidden
      (food not picked up, selectors found nothing) and the base snapshot missed them (entity counts drifted across
      resets). `SceneManager` now waits until every chunk is entity-ticking with its entities loaded, like vanilla's
      `waitForEntities`; `test_food_can_be_picked_up_in_the_first_episode_of_new_terrain`
- [ ] Restores are not fully repeatable where blocks keep moving (review): in ocean terrain the falling sand/gravel and
      dropped kelp differ from reset to reset (falling sand 20, 33, 30, 33; kelp 0, 4, 0, 4), while land terrain gives
      the same 42 entities every time. Suspected: block and fluid ticks scheduled during the episode survive the
      restore (`RegionSnapshot.restore` rewrites blocks without clearing the level's scheduled ticks)
- [ ] An agent ended by a term other than death waits, inactive, for the world reset: respawning one agent on request
      needs a server feature (e.g. a per-agent reset in `Step`)
- [ ] Smell at the region edge: positions within half a block of the edge read the edge cell (the sample is clamped
      to the box), so in a corner both antennas read exactly the same value
- [ ] Choose a project licence
- [ ] Self-contained Docker image (no downloads at startup, world on tmpfs) for running many servers
- [ ] Determinism replay test and a 1M-tick soak test
- [ ] Test with Carpet installed alongside (`-PwithCarpet`)
- [ ] Viewer timeout: keep watching clients connected during long Python pauses
- [ ] Spears (piercing attacks) and custom attack ranges in the client emulator
- [ ] `/ng smell show` (particles) to visualise the smell field
- [ ] Recipe-book support for stonecutter, smithing table and campfire (raw clicks work today)
- [ ] Persist scene snapshots to disk (today they are rebuilt after a server restart; same terrain, small decoration
      differences)
- [ ] Find a dry-land region centre automatically for generated scenes (today: `RegionCfg(center=...)`, default 0, 0)
- [ ] Faster world generation for first resets (e.g. C2ME), and pregenerating scenes ahead of time
- [ ] Smell: solve the steady state directly instead of prewarming; sources other than food (animals, agents)
- [ ] Structure lookups (`/locate`, explorer maps) in runtime levels use the server seed, not the scene's
- [ ] Larger regions than 256 x 256 (chunk streaming instead of keeping the whole region loaded)
