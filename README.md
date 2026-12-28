# NeuroGenesis

An implementation of the ideas in Max Bennett's *A Brief History of Intelligence*: the five breakthroughs
(**steering, reinforcing, simulating, mentalizing, speaking**) grown as learning agents inside Minecraft.

Agents are **server-side players** on a Fabric server. They are simulated by the game's own physics and act
through human-like keyboard actions. Python steps the world in **lockstep** and receives each agent's state, plus
custom senses such as a diffusing *smell* field. You can watch everything live with a normal Minecraft client.

<p align="center">
  <img src="res/videos/watch.gif" width="960" alt="Three nematode agents in a walled arena steer toward food by smell">
  <br>
  <sub>Three nematode agents, following Chapter 1 "Steering", collecting food when they are hungry
  (<code>make watch</code>)</sub>
</p>

```
 Python (your RL code)                      Docker: Minecraft 26.3 + Fabric dedicated server
 ┌──────────────────────┐  TCP + protobuf   ┌──────────────────────────────────────────────┐
 │ neurogenesis.mc      │ ───────────────►  │ NeuroGenesis mod                             │
 │  McClient.reset/step │  Step{ticks,      │  Lockstep: server waits between ticks        │
 │  actions / configs   │   actions[]}      │  AgentPlayer × N (vanilla physics)           │
 │                      │ ◄───────────────  │  ClientEmulator: keys → vanilla handlers     │
 └──────────────────────┘  StepResult{obs}  │  Scenes · food · smell · crafting · obs      │
                                            └──────────────────────────────────────────────┘
```

Milestones and open tasks are in [TO-DO.md](TO-DO.md).

## Quick start

Prerequisites:
- Docker;
- a JDK ≥ 17 to start Gradle (Gradle downloads the JDK 25 that Minecraft 26.3 needs);
- Python ≥ 3.11, e.g. the conda env `neurogenesis`.

```bash
conda activate neurogenesis   # the Python commands need the env where the package is installed
make py                       # once: pip install -e python[dev]
make up                       # build the mod, start the server in Docker, wait until it is ready
make watch                    # agents following the smell of food, at real-time speed
make down                     # stop and remove the server container
```

`make up` sets `EULA=TRUE` in `docker/mc/compose.yaml`. That means you accept
[Mojang's EULA](https://aka.ms/MinecraftEULA). The server and the agents need no Minecraft account.

## Commands

### Make targets

| Command | What it does | Needs the conda env |
|---|---|---|
| `make up` | Builds the mod, starts the Docker server, waits for the control port | no |
| `make down` | Stops and removes the server container (the world volume is kept) | no |
| `make logs` | Follows the server log | no |
| `make mod` | Builds the mod (`mod/build/dist/neurogenesis-*.jar`) and runs the Java unit tests | no |
| `make dev-server` | Runs a development server from Gradle instead of Docker (same ports) | no |
| `make proto` | Regenerates the Python protobuf code from `proto/` | no |
| `make py` | Installs the Python package (editable) with test dependencies | yes |
| `make test` | Unit tests (Java and Python) | yes |
| `make itest` | Integration tests against a running server | yes |
| `make bench` | Lockstep throughput benchmark | yes |
| `make watch` | Three smell-following agents at real-time speed (`scripts/worm_env.py --help` for options) | yes |

### Server and in-game commands

| Command | What it does |
|---|---|
| `docker exec neurogenesis-mc rcon-cli op <YourName>` | Gives your Minecraft account operator rights |
| `docker exec neurogenesis-mc rcon-cli "<command>"` | Runs any server command from a terminal |
| `docker compose -f docker/mc/compose.yaml down -v` | Removes the server **and** its world data |
| `NG_PACE=20 make up` | Starts with lockstep limited to real time |
| `/ng status` | Session, episode tick, agents and pace |
| `/ng pace <ticks/s>` | Limits lockstep speed: 20 = real time, 0 = unlimited |
| `/ng watch` | Takes you to the current scene (each scene runs in its own level), above the middle of its region |
| `/ng watch <agent>` | Takes you to an agent and, as a spectator, looks through its eyes (the view lags 2–4 ticks) |

In game, press **T** (or **/**) to open the chat, type the command and press Enter. `/ng` needs operator rights.

## Watching the agents

With a purchased Minecraft: Java Edition, set to version **26.3** in the launcher:

1. `make up`, then join `localhost:25565` (Multiplayer → Add Server). You arrive as a spectator.
2. Give yourself operator rights (see the commands above).
3. `make watch`, then `/ng watch` or `/ng watch worm0`.

Things to know:
- Agents exist only while a Python client is connected.
- Scenes run in their own levels, not in the world you join (a void lobby); `/ng watch` takes you there.
- Join while a script is stepping (or before it starts), because logging in needs ticks to run.
- If Python pauses for more than about 30 s, your client may time out.

## Repository structure

```
NeuroGenesis/
├── proto/neurogenesis/mc/v1/   protocol: control (requests/responses), action, observation, scene, common
├── mod/                        Fabric mod (Gradle, Java 25), runs inside the server
├── python/                     Python package `neurogenesis` and its tests
├── docker/mc/compose.yaml      the dedicated server (itzg/minecraft-server image)
├── scripts/                    worm_env.py, bench_steps.py, gen_proto.sh, make_templates.py, wait_for_server.py
├── res/videos/                 README media (the make watch recording)
├── Makefile                    the commands above
├── README.md
└── TO-DO.md                    milestones and open tasks
```

### What happens in one step

```
Python: mc.step(actions)
  → net/ControlServer       receives the request on a socket thread, hands it to the server thread
  → sim/Lockstep            the server waits between ticks; a Step allows exactly N ticks
  → sim/EpisodeManager      gives each agent its keys for the step
  → for each tick:
      agent/AgentPlayer.tick()
        input/ClientEmulator   turns keys into what a real client would send (attack, use, menu clicks,
                               recipe book) and passes it to the server's own handlers
        vanilla physics        moves the agent (sprint and sneak rules come from the emulator)
      EpisodeManager.afterTick  deaths, food respawn, the smell field spreads
  → obs/ObservationBuilder  builds every agent's state
  → reply to Python: StepResult
```

### The mod (`mod/src/main/java/neurogenesis/mc/`)

| Package | Contents |
|---|---|
| `NeuroGenesisMod`, `Config` | Entry point. Starts the control socket with the server, registers `/ng`, reads `NG_*` settings |
| `net/` | TCP socket and message framing; one Python client at a time |
| `sim/` | **Lockstep**: the tick barrier and pacing. **EpisodeManager**: reset, actions, per-tick bookkeeping, observations. **Vocab**: id tables for Python |
| `agent/` | **AgentPlayer**: a server-side player, fully simulated on the server, that records events. **AgentManager**: spawn, reset, remove. **AgentConnection**: a connection with no client behind it |
| `input/` | **AgentInput**: keys held this step, the step's camera turn and one-off actions. **ClientEmulator**: copies the real client's behaviour (mining timing, use repeat, menus, recipe book). **Crosshair**: what the agent looks at |
| `crafting/` | **RecipeIndex**: all recipes with ids and stations. **RecipePolicy**: the `all` / `vanilla` unlock flag. **CraftableTracker**: the cached "craftable now" list |
| `scene/` | **SceneManager**: the runtime levels scenes run in (Fantasy), building or generating a scene's base and restoring it. **RegionSnapshot**: copy and restore of the play area. **ArenaBuilder**, **AssetPlacer** (boxes, features, structures, templates, entities), **SpawnFinder** (places to stand), **FoodSpawner**, **SceneRules** |
| `sense/` | **SmellField**: the smell, diffusing in 3-D through air. **SmellSense**: the left and right antennas |
| `obs/` | Turns an agent into its observation message |
| `world/` | Quiet settings for the lobby world; the `/ng` command |
| `mixin/` | Small vanilla patches: the barrier hook, auto-accepting agent teleports, knockback for agents, no "pause when empty", block-change reports (snapshots, smell), structure generation per scene |

### The Python package (`python/src/neurogenesis/mc/`)

| File | Contents |
|---|---|
| `client.py` | **McClient**: `reset()`, `step()`, `close()` |
| `actions.py` | `action()`: build an agent's action for one step without touching protobuf |
| `agent.py` | **AgentCfg**: who takes part in an episode (spawn, health, hunger, inventory, game mode, recipes); `agent()` shortcut |
| `scene.py` | **SceneCfg** and its parts (`ArenaCfg`, `GeneratedCfg`, `RegionCfg`, `RulesCfg`, assets, `FoodCfg`, `SmellCfg`): what an episode runs in |
| `crafting.py` | **RecipeBook** lookup, menu slot layouts, `craft()` |
| `rcon.py` | Sends server console commands (used by `worm_env.py` for `/ng pace`) |
| `v1/` | Code generated from `proto/` (`make proto`) |

## How it works

- **Lockstep.** While a Python client is connected, the server stops at every tick boundary until the next
  request allows more ticks. It runs as fast as Python steps it, or at the pace set with `/ng pace`. Console and
  RCON keep working while it is paused. With no client attached, the server ticks normally.
- **Agents** are `ServerPlayer`s with a connection that has no client behind it. Unlike a human, whose movement
  is simulated by their own client, they are fully simulated on the server.
- **Actions:**
  - MineRL-style held keys: `forward back left right jump sneak sprint attack use`;
  - camera turns (yaw, pitch in degrees), spread evenly over the step's ticks like a mouse moving while the keys
    are held;
  - one-off actions on the step's first tick: hotbar, drop, swap hands, inventory open/close, `click_slot`, and
    recipe-book placement.
  The client emulator does what the vanilla client does with key presses, then calls the server's own packet
  handlers. Agents therefore get exactly the server-side rules that human players get.
- **Observations:** Python receives each agent's full state and decides what each agent may perceive:
  - pose and velocity, health, food, saturation, air;
  - inventory (41 slots, with durability) and any open container;
  - crosshair target and the smell antennas;
  - events: damage, death, consumed, picked up, block broken, crafted, attacked, recipe unlocked;
  - optionally, the list of recipes craftable right now.
- **Crafting** works as it does for a human: open a crafting screen, click a recipe in the recipe book, take the
  result. Which recipes the book contains is set per agent: `recipes="all"` (default) or `"vanilla"`, where
  recipes unlock as ingredients are obtained.
- **Scenes:** each reset says what the episode runs in (`SceneCfg`):
  - an **arena** (walled floor in an empty level; for debugging, analysis and demos) or a **generated world**
    from a seed and world preset, in the Overworld, the Nether or the End;
  - a **region** (the play area; the world border keeps agents in), **rules** (time, weather, mob spawning,
    difficulty), a default **game mode**;
  - **assets** placed on every reset: boxes, features (trees, lakes, ...), structures (villages, ruined portals,
    ...), templates (`.nbt`, e.g. built in game with structure blocks) and entities, at a point or at random spots.

  Every scene runs in its own runtime level (via [Fantasy](https://github.com/NucleoidMC/fantasy)); the server's
  own world is only a lobby. The first reset of a scene builds or generates it (about 2 s for a 48 × 48 region of
  new terrain) and takes a snapshot; later resets with the same world and region restore only what changed (tens of
  ms), so episodes start from exactly the same world.
- **Smell:** food emits a smell that diffuses in 3-D through the air of the region and decays. Solid blocks stop it:
  a wall blocks it unless there is a way around (over it or through a gap), and the decay length limits how long that
  way can be. The smell is sampled at two antennas, enough for bilateral chemotaxis: the steering breakthrough.

## Python examples

```python
from neurogenesis.mc import McClient
from neurogenesis.mc.actions import action
from neurogenesis.mc.agent import agent
from neurogenesis.mc.scene import ArenaCfg, FoodCfg, SceneCfg, SmellCfg

with McClient() as mc:
    scene = SceneCfg(world=ArenaCfg(size=(24, 24)), food=FoodCfg(count=1, min_dist=8), smell=SmellCfg())
    r = mc.reset(seed=3, scene=scene, agents=[agent("worm", pos=(12.5, 64, 12.5), food=10)])
    for _ in range(600):                      # follow the smell gradient to the food
        s = r.obs[0].smell
        turn = -15 if s.left > s.right else 15
        r = mc.step([action(0, ["forward"], camera=(turn, 0))], ticks=2)
        if any(e.type == e.PICKED_UP for e in r.obs[0].events):
            break
```

A generated world with trees and an incomplete nether portal (positions are relative to the region; `on_surface`
puts things on the ground):

```python
from neurogenesis.mc.scene import Feature, GeneratedCfg, RegionCfg, Structure

scene = SceneCfg(
    world=GeneratedCfg(seed=42, dimension="overworld"),        # or "nether", "end"
    region=RegionCfg(center=(0, 0), size=(48, 48)),
    assets=[Feature("minecraft:oak", count=6, min_dist=4),
            Structure("minecraft:ruined_portal", at=(24, 0, 24))],
    food=FoodCfg(count=3, respawn=True),
    smell=SmellCfg(decay_length=8),
)
r = mc.reset(seed=1, scene=scene, agents=[agent("worm", food=10)])
print(r.episode.level, r.episode.base_rebuilt)                  # e.g. neurogenesis:scene_1 True
```

Crafting with the recipe book:

```python
from neurogenesis.mc.crafting import RecipeBook, craft

book = RecipeBook(mc.spec)
mc.reset(agents=[agent("crafter", inventory=[("minecraft:oak_log", 3)])], craftable=True)
r = mc.step([craft(0, book.find("minecraft:oak_planks"), max_sets=True)])   # open inventory, place, take: 12 planks
print([book.result_name(book[i]) for i in r.obs[0].craftable])        # e.g. crafting_table, stick, ...
```

## Validation

- **Java unit tests** (`make mod`): the 3-D smell field (mass conservation, also around solid blocks; symmetry;
  analytic decay length; stability; a closed wall lets nothing through, a gap lets some through; smell over a cliff
  falls with the extra path length).
- **Integration tests** (`make itest`) against a live server, compared with Minecraft Wiki values:

| Check | Result |
|---|---|
| Walk / sprint / sneak speed | 0.216 / 0.281 / 0.065 blocks/tick |
| Sprint when food ≤ 6 | Refused |
| Jump apex | 1.252 blocks |
| Grass block mined by hand | 18 ticks |
| Apple | Eaten in 32 ticks, +4 food |
| Death | Terminal, or respawn if configured |
| Punch between agents | Damage and knockback |
| Smell following | A smell-following agent reaches the food |
| Crafting | `click_slot` in the 2×2 grid; recipe book in the 2×2 grid, on a crafting table and in a furnace |
| Craftable list | Correct and cached; recomputing costs about 0.15 ms per agent when an inventory changes |
| Vanilla recipe progression | The torch stays locked with coal and a stick until a stone pickaxe is picked up, and is locked again next episode |
| Pacing | 10 ticks at `/ng pace 20` take about 0.5 s |
| Scenes: snapshot | Blocks changed during an episode are back after the next reset; assets and their entities are gone when a reset leaves them out |
| Scenes: generated worlds | Agents spawn on dry ground in the region; the world border stops them; Nether (under the roof) and End work |
| Scenes: reset time | First reset of a new 48 × 48 overworld region ≈ 2–2.6 s; later resets ≈ 25–35 ms |
| Scenes: assets | Boxes, a template, an oak tree and a cow appear where placed; random pillars and a ruined portal in terrain |
| Scenes: level changes | An agent moved arena → generated world → arena still walks at 0.216 blocks/tick |
| Scenes: smell | Zero inside a closed box, positive once it has a doorway; positive in generated terrain |
| Scenes: game modes | Scene default creative (instant break), adventure (cannot break), per-agent survival override (18 ticks) |

- **Throughput** (laptop, 1 tick per step, random actions, 48 × 48 arena with food and 3-D smell, Docker;
  `make bench`, two runs):

| Agents | Steps/s | Agent-ticks/s |
|---|---|---|
| 1 | ≈ 1,100–1,900 | ≈ 1,100–1,900 |
| 16 | ≈ 750–920 | ≈ 12,000–14,700 |
| 64 | ≈ 290–300 | ≈ 18,700–18,900 |

## Next steps

1. **Steering: the first learned breakthrough.** A manager-based env layer with Gymnasium/PettingZoo adapters and
   a "worm" task (smell and hunger in; keys and continuous camera out; food as reward), trained with our own
   algorithms (PPO as a baseline), so the behaviour in `make watch` is learned instead of hand-coded.
2. **M2, vision.** Real Minecraft rendering of each agent's first-person view, needed from the second
   breakthrough (reinforcing, early vertebrates) on. Start with a "host client", measure its limits, then decide
   whether separate camera clients are needed.
3. **M3, RL integration.** More tasks, vectorisation across servers, and experiment tracking.

Details and the backlog are in [TO-DO.md](TO-DO.md).

## Licences

No project licence has been chosen yet. Parts of the agent code are adapted from
[Carpet](https://github.com/gnembon/fabric-carpet) (MIT); see `mod/THIRD_PARTY_NOTICES`. Minecraft is © Mojang;
do not redistribute Minecraft jars. The Docker image downloads them at startup.
