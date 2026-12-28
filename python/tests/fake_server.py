"""A scripted fake server for env tests without Minecraft: stands in for McClient (spec, reset, step, close)."""

from neurogenesis.mc.v1 import control_pb2, observation_pb2
from neurogenesis.mc.v1.action_pb2 import AgentAction

Event = observation_pb2.Event
UNREACHABLE = 1   # a port nothing listens on: an env that ignores the given client fails fast


class FakeClient:
    """A scripted server. Every agent stands still with full health unless the test says otherwise:
    give(i, n) and die(i, respawn) happen in the next result (a reset's or a step's), set(i, ...) holds until the
    next reset. Like the real server, a respawned agent is already alive again in the result of its death step, and
    episode_tick counts from the start of the reset, settle ticks included (the reset's result reads settle_ticks)."""

    def __init__(self):
        self.spec = control_pb2.Spec(protocol_version=5, recipe_vocab=[control_pb2.RecipeInfo(display_id=i) for i in range(3)])
        self.resets = []   # the arguments of every reset
        self.steps = []    # {"actions": [AgentAction], "ticks": int} of every step
        self.closed = False
        self.n = 0
        self.episode_tick = 0
        self._events = {}   # agent -> [(type, amount)] for the next result
        self._fields = {}   # agent -> {AgentObs field: value} until the next reset

    # the McClient calls the env makes

    def reset(self, *, seed=0, agents=(), settle_ticks=5, **kwargs):
        self.resets.append({"seed": seed, "agents": list(agents), "settle_ticks": settle_ticks, **kwargs})
        self.n = len(self.resets[-1]["agents"])
        self.episode_tick = settle_ticks
        self._fields = {}
        episode = control_pb2.EpisodeInfo(level="fake:level", region_min_x=100, region_min_z=200, region_size_x=16,
                                          region_size_z=16, min_y=-64, max_y=320)
        return self._result(episode)

    def step(self, actions=(), *, ticks=1):
        sent = []
        for a in actions:
            copy = AgentAction()
            copy.CopyFrom(a)
            sent.append(copy)
        self.steps.append({"actions": sent, "ticks": ticks})
        self.episode_tick += ticks
        return self._result()

    def close(self):
        self.closed = True

    # scripting

    def give(self, i, amount):
        self._events.setdefault(i, []).append((Event.PICKED_UP, float(amount)))

    def die(self, i, respawn):
        self._events.setdefault(i, []).append((Event.DEATH, 0.0))
        if not respawn:
            self.set(i, alive=False, terminated=True, health=0.0)

    def set(self, i, **fields):
        self._fields.setdefault(i, {}).update(fields)

    def _result(self, episode=None):
        result = control_pb2.StepResult(tick=1000 + self.episode_tick, episode_tick=self.episode_tick)
        if episode is not None:
            result.episode.CopyFrom(episode)
        for i in range(self.n):
            o = result.obs.add(agent_id=i, name=f"a{i}", alive=True, health=20.0, food=20, saturation=5.0, air=300,
                               inv_item=[0] * 41, inv_count=[0] * 41, inv_durability=[1.0] * 41)
            o.pos.x, o.pos.y, o.pos.z = 100.5 + i, 64.0, 200.5
            for name, value in self._fields.get(i, {}).items():
                setattr(o, name, value)
            for kind, amount in self._events.get(i, []):
                o.events.add(type=kind, amount=amount)
        self._events = {}
        return result


def sent(fake, i):
    """The message agent i got in the last step (None if it got none)."""
    return next((a for a in fake.steps[-1]["actions"] if a.agent_id == i), None)
