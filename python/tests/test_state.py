"""Frame: a StepResult to per-agent numpy arrays (no server needed)."""

import dataclasses

import numpy as np
import pytest

from neurogenesis.envs.state import BY_HAND, FIELDS, SIMPLE, Frame
from neurogenesis.mc.v1 import control_pb2, observation_pb2

Event = observation_pb2.Event
EV_FIELDS = {"ev_agent", "ev_type", "ev_item", "ev_value"}
N_EVENT_TYPES = len(Event.Type.values())
N_RECIPES = 50
EPISODE = control_pb2.EpisodeInfo(region_min_x=-100, region_min_z=200, region_size_x=64, region_size_z=64)


def sizes(n: int) -> dict:
    return {"n": n, "n_recipes": N_RECIPES, "n_event_types": N_EVENT_TYPES}


def make_obs(i: int, *, smell: bool = True, events=(), craftable=()) -> observation_pb2.AgentObs:
    """A fake observation whose values differ per agent, so rows mixed up by fill() are caught."""
    o = observation_pb2.AgentObs(
        agent_id=i, name=f"a{i}", alive=(i != 1), terminated=(i == 1), truncated=False,
        yaw=10.0 * i, pitch=-5.0 * i, on_ground=True, in_water=(i == 2), crouching=False, sprinting=(i == 0),
        using_item=False, health=20.0 - i, food=17 - i, saturation=5.5, air=300, selected_slot=i,
        inv_item=[i + 1] + [0] * 40, inv_count=[3 + i] + [0] * 40, inv_durability=[1.0] * 40 + [0.5],
        craftable=list(craftable),
    )
    o.pos.x, o.pos.y, o.pos.z = -90.5 + i, 64.0 + i, 210.25 - i
    o.vel.x, o.vel.y, o.vel.z = 0.1 * i, -0.08, 0.0
    o.crosshair.type = observation_pb2.Crosshair.BLOCK
    o.crosshair.block_id = 7 + i
    o.crosshair.block_pos.x, o.crosshair.block_pos.y, o.crosshair.block_pos.z = -91 + i, 63, 211
    o.crosshair.face = 1
    o.crosshair.entity_type = 30 + i
    o.crosshair.entity_id = 99999   # a runtime id: must not end up in the Frame
    o.crosshair.distance = 2.5
    o.container.open = (i == 0)
    o.container.menu_type = -1 if i == 0 else 0
    if smell:
        o.smell.left, o.smell.right = 0.25 * (i + 1), 0.5 * (i + 1)
    for t, item, amount in events:
        o.events.add(type=t, item_id=item, amount=amount)
    return o


def make_result(obs, episode_tick: int = 7, server_step_us: int = 1234) -> control_pb2.StepResult:
    return control_pb2.StepResult(tick=1000, episode_tick=episode_tick, server_step_us=server_step_us, obs=obs)


# ---------------------------------------------------------------------------------------------------------- zeros


def test_zeros_shapes_and_dtypes():
    f = Frame.zeros(sizes(3))
    for name, (shape, dtype) in FIELDS.items():
        want = (3, *(sizes(3)[d] if isinstance(d, str) else d for d in shape))
        a = getattr(f, name)
        assert a.shape == want, name
        assert a.dtype == dtype, name
        assert not a.any(), name
    for name in EV_FIELDS:
        assert getattr(f, name).shape == (0,), name
    assert f.episode_tick == 0 and f.server_step_us == 0 and f.has_smell is False


def test_zeros_frames_share_no_arrays():
    f, g = Frame.zeros(sizes(2)), Frame.zeros(sizes(2))
    f.alive[0] = True
    assert not g.alive.any()


def test_every_dataclass_field_is_in_the_table_or_set_by_hand():
    names = {f.name for f in dataclasses.fields(Frame)}
    assert names - set(FIELDS) == EV_FIELDS | {"episode_tick", "server_step_us", "has_smell"}


# ----------------------------------------------------------------------------------------------------------- fill


def test_fill_copies_every_field():
    f = Frame.zeros(sizes(3))
    obs = [make_obs(i, craftable=[i, 10 + i]) for i in range(3)]
    f.fill(make_result(obs), EPISODE)
    for i, o in enumerate(obs):
        for name in SIMPLE:
            np.testing.assert_allclose(getattr(f, name)[i], getattr(o, name), rtol=1e-6, err_msg=name)
        np.testing.assert_allclose(f.pos[i], (o.pos.x, o.pos.y, o.pos.z))
        np.testing.assert_allclose(f.vel[i], (o.vel.x, o.vel.y, o.vel.z), rtol=1e-6)
        np.testing.assert_allclose(f.rel_pos[i], (o.pos.x + 100, o.pos.y, o.pos.z - 200))   # y stays absolute
        np.testing.assert_allclose(f.smell[i], (o.smell.left, o.smell.right))
        assert f.crosshair_type[i] == observation_pb2.Crosshair.BLOCK
        assert f.crosshair_block[i] == 7 + i
        assert f.crosshair_entity_type[i] == 30 + i
        assert f.crosshair_face[i] == 1
        assert f.crosshair_dist[i] == pytest.approx(2.5)
        assert tuple(f.crosshair_pos[i]) == (-91 + i, 63, 211)
        assert f.container_open[i] == (i == 0)
        assert f.menu_type[i] == (-1 if i == 0 else 0)
        assert set(np.flatnonzero(f.craftable[i])) == {i, 10 + i}
    assert f.alive.tolist() == [True, False, True]
    assert f.terminated.tolist() == [False, True, False]
    assert f.episode_tick == 7 and f.server_step_us == 1234
    assert f.has_smell is True


def test_fill_keeps_shapes_and_dtypes():
    f = Frame.zeros(sizes(3))
    before = {n: (getattr(f, n).shape, getattr(f, n).dtype) for n in FIELDS}
    f.fill(make_result([make_obs(i) for i in range(3)]), EPISODE)
    assert {n: (getattr(f, n).shape, getattr(f, n).dtype) for n in FIELDS} == before


def test_fill_events():
    f = Frame.zeros(sizes(3))
    obs = [
        make_obs(0, events=[(Event.PICKED_UP, 5, 3.0), (Event.PICKED_UP, 6, 1.0), (Event.DAMAGE, 0, 2.5)]),
        make_obs(1),
        make_obs(2, events=[(Event.DEATH, 0, 0.0)]),
    ]
    f.fill(make_result(obs), EPISODE)
    # per agent and type
    assert f.event_count[0, Event.PICKED_UP] == 2
    assert f.event_amount[0, Event.PICKED_UP] == pytest.approx(4.0)
    assert f.event_count[0, Event.DAMAGE] == 1
    assert f.event_amount[0, Event.DAMAGE] == pytest.approx(2.5)
    assert not f.event_count[1].any()
    assert f.event_count[2, Event.DEATH] == 1
    assert f.event_count.sum() == 4
    # the raw list, in order
    assert f.ev_agent.tolist() == [0, 0, 0, 2]
    assert f.ev_type.tolist() == [Event.PICKED_UP, Event.PICKED_UP, Event.DAMAGE, Event.DEATH]
    assert f.ev_item.tolist() == [5, 6, 0, 0]
    np.testing.assert_allclose(f.ev_value, [3.0, 1.0, 2.5, 0.0])
    assert [getattr(f, n).dtype for n in ("ev_agent", "ev_type", "ev_item", "ev_value")] == \
        [np.int32, np.int32, np.int32, np.float32]


def test_next_fill_clears_events_and_craftable():
    f = Frame.zeros(sizes(2))
    f.fill(make_result([make_obs(0, events=[(Event.CONSUMED, 9, 1.0)], craftable=[3]), make_obs(1, craftable=[4])]),
           EPISODE)
    f.fill(make_result([make_obs(0), make_obs(1)]), EPISODE)
    assert not f.event_count.any()
    assert not f.event_amount.any()
    assert not f.craftable.any()
    for name in EV_FIELDS:
        assert getattr(f, name).shape == (0,), name
    assert f.ev_agent.dtype == np.int32 and f.ev_value.dtype == np.float32


def test_fill_without_smell():
    f = Frame.zeros(sizes(2))
    f.fill(make_result([make_obs(i, smell=False) for i in range(2)]), EPISODE)
    assert f.has_smell is False
    assert not f.smell.any()


def test_fill_rejects_wrong_agent_count():
    f = Frame.zeros(sizes(3))
    with pytest.raises(ValueError, match="length 2, expected 3"):
        f.fill(make_result([make_obs(0), make_obs(1)]), EPISODE)


def test_fill_rejects_wrong_agent_order():
    f = Frame.zeros(sizes(2))
    with pytest.raises(ValueError, match="agent_id 1, expected 0"):
        f.fill(make_result([make_obs(1), make_obs(0)]), EPISODE)


def test_fill_with_no_agents():
    f = Frame.zeros(sizes(0))
    f.fill(make_result([]), EPISODE)
    assert f.alive.shape == (0,)
    assert f.ev_agent.shape == (0,)


# ------------------------------------------------------------------------------------------------------- coverage


def test_every_agentobs_field_is_read_or_ignored():
    """A field added to AgentObs in the protocol fails here until the Frame reads it or it is listed as ignored."""
    read = set(SIMPLE) | {"agent_id", "pos", "vel", "smell", "crosshair", "container", "craftable", "events"}
    ignored = {"name"}
    assert {f.name for f in observation_pb2.AgentObs.DESCRIPTOR.fields} - read - ignored == set()


def test_by_hand_names_are_frame_fields():
    assert set(BY_HAND) - set(FIELDS) - EV_FIELDS == set()
