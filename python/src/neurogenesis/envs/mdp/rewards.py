"Reward function definitions"
from neurogenesis.mc.v1.observation_pb2 import Event

def picked_up(env):
    return env.frame.event_amount[:, Event.PICKED_UP]

