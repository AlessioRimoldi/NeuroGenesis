"Termination functions definition"
from numpy import ones, zeros
from neurogenesis.mc.v1.observation_pb2 import Event

def time_out(env):
    term = zeros(env.n_agents, dtype=bool)
    if env.episode_length >= env.max_episode_length:
        term = ones(env.n_agents, dtype=bool)
    return term

def died(env):  
    return env.frame.event_count[:, Event.DEATH] > 0
            