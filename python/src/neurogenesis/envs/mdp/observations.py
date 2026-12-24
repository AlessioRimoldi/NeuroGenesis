"Observation functions definition"

def smell(env):
    return env.frame.smell

def food(env):
    return env.frame.food[:, None]

