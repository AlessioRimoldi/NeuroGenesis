"Action function definition"

def keys(env, a, msgs, keys=("forward",)):
    for i in range(env.n_agents):
        for j,key in enumerate(keys):
            setattr(msgs[i], key, a[i, j] > 0)

def camera(env, a, msgs, max_rate = 300.0, yaw = True, pitch=False):
    if pitch is False and yaw is False:
        raise ValueError(f"Both pitch and yaw camera commands are false.")
    for i in range(env.n_agents):
        if yaw and pitch:
            msgs[i].camera_dyaw = a[i,0]*max_rate*env.step_dt
            msgs[i].camera_dpitch = a[i,1]*max_rate*env.step_dt
        elif yaw:
            msgs[i].camera_dyaw = a[i,0]*max_rate*env.step_dt
        elif pitch:
            msgs[i].camera_dpitch = a[i,0]*max_rate*env.step_dt
        