"Action function definition"

def keys(env, a, msgs, keys=("forward",)):
    if a.shape[1] != len(keys):
        raise ValueError(f"keys: {len(keys)} keys {keys} need an ActTerm dim of {len(keys)}, got {a.shape[1]}")
    for i in range(env.n_agents):
        for j,key in enumerate(keys):
            setattr(msgs[i], key, a[i, j] > 0)

def camera(env, a, msgs, max_rate = 300.0, yaw = True, pitch=False):
    if not yaw and not pitch:
        raise ValueError(f"Both pitch and yaw camera commands are false.")
    dim = int(bool(yaw)) + int(bool(pitch))
    if a.shape[1] != dim:
        raise ValueError(f"camera: yaw={yaw}, pitch={pitch} need an ActTerm dim of {dim}, got {a.shape[1]}")
    for i in range(env.n_agents):
        if yaw and pitch:
            msgs[i].camera_dyaw = a[i,0]*max_rate*env.step_dt
            msgs[i].camera_dpitch = a[i,1]*max_rate*env.step_dt
        elif yaw:
            msgs[i].camera_dyaw = a[i,0]*max_rate*env.step_dt
        elif pitch:
            msgs[i].camera_dpitch = a[i,0]*max_rate*env.step_dt
        