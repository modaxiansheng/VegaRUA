"""Adapter from a live RoboTwin env to a calibrated public observation."""
def twin_obs(env):
    import numpy as np
    head=env.get_obs()['observation']['head_camera']
    E=np.asarray(head['extrinsic_cv'],dtype=float)
    if E.shape==(3,4): E=np.vstack([E,[0,0,0,1]])
    return (head['rgb'],np.asarray(head['depth'])*.001,head['intrinsic_cv'],
            np.linalg.inv(E),env.get_instruction(),'head_camera')
