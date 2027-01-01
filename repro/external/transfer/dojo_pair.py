"""Pair controls for independent RoboDojo resets. No success predicate used in matching."""
import numpy as np

def acceptable(m):
    return (m['T']<=1e-5 and m['ee']<=0.00025 and m['table']<=.0001
           and m['depth_p999']<=.0005 and m['depth_area']<=.001
           and m['depth_missing']<=m['pixels']*.001)
def pack_joints(action):
    fields=('left_arm_joint_state','left_ee_joint_state','right_arm_joint_state','right_ee_joint_state')
    q=np.concatenate([np.asarray(action[k],dtype=float).reshape(-1) for k in fields])
    assert q.shape==(14,) and np.isfinite(q).all()
    return q
class TickRecorder:
    def __init__(self,env):
        self.env=env
        self.tick=[]
    def __enter__(self):
        self.advance=self.env.take_action
        def tap(action,*a,**kw):
            self.tick.append(pack_joints(action))
            return self.advance(action,*a,**kw)
        self.env.take_action=tap
        return self
    def __exit__(self,*exc):
        self.env.take_action=self.advance
    def emit(self,ticks):
        q=np.asarray(self.tick,dtype=float).reshape(-1,14)
        assert q.shape==(ticks,14)
        return q
