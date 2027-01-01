"""Policy-facing observations and motion interfaces extracted from the evaluated controllers."""
from types import SimpleNamespace as NS
import numpy as np
from pyrualean.hosts import libero_dojo_tools as tools, libero_scene as ls
from pyrualean.hosts.libero_dojo_tools import raw_state

CAMS=('cam_head','cam_right_wrist')

def snapshot(scene):
    assert not ls.privileged()
    import io
    views={}
    for k in CAMS:
        v=scene.view(k)
        mask=scene.robot_pixels(k,ls.world_map(v))
        views[k]={f:np.asarray(v[f]) for f in ('color','depth','intrinsic_matrix','extrinsic_matrix')}
        views[k]['robot']=mask
    return dict(instruction=scene.task_language,robot=raw_state(scene)),views

class Robot:
    OPEN=-1
    CLOSE=1
    def __init__(self,sim):
        self._session=tools.Session(sim)
        self.history=[]
    def _readonly(self,op,data):
        assert op=='descent_floor'
        return tools.descent_floor(self._session,**data)
    def _budget(self):
        s=self._session.scene
        return s.steps>=s.limit
    def state(self):
        s=self._session.scene
        assert not s.end_on_success
        m=tools._summary(s.tcp_pose())
        def one(arm):
            assert arm=='right'
            return NS(tcp_pos=m['xyz'],gripper=s.opening(),**m)
        return NS(arm=one,truncated=self._budget())
    def _log(self,label,response):
        if 'error' in response:raise ValueError(response['error'])
        fields=dict(blocked=False,ik_error=None,dist_to_target_m=None,truncated=self._budget())
        fields.update(response)
        self.history.append([label,fields])
        return NS(**fields)
    def move_to(self,xyz,**kw):
        return self._log('move_to',tools.move_pose(self._session,[float(v) for v in xyz],**kw))
    def set_gripper(self,arm,command):
        return self._log('set_gripper',tools.grip(self._session,arm=arm,gripper=command))
    def capture(self):
        return snapshot(self._session.scene)
    def steps(self):
        return self._session.scene.steps

class Guarded(Robot):
    def move_to(self,xyz,**kw):
        result=super().move_to(xyz,**kw)
        # Only a line which kinematics refused before moving. Never force a contact or bypass the guard.
        if (kw.get('path')=='line' and result.ik_error and not result.reached and not result.truncated
            and result.steps_used==0 and 'target itself is reachable' in str(result.ik_error)
            and self.state().arm('right').gripper>.90):
            return super().move_to(xyz,**dict(kw,path='auto'))
        return result

class Arm(Guarded):
    def camera_meta(self,cam):
        return {v:self.cal[cam][v].tolist() for v in ('extrinsic_matrix','intrinsic_matrix')}
