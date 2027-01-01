"""Public observations and mobile controller commands for a supplied environment."""
import numpy as np
from drawer_sensor import rotation
def sensor(env,data,index):
    name='robot0_agentview_'+('left' if index==0 else 'right')
    pix=np.array(data['video.'+name],copy=True)
    h,w=pix.shape[:2]
    z=data['video.'+name+'_depth'].astype(float).reshape(h,w)
    sim=env.unwrapped.env.sim
    m=sim.model
    near,far=m.vis.map.znear*m.stat.extent,m.vis.map.zfar*m.stat.extent
    depth=near/(1-z*(1-near/far))
    depth[(z<0)|(z>=1)]=np.nan
    cid=m.camera_name2id(name)
    foc=h/(2*np.tan(np.deg2rad(m.cam_fovy[cid])/2))
    K=np.array([[foc,0,(w-1)/2],[0,foc,(h-1)/2],[0,0,1.]])
    T=np.eye(4)
    T[:3,3]=sim.data.cam_xpos[cid]
    T[:3,:3]=sim.data.cam_xmat[cid].reshape(3,3)@np.diag([1,-1,-1])
    return pix,depth,K,T

def state(obs):
    return {k:np.array(x).reshape(-1) for k,x in obs.items() if k.startswith('state.')}

def action(dp=(0,0,0),dr=(0,0,0),grip=0,base=(0,0,0,0),mode=0):
    return {'action.'+key:np.asarray(x,dtype=np.float64) for key,x in zip(
        ('end_effector_position','end_effector_rotation','gripper_close','base_motion','control_mode'),
        (dp,dr,[grip],base,[mode]))}
