"""Additional travel and finger clearance for RGB-D PyRUA-Lean development.
Uses measured surfaces, public motion status and tool IK feedback only.
"""
import math
import numpy as np
from rgbd import back_project
def loss_radius(item,camera):
    p=back_project(camera)
    d=p[:,:,:2]-item.xy
    # Exclude the held object's central disk, and exclude robot pixels.
    m=np.isfinite(p[:,:,2]) & (p[:,:,2]>item.top-.040) & (~camera['robot'])
    rad=np.sum(d**2,axis=2)
    m&=(rad>(.52*item.length+.004)**2)&(rad<.130**2)
    return d[m],p[:,:,2][m]-item.top

def job_yaw(item,camera):
    if item.height<.036 or item.length>item.width*1.15 or item.length>.076 or len(item.pts)<40:return item.yaw
    offset,relative_z=loss_radius(item,camera)
    if len(offset)<8:return item.yaw
    yaws=item.yaw+np.array([0,90,45,-45,30,-30,60,-60,15,-15,75,-75])
    ang=np.deg2rad(yaws)
    axes=np.vstack([np.cos(ang),np.sin(ang)])
    jaw=np.abs(offset@axes)
    side=np.abs(offset@np.flip(axes*np.array([[1.],[-1.]]),axis=0))
    pad=np.hypot(jaw-.048,side)
    knuckle=np.where(relative_z[:,None]>.012,np.hypot(jaw-.062,side),np.inf)
    clearance=np.minimum(pad,.83*knuckle)
    clearance=np.sort(clearance,axis=0)[min(3,len(offset)-1)]
    shape=(item.pts[:,:2]-item.xy)@axes
    lo,hi=np.quantile(shape,[.003,.997],axis=0)
    allowed=(hi-lo<min(.075,item.width*1.09)) & (np.maximum(hi,-lo)<.038)
    gain=clearance.clip(max=.048)-.001*np.abs(yaws-item.yaw)/90.
    i=np.argmax(np.where(allowed,gain,-np.inf))
    if not allowed[i] or clearance[0]>.033 or gain[i]-gain[0]<.005:return item.yaw
    return float((yaws[i]+90)%180-90)
def rim_strategy(source,dest):
    # Rotating to grasp the rim on the side nearer the destination can move the
    # place point out of reach. Select a single translation-compatible offset.
    p=source.xy;d=dest.xy
    x=np.arange(0,360,15.)
    a=np.radians(x)
    offsets=.435*source.width*np.column_stack((np.cos(a),np.sin(a)))
    start=p+offsets
    finish=d+offsets
    # The lateral working envelope shrinks for high, far-away targets.
    def travel(x,z):
        return np.sqrt(x[:,0]**2+(x[:,1]+.45)**2+max(.0,z-.92)**2)
    cost=np.maximum(travel(start,source.top+.055),travel(finish,dest.top+.090))
    cost+=.012*(1.-np.cos(4*a))
    return float(x[int(np.argmin(cost))])
def plan_bowl(src,dest):
    # Keep this intervention fixed for both orientations and all scenes.
    angle=rim_strategy(src,dest)
    return dict(rim=True,side_deg=angle,lift=.102,contact=True)
