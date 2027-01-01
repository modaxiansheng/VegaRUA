"""One mobile pick-and-pull motion. The policy supplies an index and never receives a simulator predicate."""
from drawer_world import action,state,rotation
from scipy.spatial.transform import Rotation as Rot
import numpy as np

class StopMotion(Exception):pass

class Motion:
    def __init__(self,env,first,limit=214):
        self.env=env
        self.unseen=[]
        self.obs=first
        self.start=state(first)
        self.commands=[]
        self.trace=[]
        self.limit=limit
        self.ended=False
    def step(self,a):
        if self.ended or len(self.commands)>=self.limit:raise StopMotion()
        assert all(np.max(np.abs(x))<=1. and np.isfinite(x).all() for x in a.values())
        row=np.concatenate(list(a.values()))
        assert len(row)==12
        self.commands.append(row)
        self.obs,reward,self.ended,truncated,private=self.env.step(a)
        self.unseen.append(bool(reward>0))
        self.ended=bool(self.ended or truncated)
    def pose(self):
        s=state(self.obs)
        r=rotation(self.start)
        change=r.T@rotation(s)
        base=r.T@(s['state.base_position']-self.start['state.base_position'])
        current=change@s['state.end_effector_position_relative']+base
        q=change@Rot.from_quat(s['state.end_effector_rotation_relative']).as_matrix()
        gap=abs(float(np.diff(s['state.gripper_qpos'])[0]))
        return base,change,current,q,gap
    def record(self,label,target=None):
        base,r,p,q,w=self.pose()
        item=dict(tick=len(self.commands),phase=label,base=base.tolist(),tip=p.tolist(),
                  angle=Rot.from_matrix(q).as_rotvec().tolist(),gap=w,frame=r.tolist())
        if target is not None:item.update(target=target.tolist(),offset=(p-target).tolist())
        self.trace.append(item)
    def base_move(self,dest,grip,cap=32,speed=.78):
        for i in range(cap):
            xy,R,*_=self.pose()
            vec=R.T@(dest-xy)
            vec=vec[:2]
            if abs(vec).max()<.012:break
            cmd=np.where(abs(vec)<.012,0,np.clip(np.sign(vec)*.26+vec*8.,-speed,speed))
            self.step(action(grip=grip,base=[*cmd,0.,0.],mode=1))
        for i in range(4):self.step(action(grip=grip,mode=1))
    def reach(self,label,point,ori,grip,tol=.009,cap=38,minimum=1,speed=1.):
        for i in range(cap):
            base,R,p,q,gap=self.pose()
            vec=R.T@(point-p)
            rot=Rot.from_matrix(R.T@ori@q.T@R).as_rotvec()
            if i>=minimum and np.linalg.norm(vec)<tol and np.linalg.norm(rot)<.055:break
            dp=np.clip(vec/.031,-speed,speed)
            dr=np.clip(rot/.32,-.95,.95)
            self.step(action(dp,dr,grip))
        self.record(label,point)
        return float(np.linalg.norm(self.pose()[2]-point))
    def run(self,target,sign=1,standoff=.59):
        obj=np.array(target,dtype=float)
        try:
            self.record('start')
            arm_side=.12*(1 if obj[1]>=0 else -1)
            base=np.array([obj[0]-standoff,obj[1]-arm_side,0.])
            self.base_move(base,0)
            self.record('align')
            theta=.10
            z=np.array([np.cos(theta),0,-np.sin(theta)])
            y=sign*np.array([np.sin(theta),0,np.cos(theta)])
            q=np.column_stack((np.cross(y,z),y,z))
            pos=obj-np.array([.19,0.,-.15])
            self.reach('above',pos,q,0,cap=36)
            hover=obj-z*.083
            delta=self.reach('to bar',hover,q,0,tol=.006,cap=29)
            if delta>.045:return 'approach'
            grip=obj+.002*z
            delta=self.reach('grip point',grip,q,0,tol=.0035,cap=20,speed=.55)
            if delta>.016:return 'precision'
            self.reach('close',grip,q,1,tol=.005,cap=10,minimum=9)
            dest=self.pose()[0].copy()
            dest[0]-=.46
            self.base_move(dest,1,cap=39,speed=.62)
            self.record('withdraw')
            for j in range(7):self.step(action(grip=0.))
            self.record('release')
            return 'motion'
        except StopMotion:
            self.record('stop')
            return 'horizon'
