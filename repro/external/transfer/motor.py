"""Measured joint control on RoboTwin. Policies may use only public observables, never task state or labels."""
from pathlib import Path
import os,sys,hashlib,types,math,contextlib
import numpy as np

def load_tools():
    src=Path(__file__).resolve().parent
    for key,pin in [('robotwin_kinematics','d4d5d1f855ab8185cb2e63db2fe62cfcc114e4cb194c07c1307f05b5d856eb9b'),
                    ('robotwin_sight','c1c3e98aa6ca7bcf8562ad9e87d617f4d665adb92362fb36db43575da44191c0'),
                    ('robotwin_dojo_tools','90db8dd0d19e1f97f3420226fb8ff2fa7246ad0f39c0ba8b6f8cc854f8fbfe90')]:
        assert hashlib.sha256((src/'hosts'/(key+'.py')).read_bytes()).hexdigest()==pin
    sys.path.insert(0,str(src))
    from hosts import robotwin_kinematics as kin,robotwin_sight as sight,robotwin_dojo_tools as tools
    return kin,sight,tools

kin,sight,tools=load_tools()

def cloud(z,K,T):
    y,x=np.indices(z.shape)
    pix=np.stack([x,y,np.ones_like(z)],-1)
    z=np.where((z>0)&np.isfinite(z),z,np.nan)
    return ((pix@np.linalg.inv(K).T)*z[...,None])@T[:3,:3].T+T[:3,3]

def extract(observation,base=None):
    """A fixed geometric detector for small tabletop solids. No colour names, robot goals or object state."""
    import cv2
    rgb,z,K,T=observation[:4]
    w=cloud(z,K,T)
    table=float(sight.table_height(w)) if base is None else base
    up=w[:,:,2]-table
    plausible=(up>.008)&(up<.25)&(np.abs(w[:,:,0])<.455)&(w[:,:,1]>-.282)&(w[:,:,1]<.29)
    n,labels,sizes,_=cv2.connectedComponentsWithStats(plausible.astype(np.uint8),8)
    pieces=[]
    for i in range(1,n):
        area=int(sizes[i,cv2.CC_STAT_AREA])
        if not 32<=area<=.2*labels.size:continue
        mask=labels==i
        g=sight.object_geometry(w[mask],table)
        if not g or not .016<=g['height_m']<=.235:continue
        if not (.011<=g['width_m']<=.123 and .014<=g['length_m']<=.14):continue
        r,c=np.nonzero(mask)
        # The measured ray count is a support score, never a learned probability.
        g['support_pixels']=area
        g['centroid_rc']=[round(float(r.mean()),2),round(float(c.mean()),2)]
        pieces.append((g,mask))
    pieces.sort(key=lambda e:(-e[0]['support_pixels'],e[0]['centroid_rc']))
    return table,pieces

def graspable(g):
    # Tabletop building pieces, including under partial occlusion. Reject the arm and completed towers.
    h,l,w=[g[k] for k in ('height_m','length_m','width_m')]
    return .016<=h<=.083 and w>=.012 and l<=.10 and max(l,h)<=2.3*min(h,w)

class Rig:
    """Map only public encoders, native action budget and end-of-episode to the frozen tools."""
    def __init__(self,env):
        self.env=env
        self.trace=[]
        self.commands=[]
        self.measured={}
        for side in kin.ARMS:
            e=getattr(env.robot,side+'_entity')
            joints=e.get_active_joints()
            arm=[joints.index(j) for j in getattr(env.robot,side+'_arm_joints')]
            fingers=[joints.index(f[0]) for f in getattr(env.robot,side+'_gripper')]
            assert len(arm)==6 and len(fingers)==2
            self.measured[side]=(e,arm,fingers)
        self.primitive=types.SimpleNamespace(rig=self,_check_cancelled=lambda:None)
        self.start={a:tools._joints(self.state(),a) for a in kin.ARMS}

    def state(self):
        state=dict(arm_qpos_real12=[],qpos_target14=[])
        for a,(e,arm,fingers) in self.measured.items():
            target=getattr(self.env.robot,'get_'+a+'_arm_jointState')()
            q=np.asarray(e.get_qpos(),dtype=float)
            state['arm_qpos_real12']+=q[arm].tolist()
            state['qpos_target14']+=list(map(float,target))
            state[a+'_finger_qpos']=q[fingers].tolist()
            state[a+'_gripper']=float(target[-1])
        return state

    def over(self):
        # The native client will accept no further command after a terminal event.
        return bool(self.env.eval_success or self.env.take_action_cnt>=self.env.step_lim)

    def status(self):
        return dict(step=int(self.env.take_action_cnt),step_limit=int(self.env.step_lim))

    def run(self,actions,check):
        count=0
        with open(os.devnull,'w') as quiet,contextlib.redirect_stdout(quiet):
            for a in actions:
                if self.over():break
                check()
                a=np.asarray(a,dtype=float)
                assert a.shape==(14,) and np.isfinite(a).all()
                prev=int(self.env.take_action_cnt)
                self.commands.append(a.copy())
                self.env.take_action(a,action_type='qpos')
                assert int(self.env.take_action_cnt)==prev+1
                count+=1
        return count

    def move(self,a,target,yaw,path):
        r=tools.move_pose(self.primitive,self.start,list(target),arm=a,pitch=90,yaw=float(yaw),roll=0,path=path)
        self.trace.append(dict(action='move',**r))
        return r
    def grip(self,a,cmd):
        r=tools.grip(self.primitive,a,cmd)
        self.trace.append(dict(action='grip',**r))
        return r
    def home(self,a):
        r=tools.home(self.primitive,self.start,arm=a,lift=False)
        self.trace.append(dict(action='home',**r))
        return r
    def transfer(self,g,xy,support):
        """Top grasp, transport and release with encoder feedback. Support is a measured height."""
        xyz=g['center_xyz']
        x,y=xyz[:2]
        a='left' if x<0 else 'right'
        table=float(kin.TABLE_Z)
        h=float(g['height_m'])
        z=table+max(.0155,min(.03,h*.44))
        dz=z-table
        px,py=map(float,xy)
        lift=max(.087,h+.043)
        high=max(table+lift,float(support)+dz+.04)
        heading=g['grasp_yaw']
        if g['length_m']<=1.25*g['width_m']:
            heading=(heading+45)%90-45
        def reach(v,how='line',allow=.009):
            if self.over():return False
            result=self.move(a,v,heading,how)
            return not self.over() and not result.get('ik_error') and result.get('dist_to_target_m',9.)<=allow
        note='interrupted'
        if not reach([x,y,table+lift],'auto',.016):note='approach'
        elif not reach([x,y,z]):note='down'
        else:
            status=self.grip(a,1)
            if not status.get('holding') or status.get('width_m',0)<.008:note='empty'
            elif not reach([x,y,table+lift],'line',.014):note='lift'
            elif tools._opening(self.state(),a)<.10:note='lost'
            elif not reach([px,py,high],'auto',.016):note='carry'
            elif not reach([px,py,float(support)+dz+.0055],'line',.010):note='lower'
            else:note='released'
        if not self.over():
            self.grip(a,-1)
            if not self.over():
                tip=tools._pose_summary(a,tools._joints(self.state(),a))
                current=tip['xyz']
                self.move(a,[current[0],current[1],max(current[2],high)],tip['yaw'],'line')
            if not self.over():self.home(a)
        return dict(event=note,arm=a,steps=int(self.env.take_action_cnt))
