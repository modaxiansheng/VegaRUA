"""Dual-arm adapter. Shared resolver, decision boundary, selectors and image delivery come from the frozen revision."""
from types import MethodType
import numpy as np
from pyrualean import decision,grounding as g
from pyrualean.hosts import robotwin_sight as sight,robotwin_kinematics as kin,robotwin_dojo_tools as tools

GUIDE="""
## Measured candidates and arm actions
robo.locate also returns pose.grounding. It lists measured candidates and states what is ambiguous. When several objects fit, the reply can carry decision_required with numbered groups. Motion waits for this reply. In the next Python cell, pass robo.candidate(group, number) directly to the action or refine the description. Both numbers start at 1. A candidate is a dictionary. Its center_xyz, width_m, length_m, top_z and grasp_yaw have the same meaning as on a pose. An old group expires on motion. A refused action has not run. Check what remains before you finish.
robo.pick(item, arm=None) attempts a top grasp, closes and lifts. item is a description, pose or chosen candidate. arm may be 'left' or 'right', or None to choose by side. robo.place_at([x,y], surface_z=None, arm=None) puts the held item on that surface and retracts. Omit surface_z for the table. Use an object's top_z to stack on it. robo.transfer(item, destination, arm=None) does both. The destination may be a description, candidate, pose or [x,y] or [x,y,surface_z]. The helper uses one arm throughout. It is for loose objects graspable from above. A release does not establish placement. Check the scene. For handles, handovers, articulated parts, or different grasps, use the motion API above. Every motion spends native actions. Use live camera feedback when needed.
"""

class Session:
    def __init__(self,tk,sam):
        self.tk=tk;self.sam3_client=sam;self.scene=self
    @property
    def steps(self):return self.tk.rig.status()['step']
    def world(self,camera):return self.tk.rig.view(camera)[1]
    def views(self):return self.tk.rig.obs()['vision']

def measure(session,camera,text,hit):
    mask=np.asarray(hit.mask,bool)
    world=session.world(camera)
    summary=sight.mask_summary(mask)
    out=dict(found=True,camera=camera,text_prompt=text,score=round(float(hit.score),3),
             area_px=summary['area_px'],centroid_rc=summary['centroid_rc'],views=1)
    geo,info=sight.measure(mask,world,kin.TABLE_Z,drop=tools._robot_pixels(session.tk._primitives,world))
    if geo is None:
        out['geometry_error']=info.get('error') or 'too few valid camera measurements'
    else:
        out.update(geo)
        if info.get('note'):out['height_guess']=info['note']
    return out

def setup(tk,sam):
    tk.session=Session(tk,sam)
    def locate(text_prompt,camera='cam_head',min_score=.2):
        return g.resolve(tk.session,camera,text_prompt,float(min_score),measure)
    tk._tools['locate']=locate

def guarded(self,tool,kwargs,build):
    decision.guard(self)
    answer=self._plain_stateful(tool,kwargs,build)
    if tool=='grip' and float(kwargs.get('gripper',0))<0:self._grasp.pop(kwargs['arm'],None)
    return answer

def move(self,arm,xyz,yaw,path,tol):
    r=self.move_to(xyz,arm=arm,pitch=90.,yaw=yaw,roll=0.,path=path)
    return not r.ik_error and r.dist_to_target_m<=tol

def pick_pose(self,obj,arm):
    decision.guard(self)
    assert g.usable(obj)
    x,y,z=map(float,g._get(obj,'center_xyz'))
    arm=arm if arm is not None else ('left' if x<0 else 'right')
    if arm not in ('left','right'):raise ValueError('unknown arm')
    if arm in self._grasp:return dict(holding=True,arm=arm,reason='hand already occupied')
    floor=float(kin.TABLE_Z)
    top=float(g._get(obj,'top_z') or z)
    width=float(g._get(obj,'width_m') or 0.)
    length=float(g._get(obj,'length_m') or width)
    height=max(.009,float(g._get(obj,'height_m') or 2*(z-floor)))
    base=max(floor,top-height)
    dh=max(.014,min(height*.44,.068))
    grip_z=min(top-.003,base+dh)
    if grip_z<floor+.009:return dict(arm=arm,holding=False,reason='object too low for a top grasp')
    yaw=float(g._get(obj,'grasp_yaw') or 0.)
    if length<=width*1.25:yaw=(yaw+45)%90-45
    high=max(floor+.09,top+.044)
    if self.state().arm(arm).gripper<.9:self.set_gripper(arm,self.OPEN)
    if not move(self,arm,[x,y,high],yaw,'auto',.016):return dict(arm=arm,holding=False,reason='approach failed')
    if not move(self,arm,[x,y,grip_z],yaw,'line',.009):return dict(arm=arm,holding=False,reason='descent failed')
    hand=self.set_gripper(arm,self.CLOSE)
    if not hand.holding or (hand.width_m or 0.)<.005:
        self.set_gripper(arm,self.OPEN)
        move(self,arm,[x,y,high],yaw,'line',.016)
        return dict(arm=arm,holding=False,reason='no object measured between fingers')
    self._grasp[arm]=dict(yaw=yaw,dh=grip_z-base,high=high)
    lifted=move(self,arm,[x,y,high],yaw,'line',.014)
    if self.state().arm(arm).gripper<.065:
        self._grasp.pop(arm,None)
        return dict(arm=arm,holding=False,reason='fingers closed during lift')
    return dict(arm=arm,holding=True,lifted=lifted,width_m=hand.width_m)

def pick(self,item,arm=None):
    obj,why=g._target(self,item,'item')
    if why:return why
    return pick_pose(self,obj,arm)
def place(self,xy,surface_z=None,arm=None):
    decision.guard(self)
    if arm is None and len(self._grasp)==1:arm=next(iter(self._grasp))
    if arm not in self._grasp:return dict(released=False,reason='choose an arm holding an object from pick')
    x,y=map(float,xy)
    data=self._grasp[arm]
    yaw=data['yaw']
    drop=(kin.TABLE_Z if surface_z is None else float(surface_z))+data['dh']+.0055
    high=max(drop+.04,data['high'])
    if not move(self,arm,[x,y,high],yaw,'auto',.016):return dict(released=False,arm=arm,reason='carry failed')
    if not move(self,arm,[x,y,drop],yaw,'line',.010):return dict(released=False,arm=arm,reason='lowering failed')
    r=self.set_gripper(arm,self.OPEN)
    self._grasp.pop(arm,None)
    if move(self,arm,[x,y,high],yaw,'line',.016):self.home(arm)
    return dict(arm=arm,released=bool(r.opening>.8),verified=None)
def transfer(self,item,destination,arm=None):
    obj,why=g._target(self,item,'item')
    if why:return why
    if isinstance(destination,(list,tuple,np.ndarray)):
        if len(destination) not in (2,3):raise ValueError('expected [x,y] or [x,y,surface_z]')
        xy=destination[:2];z=destination[2] if len(destination)==3 else None
    else:
        dest,why=g._target(self,destination,'destination')
        if why:return why
        xy=g._get(dest,'center_xyz')[:2];z=g._get(dest,'top_z')
    held=pick_pose(self,obj,arm)
    if not held.get('lifted'):return dict(held,released=False)
    return place(self,xy,z,held['arm'])
def install(robot,text):
    g.install(robot,text)
    robot._stateful=MethodType(guarded,robot)
    robot.pick=MethodType(pick,robot)
    robot.place_at=MethodType(place,robot)
    robot.transfer=MethodType(transfer,robot)
    robot._grasp={}
    robot._motion_log=[]
