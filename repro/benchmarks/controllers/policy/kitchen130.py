# Derived for the independent follow-up in build130.py.
# Derived for the independent follow-up in build125.py.
# Derived from a verified development controller by build120.py.
"""Compose unmodified PyRUA-Lean primitives from observed relationships.
Accept language and RGB-D observations only. No access to evaluation feedback.
"""
from dataclasses import replace
import numpy as np
import re

class Level:
    """Make the vertical pose fully specified after using a side-on skill."""
    def __init__(self,arm):self.arm=arm
    def __getattr__(self,name):return getattr(self.arm,name)
    def move_to(self,xyz,**kwargs):
        if kwargs.get('pitch')==90 and 'yaw' in kwargs:
            kwargs.setdefault('roll',0.)
        return self.arm.move_to(xyz,**kwargs)

def contact_width(obj):
    # The grasp routine closes 35 mm below the top of tall shapes.
    z=obj.top-min(.035,.48*obj.height)
    band=obj.pts[np.abs(obj.pts[:,2]-z)<.012]
    if len(band)<20:return obj
    radius=float(np.quantile(np.linalg.norm(band[:,:2]-obj.xy,axis=1),.90))
    if not .004<radius<.48*obj.width:return obj
    return replace(obj,width=2*radius,length=2*radius)
from furniture import support
from support120 import isolated as find
from clearance import plan_bowl
from pyrualean import grasp_motion as skill, pull_motion, turn_motion

def as_target(src,p):
    mid=p['center_xyz'];top=float(p['top_z']);h=float(p['height_m'])
    return replace(src,x=float(mid[0]),y=float(mid[1]),top=top,bottom=top-h,
                width=float(p['width_m']),length=float(p['length_m']),yaw=0.,cavity=0.)

def slide(r,plate,stove,camera):
    # Translate a shallow disk by pressing the outside of the rim.
    front=np.array(camera['extrinsic_matrix'])[:2,3]-stove.xy
    front=np.eye(2)[np.argmax(abs(front))]*np.sign(front)
    # Leave room for sliding inertia before retracting the hand.
    target=stove.xy+front*(.5*stove.length+.68*plate.width)
    # Separate lateral travel and the final approach to avoid sweeping through clutter.
    across=target-front*(front@(target-plate.xy))
    first=press(r,plate,across)
    if not first.get('reached') or r.state().truncated:return dict(first=first)
    a=r.move_to([0.,.08,plate.bottom+.225],arm='right',pitch=90.,yaw=0.,roll=0.,gripper=r.CLOSE,path='auto')
    if not a.reached or a.truncated:return dict(first=first,reason='view')
    from rims import rings
    options=[x.det() for x in rings(r.capture()[1]['cam_head']) if abs(x.radius*2-plate.width)<.019 and x.depth<.027]
    if not options:
        from rgbd import back_project
        cam=r.capture()[1]['cam_head']
        cloud=back_project(cam)
        band=np.isfinite(cloud[:,:,2])&(~cam['robot'])
        band&=(cloud[:,:,2]>plate.bottom+.002)&(cloud[:,:,2]<plate.top+.018)
        band&=np.linalg.norm(cloud[:,:,:2]-across,axis=2)<.76*plate.width
        if band.sum()<155:return dict(first=first,reason='rim')
        low,high=np.quantile(cloud[band][:,:2],[.008,.992],axis=0)
        center=.5*(low+high)
        if np.min(high-low)<.65*plate.width:return dict(first=first,reason='span')
        options=[replace(plate,x=float(center[0]),y=float(center[1]))]
    current=min(options,key=lambda p:np.linalg.norm(p.xy-across))
    second=press(r,current,target)
    return dict(first=first,observed=current.xy.tolist(),second=second)

def press(r,plate,target):
    vec=target-plate.xy
    dist=np.linalg.norm(vec)
    if dist<.016:return dict(no_motion=True)
    u=vec/dist
    yaw=-90. if abs(u[0])>abs(u[1]) and u[0]<0. else 0.
    pitch=60. if abs(u[0])>abs(u[1]) else 57.
    start=plate.xy-(plate.width*.5+.018)*u
    stop=target-(plate.width*.5+.003)*u
    z=plate.bottom+min(.013,plate.height*.65)
    def move(p,h):
        return r.move_to([*p,h],arm='right',pitch=pitch,yaw=yaw,roll=0.,gripper=r.CLOSE,path='line')
    a=r.move_to([*start,z+.090],arm='right',pitch=pitch,yaw=yaw,roll=0.,gripper=r.CLOSE,path='auto')
    rec=dict(target=target.tolist(),travel=float(dist),stage='start')
    if not a.reached or a.truncated:return rec
    floor=skill.descent_floor(r,'right',[*start,z],plate.top+.009,pitch=pitch,yaw=yaw)
    if floor and floor.get('admitted_z') is not None:
        z=max(z,float(floor['admitted_z'])+.0006)
        final=skill.descent_floor(r,'right',[*stop,z],plate.top+.009,start=[*start,z],pitch=pitch,yaw=yaw)
        if final and final.get('admitted_z') is not None:z=max(z,float(final['admitted_z'])+.0006)
        rec.update(z=z)
    b=move(start,z)
    rec.update(stage='descent')
    if not b.reached or b.truncated:return rec
    c=move(stop,z)
    if c.ik_error and c.steps_used==0 and not c.blocked and not c.truncated:
        # On an unreachable straight segment, try guarded short pushes on the same line.
        for step in np.linspace(start,stop,6)[1:]:
            c=move(step,z)
            if not c.reached or c.truncated:break
    rec.update(stage='slide',reached=bool(c.reached))
    if not c.truncated:
        if c.reached:
            now=np.asarray(r.state().arm('right').tcp_pos[:2],dtype=float)
            retreat=r.move_to([*(now-.025*u),z+.003],arm='right',pitch=pitch,yaw=yaw,
                    roll=0.,gripper=r.CLOSE,path='line')
            rec['cleared_edge']=bool(retreat.reached)
        if not r.state().truncated:move(r.state().arm('right').tcp_pos[:2],z+.090)
    return rec

def place_on_rails(r,source,rack):
    # Infer slope from visible high runners, skipping the raised end stop.
    uv=(rack.pts[:,:2]-rack.xy)
    span=np.arange(-.5*rack.width,.51*rack.width,.008)
    ridge=[]
    for x in span:
        pts=rack.pts[np.abs(uv[:,0]-x)<.005]
        if len(pts)>24:ridge.append([x,float(np.quantile(pts[:,2],.83))])
    if len(ridge)<6:return dict(reason='rack mostly hidden')
    a=np.array(ridge)
    a=a[a[:,1]>np.quantile(a[:,1],.38)]
    m,z=np.polyfit(a[:,0],a[:,1],1)
    if not .08<m<1.2:return dict(reason='unsupported slope')
    held=skill.grasp(r,replace(contact_width(source),yaw=90.).pose(),rim=False,lift=.15,contact=True)
    d=dict(held=held,slope=float(m))
    if not held.get('holding'):return d
    reach=float(held['height'])
    pitch=float(np.degrees(np.arctan(m)))
    tangent=np.array([1.,0.,m])/np.hypot(1.,m)
    normal=np.array([-m,0.,1.])/np.hypot(1.,m)
    # Centre the bottle on the higher, slanted shelf instead of over the gap.
    tcp=np.r_[rack.xy,z]+(reach-source.height*.50+.24*rack.width)*tangent+(.56*source.width+.002)*normal
    # Keep a neck pinch and the wrist away from raised stops.
    high=rack.pts[rack.pts[:,2]>z+m*(rack.pts[:,0]-rack.x)+.018,:2]
    if len(high)>12:
        offset=(rack.length-source.width)*.25
        sign=-1 if np.median(high[:,1])>=rack.y-.003 else 1
        tcp[1]+=sign*offset
    top=tcp+[0.,0.,.07]
    d.update(pose=tcp.tolist(),pitch=pitch)
    for i,(pt,path) in enumerate([(top,'auto'),(tcp,'line')]):
        mv=r.move_to(pt,arm='right',pitch=pitch,yaw=90.,roll=0.,gripper=r.CLOSE,path=path)
        d['stage']=i
        if mv.truncated:return d
        if not mv.reached:
            if i==0 or not mv.blocked or mv.ik_error or mv.dist_to_target_m>.034:return d
            # The bottle can meet the grooves before the predicted centre reaches the plane.
            d['early_contact']=float(mv.dist_to_target_m)
    rel=r.set_gripper('right',r.OPEN)
    d['opening']=float(rel.opening)
    if not rel.truncated:r.move_to(top,arm='right',pitch=pitch,yaw=90.,roll=0.,gripper=r.OPEN,path='line')
    return d

def observe_lip(r,cabinet):
    from rgbd import back_project
    cam=r.capture()[1]['cam_head']
    xyz=back_project(cam)
    n=np.asarray(cabinet['direction'])
    s=cabinet['surface']
    t=xyz[:,:,:2]-np.asarray(s['center_xyz'][:2])
    d=t@n-.5*s['width_m']
    across=t@np.array([-n[1],n[0]])
    z=xyz[:,:,2]
    mask=(np.abs(across)<.47*s['length_m'])&(d>.009)&(d<.27)&(z>s['top_z']-.020)&(z<s['top_z']+.005)&~cam['robot']
    if mask.sum()<44:return None
    return float(np.quantile(d[mask],.989))

def execute(r,language,views):
    r=Level(r)
    text=language.lower().strip()
    cam=views['cam_head']
    found=find(cam)
    log=dict(available=sorted(found))
    def skip(why):
        log.update(reason=why)
        return log
    if 'turn on' in text:
        if 'switch' not in found:return skip('missing switch')
        part=dict(found['switch'])
        # A small lead on the closing fingers keeps the lifting side clear of the knob.
        part['grasp_yaw']=float(part.get('grasp_yaw',0.) or 0.)-2.5
        # A far rim near the wrist joint limit needs clearance at the top.
        part['height_m']=min(float(part.get('height_m',.028)),.027)
        log['turn']=turn_motion.turn(r,part,60.)
        return log
    if 'push' in text and 'plate' in text and 'stove' in text:
        if not {'plate','stove'}<=found.keys():return skip('missing planar pair')
        log['slide']=slide(r,found['plate'],found['stove'],cam)
        return log
    if 'drawer' in text and 'open' in text:
        if 'drawer' not in found:return skip('no pulls')
        cabinet=found['drawer']
        pulls=cabinet['handles']
        if 'middle' in text and len(pulls)<3:return skip('unresolved drawer level')
        pick=-1 if 'top' in text else len(pulls)//2 if 'middle' in text else 0
        handle=pulls[pick]
        log['pull']=pull_motion.pull(r,handle,.88*cabinet['travel'],pitch=18.)
        if 'inside' not in text:return log
        pulled=log['pull']['travelled_m']
        log['after_open']=observe_lip(r,cabinet)
        if pulled<.09:return skip('insufficient opening')
        from placement130 import clear_handle
        log['clear_pull']=clear_handle(r,cabinet)
        if r.state().truncated:return log
        dst=cabinet['surface'].copy()
        target=np.asarray(dst['center_xyz'][:2])+np.asarray(cabinet['direction'])*(.5*dst['width_m']+.50*pulled)
        dst['center_xyz']=[*target,dst['top_z']-.003]
    elif 'top' in text and 'drawer' in text:
        if 'drawer' not in found:return skip('cabinet surface not clear')
        dst=found['drawer']['surface']
    else:dst=None
    if 'put' not in text:return skip('unsupported action')
    head,*tail=re.split(r'\b(?:on|inside|in)\b',text.split('put',1)[1].strip(),maxsplit=1)
    noun=next((k for n,k in [('bowl','bowl'),('bottle','bottle'),('cream cheese','box')] if n in head),None)
    if noun not in found:return skip('source not visible')
    item=found[noun]
    if dst is None:
        goal=next((k for k in ('bowl','plate','rack','stove') if tail and k in tail[0]),None)
        if goal not in found:return skip('target not visible')
        if goal=='rack':
            log['rack']=place_on_rails(r,item,found[goal])
            return log
        dst=found[goal].pose()
    if noun=='bottle':
        item=contact_width(item)
        if 'top' in text:
            # Inset the footprint towards the robot while preserving an edge margin.
            dst=dst.copy()
            mid=np.array(dst['center_xyz'],float)
            u=mid[:2]-[0.,-.45]
            mid[:2]-=u/np.linalg.norm(u)*min(.05,dst['width_m']*.22)
            dst['center_xyz']=mid.tolist()
    target=as_target(item,dst)
    options=plan_bowl(item,target) if noun=='bowl' else dict(rim=False,lift=.115,contact=True)
    if noun=='bowl':
        if 'inside' in text:
            # Favour the open quadrant between the cabinet and the tallest object.
            # Grip on the side facing away from the tall obstacle. Keep the
            # open jaws parallel to the line from the cabinet rim to the bowl.
            if 'drawer' not in found:return skip('drawer not visible')
            center=np.array(found['drawer']['surface']['center_xyz'][:2])
            delta=item.xy-center
            angle=float(np.degrees(np.arctan2(delta[1],delta[0]))%360)
            options.update(side_deg=angle,lift=.129)
        elif 'plate' in text or 'top' in text or 'stove' in text:
            # Avoid a tall neighbour in the default approach corridor.
            near=found.get('bottle')
            if near and np.linalg.norm(near.xy-item.xy)<.175:options.update(side_deg=180.)
    held=skill.grasp(r,item.pose(),**options)
    log['grasp']=held
    if not held.get('holding'):return log
    if 'inside' in text:
        extension=observe_lip(r,cabinet)
        log['after_pick']=extension
        if extension is not None and extension>.066:
            midpoint=np.asarray(cabinet['surface']['center_xyz'][:2])
            xy=midpoint+np.asarray(cabinet['direction'])*(.5*dst['width_m']+.5*extension)
            dst['center_xyz']=[*xy,dst['center_xyz'][2]]
    log['place']=skill.place(r,dst,held,recover=True,lower_m=.048 if 'inside' in text else min(.04,dst.get('hollow_m',0.)))
    return log
