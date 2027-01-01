# Derived from a verified development controller by build120.py.
"""Use a second depth cue for partially obscured and tilted bowls."""
import numpy as np
import re
from dataclasses import replace
from scipy import ndimage as ndi
from rgbd import back_project,measure,components
from rims import rings
from sensing import localize as primary,flat_package
from clearance import plan_bowl
def extra(cam,items):
    # Depth components can still delimit a cup whose horizontal rim failed a circle fit.
    seen=[u.det() for u in items if u.depth>.025 and u.radius>.045]
    def near(center):
        return any(np.linalg.norm(center-v.xy)<.049 for v in seen)
    for p in components(cam,.765,max_h=.397):
        if not (.091<p.width<.123 and .09<p.length<.134 and p.cavity>.025 and p.height>.032):continue
        if not near(p.xy):seen.append(p)
    return seen
def residual(cam,items):
    # Split a tilted vessel from a touching, flat cup by removing fitted supports.
    p=back_project(cam);x,y,z=p.transpose(2,0,1)
    good=(np.isfinite(z)&(z>.774)&(z<.901)&(abs(x)<.46)&(abs(y)<.398)&~cam['robot'])
    for u in items:
        flat=u.radius+.002
        good &= ((x-u.center[0])**2+(y-u.center[1])**2>flat**2)|(z>u.top+.007)
    labels,count=ndi.label(good,np.ones((3,3)))
    for idx in np.flatnonzero(np.bincount(labels.ravel())>230):
        if not idx:continue
        valid=labels==idx
        pts=p[valid];colors=cam['color'][valid]
        rect=tuple(map(int,(*np.min(np.argwhere(valid),0),*np.max(np.argwhere(valid),0))))
        obj=measure(pts,colors,rect,.765)
        if obj and .073<obj.width<.128 and .088<obj.length<.137 and .04<obj.height<.117 and (obj.cavity>.023 or (.066<obj.height<.108 and .89<obj.width/obj.length<=1. and obj.width>.086)):
            yield obj
def localize(text,views):
    choice=primary(text,views)
    lang=text.strip(' .').casefold()
    if not ('between' in lang or 'next to' in lang):return choice
    cam=views['cam_head']
    rounds=rings(cam)
    candidates=extra(cam,rounds)
    dishes=[u.det() for u in rounds if u.depth<.022 and u.radius>.050]
    if not dishes:return choice
    if not candidates and 'next to' in lang:
        from support120 import split_vessels
        candidates=split_vessels(cam)
    goal=max(dishes,key=lambda v:v.width)
    if 'next to' in lang:
        if 'box' in lang:anchor=flat_package(cam,rounds)
        elif 'plate' in lang.partition(' and place')[0]:anchor=goal.xy
        else:return choice
        if anchor is not None and candidates:
            return min(candidates,key=lambda p:np.linalg.norm(p.xy-anchor)),goal,'adjacent'
        return choice
    if not ('ramekin' in lang and 'plate' in lang):return choice
    cups=[q.det() for q in rounds if .029<q.radius<.046 and .021<q.depth<.052]
    if not cups:return choice
    small=min(cups,key=lambda q:q.width)
    mid=(goal.xy+small.xy)*.5
    def cost(v):return np.linalg.norm(v.xy-mid)
    if choice and cost(choice[0])<.084:return choice
    tilted=list(residual(cam,rounds))
    if not tilted:return choice
    new=min(tilted,key=cost)
    if cost(new)>.111 or (choice and cost(new)+.023>=cost(choice[0])):return choice
    return new,goal,'volume'

def solve(r,text,views):
    from pyrualean import grasp_motion as skill
    from composed_b import Level
    r=Level(r)
    resolved=localize(text,views)
    if not resolved:return {'reason':'unresolved reference'}
    p,goal,rule=resolved
    plan=plan_bowl(p,goal)
    log=dict(reference=rule,source=p.pose(),target=goal.pose())
    if rule=='volume':
        high=p.pts[p.pts[:,2]>p.top-.007,:2]
        if len(high)>=15:
            direction=high.mean(axis=0)-p.xy
            plan['side_deg']=float(np.rint(np.degrees(np.arctan2(direction[1],direction[0]))/15.)*15.)
    yaw=plan['side_deg']
    u=np.array([np.cos(np.radians(yaw)),np.sin(np.radians(yaw))])
    contact=p.xy+.435*p.width*u
    radius=np.linalg.norm(contact+[0.,.45])
    if radius>.70:
        # Break a near-limit reach into an open-hand move and a short final segment.
        approach=contact-.036*(contact+[0.,.45])/radius
        value=r.move_to([*approach,p.top+.071],arm='right',pitch=90.,
                   yaw=float((yaw+90)%180-90),roll=0.,gripper=r.OPEN,path='auto')
        log['approach']=bool(value.reached)
        if value.truncated or value.blocked:return log
    held=skill.grasp(r,p.pose(),**plan)
    log['held']=held
    if held.get('holding'):
        log['put']=skill.place(r,goal.pose(),held,recover=True,lower_m=min(.013,goal.cavity))
    return log
