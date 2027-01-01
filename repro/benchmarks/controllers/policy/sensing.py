"""Additional reference-object checks and reach-aware bowl transfer from observed geometry."""
import re
from dataclasses import replace
import numpy as np
from scipy import ndimage as ndi
from relations import grounding
from rgbd import components,back_project
from rims import rings
from clearance import plan_bowl

def flat_package(cam,rounds):
    # Mask away complete circular objects before testing for a neighbouring
    # planar package, even if it is touching the bowl's side.
    xyz=back_project(cam)
    z=xyz[:,:,2]
    keep=np.isfinite(z)&(z>.776)&(z<.817)&(~cam['robot'])
    keep&=(np.abs(xyz[:,:,0])<.445)&(np.abs(xyz[:,:,1])<.401)
    for item in rounds:
        keep &= (np.linalg.norm(xyz[:,:,:2]-item.center,axis=-1)>item.radius+.002)
    patches,count=ndi.label(keep,np.ones((3,3)))
    options=[]
    for i in np.flatnonzero(np.bincount(patches.ravel())>128):
        if not i:continue
        points=xyz[patches==i]
        lo,hi=np.quantile(points,[.01,.99],axis=0)
        if not (.022<min((hi-lo)[:2]) and max((hi-lo)[:2])<.149):continue
        level=float(np.quantile(points[:,2],.84))
        top=np.abs(points[:,2]-level)<.001
        if top.sum()<180 or top.mean()<.29:continue
        loc=points[top,:2]
        var=np.linalg.eigvalsh(np.cov(loc.T))
        score=top.sum()*min(1.,np.sqrt(var.min())/.011)*top.mean()
        options.append((float(score),np.median(loc,axis=0)))
    return max(options,key=lambda v:v[0])[1] if options else None

def localize(text,views):
    text=text.lower()
    direct=grounding(text,views)
    cam=views['cam_head']
    if 'next to' in text and 'box' in text:
        rs=rings(cam)
        box=flat_package(cam,rs)
        options=[v for v in rs if v.radius>.045 and v.depth>.025]
        if box is not None and options and direct is not None:
            which=min(options,key=lambda v:np.linalg.norm(v.center-box))
            return which.det(),direct[1].det(),'adjacent'
    if direct is not None:return direct[0].det(),direct[1].det(),'relation'
    if not ('between' in text and 'ramekin' in text and 'plate' in text):return
    # A tilted container has no flat circular rim. Measure a concave, nearly
    # round volume between the dish and the shorter cup in the same view.
    pcs=components(cam,.765,max_h=.398)
    dishes=[k.det() for k in rings(cam) if k.depth<.022]
    vessels=[p for p in pcs if .085<p.width<.14 and p.length<.15 and p.cavity>.026]
    cups=[p for p in pcs if .044<p.width<.104 and p.length<.105 and .02<p.height<.086
          and np.abs(p.rgb.astype(float)[:,0]-p.rgb.astype(float)[:,2]).mean()<22
          and np.median(p.rgb)>80]
    if not (dishes and vessels and cups):return
    plate=max(dishes,key=lambda p:p.width)
    cup=min(cups,key=lambda p:p.width)
    def between(v):
        return np.linalg.norm(v.xy-.5*(plate.xy+cup.xy))
    ans=min(vessels,key=between)
    return ans,plate,'volume'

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
