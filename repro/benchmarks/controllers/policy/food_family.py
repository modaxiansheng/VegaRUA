"""Measure a requested term against the strongest non-synonym associated with each crop."""
import json,os,sys
from pathlib import Path
from dataclasses import replace
from scipy.optimize import linear_sum_assignment
import numpy as np
from clearance import job_yaw
from frozen_food import visible
from rgbd import components,observe,back_project

def tune(item,views):
    cam=views['cam_head']
    if item.length<=1.12*item.width and item.height>.06:
        # For a nearly circular can, the footprint axis itself carries little information.
        seed=replace(item,yaw=0.) if item.cavity>.003 else item
        return replace(seed,yaw=job_yaw(seed,cam))
    if item.height>.060 or item.length<.058:return item
    # On long, flat packages choose an interior pitch point with open ends.
    a=np.deg2rad(item.yaw)
    along=np.array([-np.sin(a),np.cos(a)])
    pts=back_project(cam)
    tall=pts[(pts[:,:,2]>item.top+.008)&~cam['robot'],:2]
    if len(tall)<8:return item
    offsets=(-.22*item.length,0.,.22*item.length)
    score=[]
    for offset in offsets:
        xy=item.xy+along*offset
        margin=np.linalg.norm(tall-xy,axis=1)
        score.append(min(.130,np.partition(margin,7)[7])-.30*abs(offset))
    xy=item.xy+along*offsets[np.argmax(score)]
    return replace(item,x=float(xy[0]),y=float(xy[1]))

def run(r,language,views,tag):
    from pyrualean import grasp_motion as skill
    from composed_b import Level
    r=Level(r)
    from frozen_food import current_menu
    saved=current_menu.get()[visible(language,views)]
    pieces=components(views['cam_head'],.765)
    assert [x.short() for x in pieces]==saved['candidates']
    *ids,goal=saved['order']
    dest=pieces[goal]
    log=[]
    for order,i in enumerate(ids):
        u=tune(pieces[i],views)
        tr=np.deg2rad(dest.yaw)
        dx,dy=(1-2*order)*(.0 if len(ids)==1 else min(.030,.20*dest.length))*np.array([-np.sin(tr),np.cos(tr)])
        target=replace(dest,x=float(dest.x+dx),y=float(dest.y+dy))
        phase=dict(src=u.pose(),dst=target.pose())
        log.append(phase)
        # Arrive above neighbouring packages with an open hand.
        enter=r.move_to([u.x,u.y,max(u.top+.07,dest.top+.075)],arm='right',gripper=r.OPEN,
                           yaw=u.yaw,pitch=90.,roll=0.,path='auto')
        phase['waypoint']=bool(enter.reached)
        if r.state().truncated:break
        held=skill.grasp(r,u.pose(),contact=True,lift=.117)
        phase['held']=held
        if not held.get('holding'):break
        phase['placed']=skill.place(r,target.pose(),held,recover=True,carry_z=dest.top+held['height']+.072,
                     lower_m=max(.013,min(.078,dest.height-u.height-.016)))
        if not phase['placed']['released'] or r.state().truncated:break
    return dict(moves=log)
