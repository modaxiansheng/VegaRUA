# Development only. Standalone copy constructed by version2.py.
"""Side-pinch transfer and hinged door closure from observed surfaces."""
import numpy as np
from utensils import TABLE,mug
from rgbd import components
from composed_b import Level

def opening(p):
    # Cabinet facing to the right in the calibrated robot frame. Estimate the visible
    # roof edge, open door length, compartment floor and lateral jambs independently.
    roof=p.pts[np.abs(p.pts[:,2]-p.top)<.004,:2]
    if not len(roof)>1500 or np.min(np.ptp(roof,axis=0))<.25:return
    y0,y1=np.quantile(roof[:,1],[.015,.99])
    segment=roof[(roof[:,1]>y0+.25*(y1-y0)) & (roof[:,1]<y0+.65*(y1-y0))]
    lip=float(np.quantile(segment[:,0],.996))
    door=roof[roof[:,0]>lip+.035]
    if len(door)<150 or np.ptp(door[:,1])>.20:return
    outer=np.quantile(door[:,0],.998)
    end=door[door[:,0]>outer-.039]
    if len(end)<20:return
    hinge=np.quantile(door[door[:,0]<lip+.097,1],.55)
    low=p.pts[(p.pts[:,0]<lip-.012)&(p.pts[:,1]>hinge+.03)&(p.pts[:,1]<y1-.12)&(p.pts[:,2]<p.top-.072)]
    if len(low)<65:return
    floor=float(np.quantile(low[:,2],.5))
    if not TABLE+.018<floor<TABLE+.082:return
    width=float(outer-lip)
    if not .155<width<.33:return
    return dict(lip=lip,span=width,hinge=float(hinge),end_y=float(np.median(end[:,1])),floor=floor,
        center_y=float(.5*(hinge+min(hinge+width,y1-.054))),top=float(p.top))

def grasp_point(cup):
    part=cup.pts[cup.pts[:,0]>cup.x+cup.width*.60]
    if len(part)<40:return
    offset=np.quantile(part[:,0],.982)
    outside=part[part[:,0]>offset-.006]
    if len(outside)<22:return
    lo,hi=np.quantile(outside,[.025,.975],axis=0)
    if hi[2]-lo[2]<.022:return
    return [float(offset-.008),float((lo[1]+hi[1])*.5),float((lo[2]+hi[2])*.5)]

def execute(r,language,views):
    r=Level(r)
    text=language.lower()
    if 'microwave' not in text:return dict(reason='unknown destination')
    pieces=components(views['cam_head'],TABLE,max_h=.45)
    cups=dict(q for p in pieces if (q:=mug(p)))
    # An open door can make the appliance wider than a movable item.
    # Detect its roof in the complete workspace, independently of small components.
    from types import SimpleNamespace
    from rgbd import back_project
    cam=views['cam_head']
    xyz=back_project(cam)
    x,y,z=xyz.transpose(2,0,1)
    valid=(np.abs(x)<.475)&(y>-.395)&(y<.43)&(z>TABLE+.006)&(z<TABLE+.45)
    cloud=xyz[valid&~cam['robot']]
    if len(cloud)<1500:return dict(reason='no roof')
    cavity=opening(SimpleNamespace(pts=cloud,top=np.quantile(cloud[:,2],.988)))
    source=cups.get('yellow' if 'yellow' in text else 'white')
    if not cavity or source is None:return dict(reason='uncertain target')
    handle=grasp_point(source)
    sign=1.
    if not handle:
        from dataclasses import replace
        mirror=source.pts.copy()
        mirror[:,0]=2.*source.x-mirror[:,0]
        other=grasp_point(replace(source,pts=mirror))
        if not other:return dict(reason='unseen handle')
        handle=[2.*source.x-other[0],*other[1:]]
        sign=-1.
    x,y,z=handle
    depth=abs(x-source.x)
    outlet=cavity['lip']
    # Avoid the lip at the hinged side even when the door is open beyond 90 degrees.
    y2=cavity['center_y']+np.clip((cavity['hinge']-cavity['end_y'])*.40,0.,.026)
    payload=cavity['floor']+(z-source.bottom)
    top=payload+.012
    place=outlet-.104+depth
    state=dict(cavity=cavity,handle=handle,placed=False,axis=sign)
    def go(name,point,grip,*,pitch=25.,yaw=90.,path='line'):
        state['stage']=name
        if name in ('approach','front','contact','lift'):
            yaw*=sign
            point=[x+sign*(point[0]-x),*point[1:]]
        out=r.move_to(point,arm='right',pitch=pitch,yaw=yaw,roll=0.,gripper=grip,path=path)
        return out.reached and not out.truncated
    if not go('approach',[x+.024,y,z+.113],r.OPEN,path='auto'):return state
    if not go('front',[x+.031,y,z+.014],r.OPEN):
        hand=r.state()
        if hand.truncated or np.linalg.norm(np.asarray(hand.arm('right').tcp_pos)-[x+.031,y,z+.014])>.016:return state
    if not go('contact',[x,y,z],r.OPEN):
        hand=r.state()
        pt=np.array(hand.arm('right').tcp_pos)
        # Check both the handle width and height before accepting early contact.
        if hand.truncated or np.linalg.norm(pt[:2]-[x,y])>.009 or not z-.004<=pt[2]<=z+.013:
            return state
        state['early_contact']=pt.tolist()
        rise=float(np.clip(pt[2]-z-.002,0.,.009))
        payload+=rise
        top+=rise
    grip=r.set_gripper('right',r.CLOSE)
    state.update(closed=grip.holding,width=grip.width_m)
    if not grip.holding or grip.truncated:return state
    if not go('lift',[x,y,top],r.CLOSE):return state
    if sign<0.:
        # Move clear of the table before carrying a handle facing the other way.
        if not go('lift',[x,y,top+.115],r.CLOSE):return state
        if not go('reorient',[x,y,top+.115],r.CLOSE,path='auto'):return state
    if not go('clear',[outlet+.17,max(y2,cavity['end_y']+.145),top],r.CLOSE):return state
    if not go('feed',[outlet+.089,max(y2,cavity['end_y']+.126),top],r.CLOSE):return state
    if not go('insert',[place,y2,top],r.CLOSE):
        # If the outer wrist brushes the roof, continue a shorter insertion only
        # when the measured TCP is already far enough inside for the whole handle.
        h=r.state()
        pt=np.asarray(h.arm('right').tcp_pos)
        if h.truncated or pt[0]>outlet-.011 or np.linalg.norm(pt-[place,y2,top])>.022:return state
        place=float(pt[0])
        y2=float(pt[1])
        state['shortened']=True
    if not go('lower',[place,y2,payload+.002],r.CLOSE):
        hand=r.state()
        end=np.array(hand.arm('right').tcp_pos)
        # At a visible support the mug can touch down before the wrist reaches
        # the prediction. Only release when inside and still over the support.
        if hand.truncated or end[0]>outlet-.010 or np.linalg.norm(end-[place,y2,payload])>.020:return state
        state['contact']=end.tolist()
    opened=r.set_gripper('right',r.OPEN)
    state['placed']=bool(opened.opening>.80)
    if opened.truncated or not state['placed']:return state
    if not go('withdraw',[outlet+.14,y2,payload+.014],r.OPEN):return state
    if 'close' not in text:return state
    if not go('over',[0.,y2,cavity['top']+.075],r.OPEN,pitch=90.,yaw=0.,path='auto'):return state
    hinge=np.array([outlet+.012,cavity['hinge']])
    alpha=np.arctan2(cavity['end_y']-hinge[1],cavity['span'])
    radius=.76*cavity['span']
    # A wide open door limits wrist clearance near the hinge.
    z_push=cavity['top']-(.032 if alpha<-.15 else .067)
    lead=.56 if alpha<-.15 else .39
    for i,theta in enumerate(np.linspace(alpha-lead,np.pi/2-.07,11)):
        radial=np.array([np.cos(theta),np.sin(theta)])
        point=hinge+radius*radial
        if not i and not go('above door',[*point,cavity['top']+.063],r.CLOSE,pitch=90.,yaw=0.):break
        if not go('arc'+str(i),[*point,z_push],r.CLOSE,pitch=90.,yaw=0.):break
    return state
