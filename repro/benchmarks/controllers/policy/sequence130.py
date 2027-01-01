# Derived for the independent follow-up in build130.py.
# Derived for the independent follow-up in build125.py.
# Derived from a verified development controller by build120.py.
"""Public depth support estimation and guarded compound actions for storage and kitchenware."""
from dataclasses import replace
import numpy as np
from rgbd import components
from rims import rings
from utensils import TABLE,mug,storage,kettle,open_tray,control
from furniture import support
from composed_b import Level,as_target
from clearance import plan_bowl
from pyrualean import grasp_motion as skill, turn_motion

def transfer(r,p,target,*,wall=False,angle=None,lower=0.,twist=None,lift=.127,carry=None):
    plan=plan_bowl(p,as_target(p,target)) if wall else dict(rim=False,contact=True)
    if wall and angle is not None:plan['side_deg']=angle
    plan['lift']=lift
    grasp=skill.grasp(r,p.pose(),**plan)
    result=dict(grasp=grasp)
    if grasp.get('holding'):
        result['place']=skill.place(r,target,grasp,lower_m=lower,recover=True,yaw=twist,carry_z=carry)
    return result

def settle(r):
    # After a turn or side grasp, set up an empty hand above the workstation.
    return r.move_to([0.,.115,TABLE+.235],arm='right',gripper=r.OPEN,pitch=90.,roll=0.,yaw=0.,path='auto')

def push_shut(r,ap):
    n=np.array(ap['outward'])
    u=np.array(ap['handle'][:2])
    yaw=float(np.degrees(np.arctan2(n[0],-n[1])))
    z=ap['handle'][2]
    stages=[]
    # Keep the jaws closed. The hand presses against the pull, never clips through it.
    for offset,high in [(.047,.095),(.042,0.),(-ap['stroke']+.006,0.),(.05,.024)]:
        pt=u+offset*n
        a=r.move_to([*pt,z+high],arm='right',pitch=56.,yaw=yaw,roll=0.,gripper=r.CLOSE,
                    path='auto' if not stages else 'line')
        # Reach the empty space above the pull before lowering a tilted
        # wrist. Do not push until the approach pose has actually been reached.
        if not stages and not a.reached and not a.truncated:
            clear=r.move_to([*pt,z+.192],arm='right',pitch=90.,yaw=0.,roll=0.,gripper=r.CLOSE,path='auto')
            if clear.reached and not clear.truncated:
                a=r.move_to([*pt,z+high],arm='right',pitch=56.,yaw=yaw,roll=0.,gripper=r.CLOSE,path='auto')
        stages.append(bool(a.reached))
        if not a.reached or a.truncated:break
    return stages

def draw(r,pcs,cam):
    candidates=[o for p in pcs if p.width>.14 and p.height>.14 and (o:=open_tray(p)) is not None]
    cups=[k.det() for k in rings(cam) if k.depth>.025]
    if not candidates:
        from support120 import visible_drawer
        candidates=visible_drawer(cam,cups)
    if not candidates or len(cups)!=1:return dict(reason='unresolved drawer or bowl')
    ap=candidates[0]
    outward=ap['outward']
    side=float(np.degrees(np.arctan2(outward[1],outward[0])))
    # Enter from the short side to keep the open jaws away from the adjacent stand.
    ans=transfer(r,cups[0],ap['target'],wall=True,angle=side-75.,lower=ap['lower'],lift=.13)
    if ans.get('place',{}).get('released') and not r.state().truncated:
        ans['close']=push_shut(r,ap)
    return ans

def organize(r,pcs):
    boxes=[o for p in pcs if (o:=storage(p)) is not None]
    books=[p for p in pcs if .018<p.width<.055 and .075<p.length<.175 and p.height>.095 and p.width<.4*p.length]
    if not boxes or not books:return dict(reason='unresolved organizer or book')
    caddy=boxes[0]
    # Pinch the upper spine so the pads have room to open above the dividers.
    book=max(books,key=lambda p:p.height)
    upper=replace(book,bottom=float(book.top-.041))
    grasp=skill.grasp(r,upper.pose(),rim=False,contact=True,lift=.175)
    result=dict(grasp=grasp)
    if grasp.get('holding'):
        held=dict(grasp,height=float(grasp['height']+upper.bottom-book.bottom))
        dst=dict(caddy['target'])
        mid=list(dst['center_xyz'])
        from placement130 import Spine,incline
        tilt,shift=incline(book,dst,held)
        result.update(tilt=tilt,shift=shift)
        mid[0]-=shift
        dst['center_xyz']=mid
        result['place']=skill.place(Spine(r,tilt),dst,held,recover=True,
                    lower_m=caddy['lower']+.015,yaw=-90.)
    return result

def cap_transfer(r,item,target,stove):
    # The cap can be pinched without enclosing the hot vessel. Measure the cap at
    # the highest level, then express the load's bottom relative to the grasp.
    points=item.pts
    top=float(np.quantile(points[:,2],.998))
    high=points[points[:,2]>top-.008,:2]
    widths=np.quantile(high,[.01,.99],axis=0)
    center=.5*(widths[0]+widths[1])
    span=float(np.max(widths[1]-widths[0]))
    body_radius=np.linalg.norm(points[:,:2]-center,axis=1)
    shoulder=points[(body_radius>.013)&(body_radius<.046),2]
    if len(shoulder)<30:return dict(reason='no shoulder')
    gap=top-float(np.quantile(shoulder,.993))
    if not .012<gap<.040 or not .007<span<.030:return dict(reason='no usable cap',gap=gap)
    aim=support(center,top,span,span,yaw=0.,height=gap)
    grasp=skill.grasp(r,aim,rim=False,lift=.11,contact=True)
    result=dict(grasp=grasp,gap=gap)
    if not grasp.get('holding'):return result
    carried=dict(grasp,height=float(grasp['height']+top-item.bottom-gap))
    result['place']=skill.place(r,support(target,stove.top,stove.width,stove.length),carried,recover=True)
    return result

def burner(p):
    # Fit the dominant horizontal metal base. A pan has no large flat square support.
    if p.width<.13 or p.height>.12:return
    z=p.pts[:,2]
    modes=np.rint((z-TABLE)*1000).astype(int)
    mode=int(np.argmax(np.bincount(modes)))
    slab=(np.abs(modes-mode)<=1)&(p.rgb.mean(axis=1)>86)
    if slab.sum()<.26*p.n:return
    lo,hi=np.quantile(p.pts[slab,:2],[.003,.997],axis=0)
    if np.min(hi-lo)<.125 or np.max(hi-lo)>1.23*np.min(hi-lo):return
    within=(p.pts[:,:2]>=lo)&(p.pts[:,:2]<=hi)
    top=float(np.quantile(z[within.all(axis=1)],.982))
    mid=(hi+lo)*.5
    return replace(p,x=float(mid[0]),y=float(mid[1]),width=float(min(hi-lo)),length=float(max(hi-lo)),top=top)

def dial(p):
    if not .042<p.height<.10 or p.width<.043:return
    high=p.pts[p.pts[:,2]>p.top-.023]
    if len(high)<30 or np.ptp(high[:,:2],axis=0).max()>.116:return
    return control(p)

def boil(r,pcs,both,switch):
    kettles=[k for p in pcs if (k:=kettle(p)) is not None]
    stoves=[v for p in pcs if (v:=burner(p)) is not None]
    if len(kettles)!=(2 if both else 1) or len(stoves)!=1:return dict(reason='unresolved vessels')
    stove=stoves[0]
    result=dict(moves=[])
    if switch:
        controls=[v for p in pcs if (v:=dial(p))]
        if len(controls)!=1:return dict(reason='unresolved control')
        result['turn']=turn_motion.turn(r,controls[0],60.)
        if r.state().truncated:return result
        settle(r)
    positions=[stove.xy] if not both else [stove.xy+[0.,sign*stove.width*.24] for sign in (1,-1)]
    for target in positions:
        item=min(kettles,key=lambda p:np.linalg.norm(p.xy-target))
        kettles=[p for p in kettles if p is not item]
        z=cap_transfer(r,item,target,stove)
        result['moves'].append(z)
        if r.state().truncated or not z.get('place',{}).get('released'):break
    return result

def serve(r,pcs,cam,text):
    mugs=dict(t for p in pcs if (t:=mug(p)))
    plates=sorted([r.det() for r in rings(cam) if r.depth<.022],key=lambda p:-p.x)
    pair='left plate' in text and 'right plate' in text
    if not plates or len(plates)!=(2 if pair else 1):return dict(reason='unclear plates')
    done=[]
    plate=plates[0]
    if 'pudding' in text:
        packages=[p for p in pcs if .021<p.width<.068 and p.length<.152 and .020<p.height<.07]
        if len(packages)!=1:return dict(moves=done,reason='unresolved package')
        p=packages[0]
        at=plate.xy-[(p.width+plate.width)*.5+.037,0.]
        # Keep the small package alongside the accessible front half of the plate.
        radial=plate.xy
        at[1]+=np.clip((np.linalg.norm(radial)-.16)*.35,0.,p.length*.20)
        done.append(transfer(r,p,support(at,TABLE+.001,p.width,p.length),lift=.10))
        if r.state().truncated or not done[-1].get('place',{}).get('released'):return dict(moves=done)
    for name,plate in zip(('white','yellow') if pair else ('white',),plates):
        if name not in mugs:return dict(moves=done,reason='unresolved colour')
        source=mugs[name]
        z=transfer(r,source,plate.pose(),wall=True,angle=-45. if name=='yellow' else None,lower=.011,lift=.12)
        done.append(z)
        if r.state().truncated or not z.get('place',{}).get('released'):return dict(moves=done)
    return dict(moves=done)

def execute(r,language,views):
    text=language.casefold()
    r=Level(r)
    cam=views['cam_head']
    pcs=components(cam,TABLE,max_h=.43)
    if 'moka' in text and 'stove' in text:return boil(r,pcs,'both' in text,'turn' in text)
    if 'drawer' in text and 'close' in text:return draw(r,pcs,cam)
    if 'mug' in text and 'plate' in text:return serve(r,pcs,cam,text)
    if 'book' in text and 'caddy' in text:return organize(r,pcs)
    return dict(reason='unsupported request')
