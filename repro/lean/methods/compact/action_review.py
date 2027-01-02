"""Compact physical feedback for the public PyRUA-Lean RoboCasa interface."""
import hashlib,io
from math import ceil
from PIL import Image,ImageDraw
import numpy as np
class ReviewRequired(RuntimeError):
    pass
from math import dist,isfinite
from types import MethodType
def first_leg(start,goal,planar=False):
    """One proposal, no contact inference. Never descend or perform a motion."""
    try:
        a,b=tuple(map(float,start)),tuple(map(float,goal))
        if len(a)!=3 or len(b)!=3 or not all(isfinite(u)and abs(u)<=25. for u in a+b):return None
        dx,dy,dz=(v-u for u,v in zip(a,b))
        xy=dist(a[:2],b[:2])
        if (xy if planar else dist(a,b))<=.300001:return None
        if dz>.04:
            pt=(a[0],a[1],a[2]+min(dz,.22))
        elif xy>=.06:
            ratio=min(.22/xy,1.)
            pt=(a[0]+ratio*dx,a[1]+ratio*dy,a[2])
        else:return None
        pt=(round(pt[0],4),round(pt[1],4),ceil(pt[2]*10000)/10000)
        if not (.039<dist(pt,a)<.221 and pt[2]>=a[2] and dist(pt,b)<dist(a,b)):return None
        return pt
    except (TypeError,ValueError,ArithmeticError):return None

def travel_feedback(robot):
    # Only a native length rejection is annotated. Run the original check first.
    planar=hasattr(robot,'_check_planar_move')
    name='_check_planar_move'if planar else '_check_reach'
    original=getattr(robot,name,None)
    if not callable(original):return
    def advise(obj,target):
        try:return original(target)
        except ValueError as err:
            message=str(err)
            if not (message.startswith(('planar move of ','a move of ')) and 'exceeds 0.3 m' in message):raise
            try:
                # Same public end-effector coordinates just read by the native guard.
                current=obj.state().eef_pos
                point=first_leg(current,target[:3],planar)
            except (ValueError,TypeError,IndexError,KeyError,RuntimeError,AttributeError):point=None
            if point is None:raise
            note=' This call was refused. Only if the path is clear, one possible first waypoint is robo.move_to('+str(list(point))+'). Check reached and re-read pose before continuing. No collision check.'
            raise ValueError(message+note) from None
    setattr(robot,name,MethodType(advise,robot))

def sample(robo):
    try:
        x=robo.state()
        vals=tuple(float(v)for v in (*x.eef_pos,*x.base_pos,x.gripper_opening))
        if len(vals)==7 and all(isfinite(v)for v in vals):return x.step,vals
    except (AttributeError,IndexError,ValueError,KeyError,TypeError,RuntimeError):pass
    return None
def measure(before,after):
    if before is None or after is None:return None
    a,b=before[1],after[1]
    return tuple(round(1000*x)for x in (dist(a[:3],b[:3]),dist(a[3:6],b[3:6]),b[6]-a[6]))
def guidance(tool,value,delta,streak):
    if getattr(value,'terminated',False)or getattr(value,'truncated',False):return None
    if tool in ('rldx_skill','rldx_arm'):
        hold=bool(getattr(value,'grasped',False)or getattr(value,'held_apart',False))
        if hold:return 'Possible hold. Check wrist and destination before moving or releasing.',True
        if getattr(value,'grasp_detected',False):return 'Earlier contact. Verify placement or drop at the current pose.',True
        status=getattr(value,'status','')
        if status=='cap':
            if delta is not None and delta[0]<10 and delta[1]<20 and abs(delta[2])<3:
                return 'Cap with little net change. Recheck reach and reposition before repeating.',True
            if streak>2:return 'Repeated caps. Inspect the next unmet step and change approach if stalled.',False
            return 'Chunk cap. Continue the same skill without reset if still progressing.',False
        if status=='settled':return 'Skill settled. Verify contact and change approach if needed.',True
        return 'Skill ended. Verify the next precondition.',False
    if getattr(value,'stuck',False) or getattr(value,'blocked',False):
        return 'Obstructed. Back off and inspect a clear approach.',True
    if getattr(value,'reached',None)is False:
        return 'Target missed. Check the measured pose and re-localize before the next motion.',True
    if getattr(value,'ok',None)is False or getattr(value,'planned',None)is False:
        return 'Motion incomplete. Check approach, reach and contact.',True
    if tool=='set_gripper' and getattr(value,'gripper',0)>0 and getattr(value,'gripper_opening',1)<.003:
        return 'Fingers nearly closed. Check wrist contact before lifting.',True
    return None
def frames(robo,arm,before):
    cameras=list(robo.CAMERAS);main=cameras[0]
    if main=='navview'and 'agentview'in cameras:main='agentview'
    views=[main]+[c for c in cameras if 'wrist' in c and (not arm or arm in c or c=='wrist')]
    views=views[:3]
    assert views
    # Fit the two public recordings without stretching. Keep original pixels available through robo.image.
    w,h=308,211
    board=Image.new('RGB',(2*w,len(views)*h),(245,245,245))
    draw=ImageDraw.Draw(board)
    loaded=[0,0]
    for i,cam in enumerate(views):
        for col,step in enumerate((before,-1)):
            x=col*w;y=i*h
            draw.text((x+6,y+2),('before' if not col else 'after')+'   '+cam,fill=(0,0,0))
            if step is None:continue
            try:rgb=np.asarray(robo.image(cam,step=step))
            except (ValueError,FileNotFoundError,KeyError,RuntimeError,IndexError):continue
            if rgb.ndim!=3 or rgb.shape[2]!=3 or rgb.dtype!=np.uint8:continue
            frame=Image.fromarray(rgb)
            frame.thumbnail((w-8,h-24),Image.Resampling.BILINEAR)
            board.paste(frame,(x+(w-frame.width)//2,y+19+(h-22-frame.height)//2))
            loaded[col]+=1
    if not loaded[1]:return None
    buf=io.BytesIO();board.save(buf,format='PNG')
    return buf.getvalue()
class Review:
    def __init__(self,toolkit):
        self.request=0;self.events=[];self.pending=None
        self.previous=None;self.streak=0;self.seen=set();self.last_panel=-8
        robo=toolkit.robo;native=robo._stateful
        travel_feedback(robo)
        def guarded(obj,tool,kwargs,build):
            if self.pending is not None:
                self.events.append(dict(event='held',request=self.request,tool=tool))
                self.pending['blocked']+=1
                raise ReviewRequired('Review the last motion. Move again in the next reply.')
            before=sample(robo)
            result=native(tool,kwargs,build)
            sig=(tool,getattr(result,'status',None))
            self.streak=self.streak+1 if self.previous==sig else 1
            self.previous=sig
            if getattr(result,'terminated',False)or getattr(result,'truncated',False):return result
            delta=measure(before,sample(robo))
            info=guidance(tool,result,delta,self.streak)
            if info is None:return result
            note,important=info
            if delta is not None:
                note+=f' Net mm: hand {delta[0]}, base {delta[1]}, opening {delta[2]:+}.'
            self.pending=dict(tool=tool,note=note,important=important,before=None if before is None else before[0],blocked=0,shown=False)
            return result
        robo._stateful=MethodType(guarded,robo)
        execute=toolkit.execute_tool
        def feedback(name,arguments):
            item=execute(name,arguments)
            p=self.pending
            if name!='python' or p is None:return item
            add=False
            if not p['shown']:
                if p['important'] and p['before'] is not None and not item.images and len(self.seen)<4 and self.request-self.last_panel>=6:
                    img=frames(robo,None,p['before'])
                    if img is not None:
                        digest=hashlib.sha256(img).digest()
                        if digest not in self.seen:
                            self.seen.add(digest);self.last_panel=self.request
                            item.images.append(img);add=True
                note=p['note']+' Move next reply.'
                self.events.append(dict(event='review',request=self.request,tool=p['tool'],reason=p['note'],image=add))
                p['shown']=True
            else:note='Motion paused until next reply.'
            item.result={'execution_review':note,'motions_withheld':p['blocked'],**item.result}
            return item
        toolkit.execute_tool=feedback
    def new_request(self):
        if self.pending is not None:
            if not self.pending['shown']:raise RuntimeError('missing motion feedback')
            self.pending=None
        self.request+=1
