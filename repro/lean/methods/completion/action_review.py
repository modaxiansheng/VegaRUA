"""Bounded execution and completion checks for the public LIBERO interface."""
import io,hashlib
from types import MethodType
from math import dist,isfinite
from PIL import Image,ImageDraw
import numpy as np
class ReviewRequired(RuntimeError):
    pass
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
        z=round(pt[2],4)
        if z<pt[2]:z=round(z+.0001,4)
        pt=(round(pt[0],4),round(pt[1],4),z)
        if not (.039<dist(pt,a)<.221 and pt[2]>=a[2] and dist(pt,b)<dist(a,b)):return None
        return pt
    except (TypeError,ValueError,ArithmeticError):return None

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

def xyz(values):
    try:q=tuple(float(x)for x in values)
    except (KeyError,ValueError,OverflowError,TypeError):return
    if len(q)==3 and all(isfinite(x) and abs(x)<25 for x in q):return q
def number(v):
    try:x=float(v)
    except (ValueError,OverflowError,TypeError):return
    if isfinite(x):return x
def phrase(pt):return '['+', '.join(f'{a:.4f}'for a in pt)+']'
def split_hint(obj):
    check=obj._check_planar_move
    def reject(robot,target):
        try:return check(target)
        except ValueError as err:
            if not(str(err).startswith('planar move of ')and 'exceeds 0.3 m'in str(err)):raise
            robot._guard()
            try:q=robot.state()
            except (ValueError,RuntimeError,AttributeError,TypeError,IndexError,KeyError):q=None
            start=xyz(getattr(q,'eef_pos',None));end=xyz(target)
            if start is None or end is None:raise
            via=first_leg(start,end,True)
            if via is None:raise
            gap=number(getattr(q,'gripper_opening',None))
            s=' Current opening %.1f mm.'%(gap*1000)if gap is not None else ''
            raise ValueError(str(err)+' Refused before motion. From '+phrase(start)+
                ' an optional first point is '+phrase(via)+'. Check clearance before deciding.'+s+
                ' Explicitly choose gripper=robo.CLOSE when carrying. Default move_to opens. Recheck the measured pose after each step.')from None
    obj._check_planar_move=MethodType(reject,obj)
def insight(tool,r,args):
    if getattr(r,'terminated',False)or getattr(r,'truncated',False):return
    if tool in ('move_to','move_pose') and getattr(r,'reached',None)is False:
        nextpos=xyz(args.get('xyz'))
        now=xyz(getattr(r,'final_eef_pos',None))
        text='Target missed.'
        if nextpos is not None and now is not None:
            mm=[round(1000*(u-v))for u,v in zip(nextpos,now)]
            text+=' Actual '+phrase(now)+', target minus actual xyz in mm '+str(mm)+'.'
        text+=' Recheck the wrist view and approach clearance. Avoid repeating a stalled target.'
        if number(args.get('gripper'))==1:text+=' When carrying, keep gripper=robo.CLOSE on each move.'
        return text
    if tool in ('rotate_wrist','rotate_pitch') and getattr(r,'reached',None)is False:
        return 'Rotation missed. Read the current angle before continuing.'
    if tool=='pi0_doubled':
        return 'The contact skill ended. Its success flag reflects episode termination. Check the object or mechanism visually before another attempt.'
    if tool=='pi0_pick':
        gap=number(getattr(r,'final_gripper_opening',None));lift=number(getattr(r,'peak_lift_m',None))
        detail=(' Finger gap %.1f mm.'%(gap*1000)if gap is not None else '')+(' Peak lift %.1f mm.'%(lift*1000)if lift is not None else '')
        if gap is None or lift is None or gap<0 or lift<0:return 'Grasp evidence incomplete. Verify from the wrist.'+detail
        if gap<.01:return 'Fingers nearly together. A thin item may still be retained. Verify from the wrist before transport.'+detail
        if gap>.05:return 'Fingers apart. Check the wrist for a wide object or a missed approach. Verify item motion.'+detail
        if r.success:return 'Lift heuristic met. Verify identity and retention. When carrying, each move needs gripper=robo.CLOSE.'+detail
        return 'Possible contact without a confirmed lift. Check alignment before continuing.'+detail
def completion_check(review,toolkit):
    """Challenge one inconsistent success report. The native tool still determines success."""
    from pyrualean._backend import EpisodeFinished
    robot=toolkit.robo
    original=toolkit._finish
    review.recheck_request=None
    def check(obj,args):
        result=original(args)
        z=result.result
        # Do not manufacture a negative bit when a benchmark has no live feedback.
        if (z.get('status')!='success' or z.get('environment_terminated')is not False
                or not obj._live_success() or obj.turn_budget_exhausted
                or obj.max_turns is None or obj.max_turns-obj._cell_index<2
                or review.request<1):
            return result
        if review.recheck_request is not None and review.recheck_request!=review.request:
            return result
        try:robot._guard()
        except EpisodeFinished:return result
        repeated=review.recheck_request==review.request
        review.recheck_request=review.request
        obj.finish=None
        # Preserve the native evidence. No automatic invocation of a skill or a new trial.
        detail=('The environment still reports terminated=false. This success claim was not accepted. '
            'Compare the initial and current views. Recheck which object the instruction singled out, '
            'the exact destination, and any remaining subgoal. Similar objects may have moved. '
            'If placement looks right, verify the other candidate and whether the item was fully released. '
            'Decide the smallest safe correction from visual evidence. Do not repeat a stalled motion. '
            'You may finish with failure or stuck. This check adds no budget.')
        result.result={'error':detail,'ok':False,'environment_terminated':False,
                       'remaining_python_calls':obj.max_turns-obj._cell_index}
        if not repeated:
            try:picture=frames(robot,None,0)
            except (KeyError,IndexError,TypeError,AttributeError,RuntimeError,ValueError,OSError):picture=None
            if picture:
                result.images.append(picture)
                result.result['images']=['initial_left_current_right']
                result.result['views']='Left shows the initial image. Right shows the latest recorded image. Use original views for coordinates.'
            review.events.append(dict(event='finish_check',request=review.request,image=bool(picture),
                                      remaining=obj.max_turns-obj._cell_index))
        return result
    toolkit._finish=MethodType(check,toolkit)
class Review:
    def __init__(self,toolkit):
        self.pending=None;self.request=0;self.seen=set();self.last_image=-6;self.events=[]
        robot=toolkit.robo
        completion_check(self,toolkit)
        split_hint(robot)
        native=robot._stateful
        def guarded(obj,tool,kwargs,build):
            obj._guard()
            if self.recheck_request==self.request:
                raise ReviewRequired('Check the finish feedback before deciding another motion.')
            if self.pending is not None:
                self.pending['blocked']+=1
                if self.pending['blocked']==1:self.events.append(dict(event='held',request=self.request,tool=tool))
                raise ReviewRequired('Read motion feedback. Choose further movement in a new reply.')
            result=native(tool,kwargs,build)
            text=insight(tool,result,kwargs)
            if not text:return result
            self.pending=dict(tool=tool,note=text,shown=False,blocked=0)
            return result
        robot._stateful=MethodType(guarded,robot)
        inner=toolkit.execute_tool
        def report(name,payload):
            x=inner(name,payload)
            p=self.pending
            if name!='python'or p is None:return x
            added=False
            if not p['shown']:
                if not x.images and len(self.seen)<4 and self.request-self.last_image>=6:
                    try:
                        current=robot.state().step
                        rendered=frames(robot,None,current-1)if type(current)is int and current>0 else None
                    except (KeyError,IndexError,TypeError,AttributeError,RuntimeError,ValueError,OSError):rendered=None
                    k=hashlib.sha256(rendered).digest()if rendered else None
                    if k and k not in self.seen:
                        self.seen.add(k);self.last_image=self.request
                        x.images.append(rendered);added=True
                self.events.append(dict(event='review',request=self.request,tool=p['tool'],image=added))
            note=p['note']+' Remaining moves held until the next reply.'
            if added:note+=' Panel compares recorded views. Use the original image for pixel coordinates.'
            x.result=dict(x.result,execution_review=note,motions_withheld=p['blocked'])
            p['shown']=True
            return x
        toolkit.execute_tool=report
    def new_request(self):
        if self.pending is not None and not self.pending['shown']:raise RuntimeError('feedback missing')
        self.pending=None;self.request+=1
