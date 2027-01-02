"""Stop an unsafe command chain at observed execution feedback.

Use only public task-space observations, the original primitive's typed return
and the normal tool reply. Never inspect an evaluator or issue a recovery move.
"""
import io
from types import MethodType
from PIL import Image,ImageDraw
import numpy as np
SKILLS=frozenset(('pi0_pick','pi0_doubled','lingbot_act','rldx_skill','rldx_arm'))
class ReviewRequired(RuntimeError):
    pass
def reason(tool,result):
    if any(bool(getattr(result,k,False))for k in ('terminated','truncated')):return None
    if getattr(result,'planned',None) is False:return 'No motion plan was found.'
    if getattr(result,'blocked',False) or getattr(result,'stuck',False):return 'The commanded path was obstructed.'
    if getattr(result,'reached',None) is False:return 'The requested pose was not reached.'
    if getattr(result,'ok',None) is False:return 'The grasp routine did not complete.'
    if getattr(result,'success',None) is False:return 'The skill did not confirm its requested outcome.'
    if getattr(result,'commanded',None)=='closed' and getattr(result,'holding',None)is False:
        return 'The gripper closed without evidence of a held object.'
    if tool in SKILLS:return 'A policy segment ended. Its end alone does not confirm the next precondition.'
    return None
def detail(v):
    parts=[]
    for k in ['arm','stage','dist_to_target_m','final_dist_m','final_err','max_joint_error_rad','opening',
              'width_m','gripper_opening','final_gripper_opening','steps_used','chunks_used','peak_lift_m',
              'grasp_detected','held_apart','stop_reason','status','actions_used','steps_applied']:
        x=getattr(v,k,None)
        if type(x) in (str,int,float,bool):
            parts.append(k+'='+(str(round(x,4)) if isinstance(x,float) else str(x)[:70]))
    return ', '.join(parts)[:300]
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
        self.events=[];self.request=0;self.pending=None
        self.toolkit=toolkit
        robo=toolkit.robo
        native=robo._stateful
        def guarded(obj,tool,kwargs,build):
            if self.pending is not None:
                self.events.append({'event':'held','request':self.request,'tool':tool})
                self.pending['blocked']+=1
                raise ReviewRequired('Motion withheld until the next model reply. Read the execution feedback first.')
            try:before=robo.state().step
            except (KeyError,RuntimeError,ValueError,IndexError):before=None
            result=native(tool,kwargs,build)
            why=reason(tool,result)
            if why is not None:
                arm=getattr(result,'arm',None)
                img=frames(robo,arm if arm in ('left','right') else None,before)
                self.pending=dict(tool=tool,why=why,detail=detail(result),image=img,shown=False,blocked=0)
                self.events.append(dict(event='review',request=self.request,tool=tool,reason=why,image=img is not None))
            return result
        robo._stateful=MethodType(guarded,robo)
        execute=toolkit.execute_tool
        def feedback(name,arguments):
            item=execute(name,arguments)
            p=self.pending
            if name=='python' and p is not None:
                note=(p['tool']+' returned. '+p['why']+' '+p['detail']+
                     ' Further motion is on hold for this reply. Inspect the current scene and revise any '
                     'remaining commands in a new reply. The next reply can move normally. '
                     'Check the intended object and actual pose before continuing.')
                if p['image'] is not None and not p['shown']:
                    item.images.append(p['image'])
                    note+=' The last panel compares the two recorded views in time. Use robo.image for pixel coordinates.'
                item.result={'execution_review':note,'motions_withheld':p['blocked'],**item.result}
                p['shown']=True
            return item
        toolkit.execute_tool=feedback
    def new_request(self):
        if self.pending is not None:
            if not self.pending['shown']:raise RuntimeError('missing motion feedback')
            self.pending=None
        self.request+=1

