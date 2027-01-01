"""Plan a release from observed dimensions, with a short approach away from a pull."""
import numpy as np

class Spine:
    """Keep the gripper axis across the narrow edge when lowering an upright book."""
    def __init__(self,arm,angle):
        self.api=arm
        self.angle=float(angle)
    def __getattr__(self,name):return getattr(self.api,name)
    def move_to(self,xyz,**kw):
        if kw.get('pitch')==90 and kw.get('yaw')==-90. and self.angle>0:
            kw.update(pitch=90.-self.angle,roll=0.)
        return self.api.move_to(xyz,**kw)

def incline(book,cell,held):
    # Leave finger room on either side. The offset centres the lower edge of
    # the book when the wrist is angled. Release before the wrist reaches the wall.
    usable=max(0.,.5*(cell['length_m']-book.length)-.006)
    reach=max(.06,float(held['height']))
    sine=min(.155,usable/reach)
    return float(np.degrees(np.arcsin(sine))),float(reach*sine)

def clear_handle(arm,cabinet):
    s=arm.state()
    hand=s.arm('right')
    if s.truncated or hand.gripper<.9:return False
    face=np.asarray(cabinet['direction'],dtype=float)[:2]
    norm=np.linalg.norm(face)
    if norm<.8:return False
    face=face/norm
    pt=hand.tcp_pos
    # A short, straight retreat with an open hand brings the fingers partway
    # towards the overhead grasp. Do not make a high arc past the open drawer.
    p=[*list(np.asarray(pt[:2])+.032*face),pt[2]+.031]
    yaw=float(np.degrees(np.arctan2(face[0],-face[1])))
    trial=arm.move_to(p,arm='right',gripper=arm.OPEN,pitch=53.,roll=78.,yaw=yaw,path='line')
    return bool(trial.reached)
