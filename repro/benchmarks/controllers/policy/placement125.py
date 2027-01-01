"""Additional visible geometry for supported placement. No simulator or episode keys."""
import numpy as np
class Spine:
    """Arrive with a shallow inclination, making room for the spine against the wall.
    A direct approach still uses the same host-checked motion and open-hand recovery.
    """
    def __init__(self,arm,angle):
        self.api=arm
        self.angle=float(angle)
    def __getattr__(self,key):return getattr(self.api,key)
    def move_to(self,xyz,**kw):
        if kw.get('yaw')==-90. and kw.get('pitch')==90 and self.angle>0:
            # At zero tilt (90,0,90) equals (90,-90,0), including finger orientation.
            kw.update(pitch=90.-self.angle,yaw=0.,roll=90.)
        return self.api.move_to(xyz,**kw)

def incline(book,cell,held):
    gap=max(0.,cell['width_m']-book.width-.009)
    rise=max(book.height,.085)
    angle=float(np.degrees(np.arcsin(np.clip(gap/rise,0.,.24))))
    # Support the top with the outer wall while keeping the bottom in the opening.
    shift=float((held['height']-.49*rise)*np.sin(np.radians(angle)))
    return angle,float(np.clip(shift,0.,.40*gap))

def clear_handle(arm,cabinet):
    state=arm.state()
    current=state.arm('right')
    if state.truncated or current.gripper<.9:return False
    pt=current.tcp_pos
    face=np.asarray(cabinet['direction'])
    # Move up and slightly outward before moving laterally towards the bowl.
    if pt[2]>cabinet['surface']['top_z']+.060:return True
    target=[*list(np.asarray(pt[:2])+.012*face),max(pt[2]+.045,cabinet['surface']['top_z']+.065)]
    approach=arm.move_to(target,arm='right',gripper=arm.OPEN,path='line')
    return bool(approach.reached)
