from pathlib import Path
import sys,unittest
from types import SimpleNamespace as NS
sys.path.insert(0,str(Path(__file__).resolve().parent))
from support120 import CarriedObject
class Fake:
    def __init__(self,op=.5,**kw):
        self.res=NS(**dict(dict(reached=False,truncated=False,blocked=False,steps_used=0,
                        ik_error='the target itself is reachable'),**kw))
        self.paths=[];self.hand=NS(tcp_pos=[.1,.2,.87],gripper=op)
    def state(self):return NS(truncated=False,arm=lambda name:self.hand)
    def move_to(self,xyz,**kw):
        self.paths.append(kw.get('path'))
        return self.res if len(self.paths)==1 else NS(reached=True)
def go(p=(.1,.2,.97),style='line',**kw):
    a=Fake(**kw)
    b=CarriedObject(a).move_to(p,arm='right',path=style)
    return a.paths,b.reached
class StopChecks(unittest.TestCase):
    def test_admitted(self):
        self.assertEqual(go(),(['line','auto'],True))
    def test_contact(self):
        for kw in (dict(blocked=True),dict(steps_used=1),dict(truncated=True),dict(ik_error='the target is outside the workspace'),dict(ik_error=None),dict(op=.01),dict(op=.96)):
            self.assertEqual(go(**kw),(['line'],False))
    def test_pose(self):
        for pos in ((.1,.23,.97),(.1,.2,.72),(.1,.2,1.2)):
            self.assertEqual(go(pos),(['line'],False))
        self.assertEqual(go(style='auto'),(['auto'],False))
if __name__=='__main__':unittest.main()
