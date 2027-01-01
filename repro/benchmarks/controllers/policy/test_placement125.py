from placement125 import *
from types import SimpleNamespace as NS
import unittest
class Mock:
    OPEN=-1
    def __init__(self):
        self.seen=[];self.pose=NS(gripper=.995,tcp_pos=[.05,.12,.95])
    def move_to(self,xyz,**kw):
        self.seen.append((xyz,kw))
        return NS(reached=True)
    def state(self):return NS(arm=lambda s:self.pose,truncated=False)
class Check(unittest.TestCase):
    def test_cabinet(self):
        a=Mock()
        c={'direction':[-1.,0.],'surface':{'top_z':1.}}
        self.assertTrue(clear_handle(a,c))
        self.assertGreater(a.seen[-1][0][-1],1.06)
        self.assertLess(a.seen[-1][0][0],.05)
        a.pose.gripper=.1
        self.assertFalse(clear_handle(a,c))
        self.assertEqual(len(a.seen),1)
    def test_slot(self):
        angle,d=incline(NS(width=.030,height=.14),{'width_m':.070},{'height':.12})
        self.assertTrue(0<d<.016 and 8<angle<15)
        self.assertEqual(incline(NS(width=.032,height=.125),{'width_m':.034},{'height':.11}),(0.,0.))
        m=Mock();r=Spine(m,angle);p=[0.,0.,1.]
        r.move_to(p,yaw=-90.,pitch=90.,path='line')
        v=m.seen[-1][1]
        self.assertEqual([v['pitch'],v['yaw'],v['roll']],[90.-angle,0.,90.])
        self.assertEqual(v['path'],'line')
        r.move_to(p,path='line')
        self.assertEqual(m.seen[-1],(p,{'path':'line'}))
        r.move_to(p,pitch=90.,yaw=70.,roll=0.,path='auto')
        self.assertEqual(m.seen[-1][1]['yaw'],70.)
if __name__=='__main__':unittest.main()
