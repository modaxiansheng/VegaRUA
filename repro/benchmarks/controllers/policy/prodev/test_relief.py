"""Tests with idealized depth fields and public, unlabelled geometry. No rollout reads."""
import sys,unittest
from pathlib import Path
sys.path[:0]=[str(Path(__file__).resolve().parent),str(Path(__file__).resolve().parents[1])]
import numpy as np
from relief import striped_plate,high_cup,hotplate,Z

def blank():
    K=np.eye(3);K[[0,1],[0,1]]=620.;K[:2,2]=128.
    T=np.eye(4);T[2,3]=1.6
    h,w=(256,256)
    return dict(color=np.full((h,w,3),165,np.uint8),robot=np.zeros((h,w),bool),
                depth=np.full((h,w),T[2,3]-Z),extrinsic_matrix=T,intrinsic_matrix=K)
def circle(cx=128,cy=128,*,red=True,drop=False,cup=False):
    c=blank()
    j,i=np.indices(c['depth'].shape)
    d=np.hypot(i-cx,j-cy)
    foot=d<47
    rim=(d>=47)&(d<=49.5)
    c['depth'][foot]-=.007
    c['depth'][rim]-=.069 if cup else .019
    if red:c['color'][rim]=[195,93,85]
    if drop:c['robot'][(i>cx)&(j<cy+14)]=True
    return c

class Geometry(unittest.TestCase):
    def test_flat(self):
        for fn in (striped_plate,high_cup):self.assertIsNone(fn(blank()))
    def test_translated(self):
        for i,j in ((128,128),(72,167),(177,94)):
            for occluded in (False,True):
                u=striped_plate(circle(i,j,drop=occluded))
                self.assertIsNotNone(u)
                np.testing.assert_allclose(u.center,np.array([i-128,128-j])*(1.6-Z-.019)/620.,atol=.0016)
                self.assertAlmostEqual(u.depth,.012,places=4)
    def test_no_floor(self):
        c=circle();c['depth'].fill(1.6-Z-.019)
        self.assertIsNone(striped_plate(c))
    def test_no_rim(self):
        self.assertIsNone(striped_plate(circle(red=False)))
        c=circle();c['robot'][:]=True
        self.assertIsNone(striped_plate(c))
    def test_deep(self):
        c=circle(102,140,cup=True)
        self.assertIsNone(striped_plate(c))
        u=high_cup(c)
        self.assertIsNotNone(u)
        np.testing.assert_allclose(u.center,np.array([-26,-12])*(1.6-Z-.069)/620.,atol=.002)
        self.assertAlmostEqual(u.depth,.062,places=4)
    def test_control_alone(self):
        c=blank()
        self.assertIsNone(hotplate(c,{'switch':{'center_xyz':[.0,-.15,.835]}}))
        c['depth'][60:197,60:197]-=.025
        self.assertIsNone(hotplate(c,{}))
        v=hotplate(c,{'switch':{'center_xyz':[.0,-.15,.835]}})
        self.assertIsNotNone(v)
        np.testing.assert_allclose(v.xy,[.0,.0],atol=.002)
if __name__=='__main__':unittest.main()
