"""Use the existing motion API to recover identified, pre-movement line-planning refusals."""
import numpy as np
from scipy import ndimage as ndi
from rgbd import back_project,components
from rims import fit,Rim
from furniture import find as baseline,cabinet
from prodev.relief import visible_drawer
class CarriedObject:
    def __init__(self,arm):self.api=arm
    def __getattr__(self,key):return getattr(self.api,key)
    def move_to(self,xyz,**kw):
        r=self.api.move_to(xyz,**kw)
        if kw.get('path')!='line' or r.reached or r.truncated or r.blocked or r.steps_used or not r.ik_error:return r
        if 'target itself is reachable' not in str(r.ik_error):return r
        state=self.state()
        hand=state.arm(kw.get('arm','right'))
        if state.truncated or not .06<hand.gripper<.92:return r
        # Keep all contact, guard and collision checks. Only vertical motion requested
        # with a stable finger span is eligible for the API's ordinary alternative.
        if np.linalg.norm(np.asarray(hand.tcp_pos[:2])-xyz[:2])>.015:return r
        if xyz[2]<.79 or abs(xyz[2]-hand.tcp_pos[2])>.175:return r
        return self.api.move_to(xyz,**dict(kw,path='auto'))

def isolated(cam):
    parts=baseline(cam)
    if 'drawer' in parts:return parts
    # A high sloping rack and the nearby cabinet can merge on the tabletop.
    # Keep narrow horizontal panels at the cabinet height, then extend laterally.
    p=back_project(cam)
    x,y,z=p.transpose(2,0,1)
    area=~cam['robot']&np.isfinite(z)&(abs(x)<.48)&(abs(y)<.44)&(z>.913)&(z<1.055)
    levels=np.rint(1000*z[area]).astype(int)
    if len(levels)<380:return parts
    levels=np.bincount(levels)
    mode=int(levels.argmax())
    mask=area&(abs(z-mode/1000.)<.0025)
    if mask.sum()<380:return parts
    ids,n=ndi.label(mask,np.ones((3,3)))
    for j in np.argsort(-np.bincount(ids.ravel())[1:])+1:
        cloud=p[ids==j]
        if len(cloud)<380:break
        low,high=np.quantile(cloud[:,:2],[.002,.998],axis=0)
        if np.min(high-low)<.139 or np.max(high-low)>.36:continue
        # The long edge spans the drawer front. Include the recessed handle on both ends.
        margin=np.where(high-low<.97*np.max(high-low),.091,.008)
        a,b=low-margin,high+margin
        pcs=components(cam,.765,workspace=(a[0],b[0],a[1],b[1]),max_h=.35)
        drawers=[v for o in pcs if o.height>.14 and o.width>.127 and (v:=cabinet(o)) and len(v['handles'])>=2]
        if len(drawers)==1:
            parts['drawer']=drawers[0]
            break
    return parts

def split_vessels(cam):
    # Two touching, similar bowls can look like one elongated component.
    # Separate two circular arcs only when the wall thickness, central depth
    # and angular coverage agree on both sides.
    pts=back_project(cam);x,y,z=pts.transpose(2,0,1)
    valid=~cam['robot']&np.isfinite(z)&(abs(x)<.456)&(abs(y)<.41)
    mask=valid&(z>.81)&(z<.875)
    if mask.sum()<195:return []
    bins=np.bincount(np.rint(1000*z[mask]).astype(int))
    for mode in np.argsort(-bins)[:9]:
        b=mask&(abs(1000*z-mode)<2.1)
        lab,n=ndi.label(ndi.binary_dilation(b,iterations=3))
        for j in range(1,n+1):
            q=pts[b&(lab==j),:2]
            if len(q)<160:continue
            _,u=np.linalg.eigh(np.cov(q.T))
            proj=(q-np.mean(q,0))@u[:,-1]
            if np.ptp(proj)<.161:continue
            regions=[]
            for sign in (-1,1):
                a=q[sign*(proj-np.mean(np.quantile(proj,[.02,.98])))>.003]
                if len(a)<72:break
                mid,r,bins2,err=fit(a)
                if not .046<r<.071 or np.median(err)>.0023 or bins2<17:break
                dist=np.linalg.norm(pts[:,:,:2]-mid,axis=2)
                floor=z[valid&(dist<.4*r)]
                if len(floor)<55:break
                h=np.quantile(floor,.25)
                top=np.quantile(z[valid&(abs(dist-r)<.003)],.95)
                if not .031<top-h<.075:break
                qx,qy=np.where(valid&(dist<r))
                rect=(int(min(qy)),int(min(qx)),int(max(qy)+1),int(max(qx)+1))
                regions.append(Rim(mid,float(r),float(top),float(top-h),float(h-.006),
                    rect,float(np.median(err)),bins2,float(np.median(cam['color'][qx,qy]))))
            if len(regions)==2:
                a,b=regions
                radius=a.radius+b.radius
                if abs(a.radius-b.radius)<.008 and .93*radius<np.linalg.norm(a.center-b.center)<1.40*radius:
                    return [r.det() for r in regions]
    return []
