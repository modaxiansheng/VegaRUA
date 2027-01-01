"""Measure upright vessels and storage compartments from public RGB-D."""
import numpy as np
from scipy import ndimage as ndi
from dataclasses import replace
from rgbd import components
from rims import fit,rings
from furniture import cabinet,support,control,plane
TABLE=.765

def mug(p):
    if not .060<p.width<.15 or p.height<.065 or p.length>.188:return
    area=p.pts[:,2]>p.top-.0025
    if area.sum()<60:return
    loc,r,span,err=fit(p.pts[area,:2])
    if not (.027<r<.066 and span>=17 and np.median(err)<.0026):return
    c=p.rgb.astype(float)
    yellow=((c[:,0]-c[:,2]>30)&(c[:,1]-c[:,2]>18)).mean()
    red=((c[:,0]-c[:,1]>27)&(c[:,0]-c[:,2]>22)).mean()
    typ='yellow' if yellow>.07 else 'red' if red>.07 else 'white'
    return typ,replace(p,x=float(loc[0]),y=float(loc[1]),width=2*float(r),length=2*float(r),
                       yaw=0.,cavity=.8*p.height)
def kettle(p):
    # A narrow top on a tall vessel, a broad base and a handle pointing to one side.
    if not .044<p.width<.115 or p.height<.083 or p.length<1.20*p.width or p.length>.18:return
    high=p.pts[p.pts[:,2]>p.top-.008,:2]
    if len(high)<24 or np.ptp(high,axis=0).max()>.032:return
    c=np.quantile(high,[.005,.995],axis=0).mean(0)
    body=p.pts[p.pts[:,2]<p.bottom+.58*p.height,:2]-c
    if len(body)<80:return
    radius=np.linalg.norm(body,axis=1)
    handle=body[radius>.052]
    if len(handle)<20:return
    dx,dy=handle.mean(0)
    heading=np.degrees(np.arctan2(dy,dx))
    yaw=float(heading%180-90)
    width=2.*float(np.quantile(radius[radius<.05],.78))
    if not .035<width<.084:return
    return replace(p,x=float(c[0]),y=float(c[1]),yaw=yaw,width=width,length=width,cavity=0.)
def open_tray(p):
    b=cabinet(p)
    if b is None:return
    # The moving front is further from the centre than the closed drawer handles.
    normal=np.array(b['direction']);mid=np.array(b['surface']['center_xyz'][:2])
    pulls=b['handles']
    u=p.pts[:,:2]-mid
    depth=b['surface']['width_m']
    s=u@normal
    m=(s>depth*.5+.052)&(p.pts[:,2]<min(k['center_xyz'][2] for k in pulls)-.011)
    if m.sum()<90:return
    front=float(np.quantile(s[m],.99))
    rim=float(np.quantile(p.pts[m,2],.98))
    floor=float(np.quantile(p.pts[m,2],.15))
    edge=(np.asarray(pulls[0]['center_xyz'][:2])-mid)@normal
    slide=front-edge
    if not .073<slide<.28 or not .024<rim-floor<.13:return
    at=mid+normal*(depth*.5+.5*slide)
    handle=mid+normal*front
    return dict(target=support(at,rim,slide,b['surface']['length_m']),
                lower=float(rim-floor-.004),handle=[*handle,float((rim+floor)*.5)],
                outward=normal.tolist(),stroke=float(slide))
def storage(p):
    # Orthogonal dividers on a rectangular desk organizer. Locate the only narrow row
    # behind a front cell by counting wall returns in the middle half of its depth.
    if not (.24<p.length<.47 and .090<p.width<.22 and .085<p.height<.25):return
    x,y,z=p.pts.T
    lo,hi=np.quantile(p.pts[:,:2],[.001,.999],axis=0)
    if hi[0]-lo[0]<1.6*(hi[1]-lo[1]):return
    v=hi-lo
    back=(y<lo[1]+.11*v[1])&(z>TABLE+.046)
    split=(abs(y-(lo[1]+.5*v[1]))<.075*v[1])&(z>TABLE+.055)
    if min(back.sum(),split.sum())<65:return
    intervals=np.linspace(lo[0],hi[0],90)
    freq=np.histogram(x[split],intervals)[0]
    segs,n=ndi.label(ndi.binary_closing(freq>1,np.ones(4)))
    if not n:return
    label=np.argmax(np.bincount(segs)[1:])+1
    m=np.flatnonzero(segs==label)
    a,b=intervals[m.min()],intervals[m.max()+1]
    span=b-a
    if not .066<span<.235:return
    cx=(a+b)/2
    cy=lo[1]+.25*v[1]
    base=(x>a)&(x<b)&(y<cy+.16*v[1])
    if base.sum()<30:return
    floor=max(TABLE+.012,float(np.quantile(z[base],.08)))
    return dict(target=support([cx,cy],p.top,.5*v[1],span),lower=float(min(.14,p.top-floor-.012)))
