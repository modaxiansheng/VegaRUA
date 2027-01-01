"""Public RGB-D affordances for support surfaces, drawer pulls and stove controls.
No task ordinals, saved layouts, simulator handles or reward. All distances in m.
"""
import numpy as np
from scipy import ndimage as ndi
from dataclasses import dataclass,replace
from rgbd import components, back_project
from rims import rings

def basis(angle):
    a=np.radians(angle)
    return np.array([[np.cos(a),np.sin(a)],[-np.sin(a),np.cos(a)]])

def support(mid,top,w,l,yaw=0.,height=.006):
    return dict(found=True,center_xyz=[float(v) for v in (*mid,top-.5*height)],top_z=float(top),
            height_m=float(height),width_m=float(w),length_m=float(l),grasp_yaw=float(yaw),
            long_axis_deg=float(yaw+90))

def plane(obj):
    # A cabinet has a flat top and a vertical wall. Fit the rectangle to the top alone.
    cloud=obj.pts
    top=np.quantile(cloud[:,2],.98)
    band=cloud[np.abs(cloud[:,2]-top)<.003,:2]
    if len(band)<.19*len(cloud) or len(band)<300:return
    yaw=np.arange(-45,45,1.)
    a=np.deg2rad(yaw)
    n=np.stack((np.cos(a),np.sin(a)))
    p=band[::max(1,len(band)//1300)]
    l,h=np.quantile(p@n,[.002,.998],axis=0)
    f,b=np.quantile(p@np.vstack((-n[1],n[0])),[.002,.998],axis=0)
    area=(h-l)*(b-f)
    angle=yaw[np.argmin(area*(1+.001*np.abs(yaw)))]
    u=basis(angle)
    lo,hi=np.quantile(band@u.T,[.003,.997],axis=0)
    if np.min(hi-lo)<.09:return
    return u,lo,hi,top

def cabinet(obj):
    fitted=plane(obj)
    if fitted is None:return
    axes,low,high,top=fitted
    # Extract the segments that project past one edge, then cluster in height.
    center=((low+high)*.5)@axes
    cloud=obj.pts
    p=cloud[:,:2]-center
    candidates=[]
    for i in (0,1):
        for sign in (1,-1):
            normal=axes[i]*sign;side=axes[1-i]
            depth=(high-low)[i]
            along=p@normal
            lateral=p@side
            mask=(along>.5*depth+.009)&(along<.5*depth+.070)&(cloud[:,2]<top-.008)
            if mask.sum()<30:continue
            z=cloud[:,2]
            ordered=np.sort(z[mask])
            bands=np.split(ordered,np.nonzero(np.diff(ordered)>.012)[0]+1)
            pulls=[]
            for band in bands:
                if len(band)<32:continue
                a,b=np.quantile(band,[.01,.99])
                mm=mask&(z>=a)&(z<=b)
                l,h=np.quantile(lateral[mm],[.01,.99])
                if not (.030<h-l<.22 and .003<b-a<.044):continue
                edge=np.quantile(along[mm],.97)
                xyz=[*(center+edge*normal+.5*(h+l)*side),.5*(a+b)]
                theta=np.degrees(np.arctan2(side[1],side[0]))
                pulls.append(dict(center_xyz=list(map(float,xyz)),width_m=float(b-a),
                            length_m=float(h-l),long_axis_deg=float(theta),found=True))
            if not pulls:continue
            surface=support(center,top,*sorted(high-low))
            candidates.append((len(pulls),int(mask.sum()),dict(surface=surface,direction=normal.tolist(),
                                    travel=float(min(.18,.92*depth)),handles=pulls)))
    if candidates:return max(candidates,key=lambda v:v[:2])[-1]

def control(obj):
    strip=obj.pts[obj.pts[:,2]>obj.top-min(.020,obj.height*.40),:2]
    if len(strip)<38:return
    cov=np.cov(strip.T)
    _,e=np.linalg.eigh(cov)
    if np.linalg.det(e)<0:e[:,0]*=-1.
    lo,hi=np.quantile(strip@e,[.01,.99],axis=0)
    w,l=hi-lo
    if not (.010<w<.050 and 1.7*w<l<.135):return
    mid=((hi+lo)*.5)@e.T
    angle=(np.degrees(np.arctan2(e[1,0],e[0,0]))+90)%180-90
    return support(mid,obj.top,w,l,angle,min(.04,obj.height*.68))

def glass(obj):
    # Estimate the bottle axis from its cap, which is less occluded than the base.
    cap=obj.pts[obj.pts[:,2]>obj.top-.007,:2]
    if len(cap)<10:return
    c=np.quantile(cap,[.02,.98],axis=0).mean(0)
    body=obj.pts[obj.pts[:,2]<obj.bottom+.60*obj.height,:2]-c
    if len(body)<50:return
    r=np.quantile(np.linalg.norm(body,axis=1),.85)
    if r>.038 or r<.012:return
    return replace(obj,x=float(c[0]),y=float(c[1]),width=float(2*r),length=float(2*r),yaw=0.,cavity=0.)

def find(camera,table_z=.765):
    pieces=components(camera,table_z,max_h=.42)
    rims=rings(camera,table_z)
    out={}
    for name,rs in [('bowl',[r for r in rims if r.depth>.022]),('plate',[r for r in rims if r.depth<=.022])]:
        if len(rs)==1:out[name]=rs[0].det()
    def bind(k,value):
        if value is not None and k not in out:out[k]=value
    for p in sorted(pieces,key=lambda d:-d.n):
        w,l,h=p.width,p.length,p.height
        if w>.13 and h>.14:
            item=cabinet(p)
            if item:bind('drawer',item)
            elif plane(p) is None:bind('rack',p)
        elif .14<w and l<=1.28*w and .018<h<.070:
            bind('stove',p)
        elif .05<w<.135 and .040<h<.125:
            bind('switch',control(p))
        elif .125<h and l<.090 and h>l*1.65:
            bind('bottle',glass(p))
        elif .024<w<.076 and 1.3*w<l<.125 and .010<h<.048:
            bind('box',p)
    return out
