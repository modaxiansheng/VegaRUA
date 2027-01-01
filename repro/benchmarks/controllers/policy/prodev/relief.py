"""Visible evidence for a dish border, a raised circular rim, or a partly obscured support."""
from dataclasses import replace
import numpy as np
from scipy import ndimage as ndi
from rgbd import components,back_project
from rims import rings as observed,Rim,fit
from furniture import find as original
Z=.765

def locate(cam):
    p=back_project(cam)
    x,y,z=p.transpose(2,0,1)
    return p, np.isfinite(z)&~cam['robot']&(abs(x)<.463)&(abs(y)<.439)
def bounds(keep):
    r,c=np.nonzero(keep)
    return (int(c.min()),int(r.min()),int(c.max()+1),int(r.max()+1))

def striped_plate(cam,level=Z):
    # Separate concentric trim from package labels by curvature, extent and floor depth.
    p,ok=locate(cam)
    z=p[:,:,2]
    red,green,blue=cam['color'].astype(float).transpose(2,0,1)
    color=(red>124)&(red>green+30)&(abs(green-blue)<28)
    rim=ok&(z>level+.003)&(z<level+.053)&color
    labels,num=ndi.label(ndi.binary_dilation(rim,iterations=4))
    opts=[]
    for j in range(1,num+1):
        mask=rim&(labels==j)
        if mask.sum()<154:continue
        h=np.quantile(z[mask],.93)
        arc=p[mask&(z>h-.0018),:2]
        if len(arc)<42:continue
        loc,r,span,err=fit(arc)
        if span<7 or not .047<r<.097 or np.quantile(err,.82)>.0035:continue
        d=np.linalg.norm(p[:,:,:2]-loc,axis=2)
        core=ok&(d<.72*r)&(abs(z-h)<.025)&(z>level+.001)
        if core.sum()<78:continue
        floor=np.quantile(z[core],.22)
        wall=ok&(abs(d-r)<.005)&(abs(z-h)<.006)
        if wall.sum()<76:continue
        top=np.quantile(z[wall],.97)
        if not .006<top-floor<.024:continue
        full=ok&(d<r+.004)&(z>floor-.005)&(z<=top+.003)
        v=Rim(loc,float(r+.002),float(top),float(top-floor),float(floor-.006),bounds(full),
              float(np.median(err)),span,float(np.median(cam['color'][full])))
        opts.append((span,mask.sum(),v))
    if opts:return max(opts,key=lambda o:o[:2])[-1]

def rings(cam,z0=Z):
    values=observed(cam,z0)
    if not any(v.depth<.022 and v.radius>.043 for v in values):
        plate=striped_plate(cam,z0)
        if plate:values=[*values,plate]
    return values

def high_cup(cam):
    # Look just below a missing or sloped rim. Estimate the wall by several visible cross-sections.
    p,ok=locate(cam)
    z=p[:,:,2]
    good=ok&(z>Z+.043)&(z<Z+.14)
    if good.sum()<122:return
    mm=np.zeros(z.shape,int)
    mm[good]=np.rint(z[good]*1000).astype(int)
    h=np.bincount(mm[good])
    levels=np.where((h>52)&(ndi.maximum_filter1d(h,7)==h))[0]
    proposals=[]
    for level in levels:
        layer=good&(abs(mm-level)<=2)
        labs,num=ndi.label(ndi.binary_dilation(layer,iterations=2))
        for j in range(1,num+1):
            cloud=p[layer&(labs==j),:2]
            if len(cloud)<54:continue
            loc,r,span,err=fit(cloud)
            if not .042<r<.098 or span<14 or np.median(err)>.0019:continue
            dist=np.linalg.norm(p[:,:,:2]-loc,axis=2)
            core=ok&(dist<.4*r)
            if core.sum()<150:continue
            floor=np.quantile(z[core],.25)
            wall=good&(abs(dist-r)<.024)&(z>=level*.001-.004)&(z<level*.001+.032)
            if wall.sum()<56:continue
            top=np.quantile(z[wall],.981)
            if not (.026<top-floor<.094 and floor>=Z-.001):continue
            edge=wall&(z>top-.006)
            rad=np.quantile(dist[edge],.81)
            if not r-.01<rad<min(.097,r+.023):continue
            full=ok&(dist<rad+.003)&(z>floor-.004)&(z<=top+.002)
            item=Rim(loc,float(rad),float(top),float(top-floor),float(floor-.006),bounds(full),
                float(np.median(err)),span,float(np.median(cam['color'][full])))
            proposals.append((span,len(cloud),item))
    if proposals:return max(proposals,key=lambda a:a[:2])[2]
def rack(cam):
    p,ok=locate(cam)
    high=ok&(p[:,:,2]>Z+.242)&(p[:,:,2]<Z+.40)
    if high.sum()<650:return
    lo,hi=np.quantile(p[high,:2],[.008,.992],axis=0)
    if not .093<hi[0]-lo[0]<.23 or not .19<hi[1]-lo[1]<.36:return
    window=(lo[0]-.135,hi[0]+.045,lo[1]-.005,hi[1]+.005)
    a=[u for u in components(cam,Z,workspace=window,max_h=.42)
       if .135<u.width<.26 and .185<u.length<.355 and u.height>.26]
    if len(a)==1:return a[0]

def hotplate(cam,parts=None):
    # A visible knob narrows the search, but the estimated support requires a broad metallic plane.
    from rgbd import measure
    parts=original(cam,Z) if parts is None else parts
    if 'switch' not in parts:return None
    px,py,unused=parts['switch']['center_xyz']
    p=back_project(cam);x,y,z=p.transpose(2,0,1)
    bright=cam['color'].mean(axis=2)>83
    keep=~cam['robot']&(z>Z+.010)&(z<Z+.055)&(abs(x-px)<.112)&bright
    candidates=[]
    for side in (1,-1):
        region=keep&(abs(y-py-side*.15)<.111)
        if region.sum()<360:continue
        mode=np.argmax(np.bincount(np.rint(1000*z[region]).astype(int)))
        slab=region&(abs(z-.001*mode)<.0016)
        if slab.sum()<360:continue
        lo,hi=np.quantile(p[slab,:2],[.006,.994],axis=0)
        if min(hi-lo)<.132 or max(hi-lo)>1.31*min(hi-lo):continue
        mid=(lo+hi)/2
        if abs(px-mid[0])>.026 or not .114<abs(py-mid[1])<.18:continue
        surface=slab|((abs(x-mid[0])<.056)&(abs(y-mid[1])<.056)&(z>mode*.001)&(z<mode*.001+.014))
        a=measure(p[surface],cam['color'][surface],bounds(surface),Z)
        if a:candidates.append(replace(a,x=float(mid[0]),y=float(mid[1]),yaw=0.,cavity=0.))
    if len(candidates)==1:return candidates[0]

def find(cam,table_z=Z):
    pieces=original(cam,table_z)
    for name,fn in [('plate',striped_plate),('bowl',high_cup),('rack',rack),('stove',hotplate)]:
        if name in pieces:continue
        val=fn(cam)
        if val is not None:pieces[name]=val.det() if isinstance(val,Rim) else val
    return pieces

def visible_drawer(cam,cups):
    # Remove the foreground bowl when its silhouette touches the drawer handle.
    if len(cups)!=1:return []
    from utensils import open_tray
    d=cups[0]
    v=back_project(cam)
    omit=(np.linalg.norm(v[:,:,:2]-d.xy,axis=2)<.5*d.width+.0015)&(v[:,:,2]<d.top+.004)
    masked={**cam,'robot':cam['robot']|omit}
    pics=components(masked,Z,workspace=(-.54,.54,-.415,.525),max_h=.42)
    return [x for u in pics if u.width>.14 and u.height>.14 and (x:=open_tray(u)) is not None]
