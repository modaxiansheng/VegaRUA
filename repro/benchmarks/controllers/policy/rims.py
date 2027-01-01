"""Find circular rims in observed depth by taking horizontal slices of a height map.
Heights and diameters are estimated from the point cloud, without per-object metadata.
"""
import numpy as np
from scipy import ndimage as ndi
from dataclasses import dataclass
from rgbd import back_project,Detection
def fit(points):
    ctr=points.mean(0)
    vec=points-ctr
    x=np.column_stack((2*vec,np.ones(len(vec))))
    dx,dy,s=np.linalg.lstsq(x,(vec**2).sum(1),rcond=None)[0]
    center=ctr+np.array([dx,dy])
    radius=np.sqrt(max(s+dx*dx+dy*dy,0.))
    err=abs(np.linalg.norm(points-center,axis=1)-radius)
    angle=np.arctan2(*(points-center).T)
    span=len(np.unique(np.floor((angle+np.pi)*24/(2*np.pi)).astype(int)))
    return center,radius,span,err
@dataclass(frozen=True)
class Rim:
    center:np.ndarray
    radius:float
    top:float
    depth:float
    support:float
    extent:tuple
    scatter:float
    bins:int
    luminance:float
    def det(self):
        height=self.depth+.006
        return Detection(*map(float,self.center),float(self.top-height),float(self.top),float(2*self.radius),
                    float(2*self.radius),0.,float(self.depth),self.extent,0,np.empty((0,3)),np.empty((0,3)))
    def short(self):
        return [round(float(x)*1000) for x in [*self.center,self.radius,self.top-.765,self.depth,self.scatter]]+[self.bins,round(self.luminance)]
def rings(camera,z0=.765):
    pts=back_project(camera)
    x,y,z=pts.transpose(2,0,1)
    good=(np.isfinite(z)&(abs(x)<.475)&(abs(y-.02)<.41)&~camera['robot'])
    good&=(z>z0+.001)&(z<z0+.386)
    if not np.any(good):return []
    step=.0025
    pix=np.column_stack(np.nonzero(good));xyz=pts[good]
    ij=np.floor((xyz[:,:2]+.5)/step).astype(int)
    h=np.zeros((400,400))
    np.maximum.at(h,tuple(ij.T),xyz[:,2]-z0)
    # A rim is high on both its inside and outside in a small neighborhood.
    maxima=ndi.maximum_filter(h,size=7)
    m=(h>.011)&(h>=maxima-.002)
    heights=np.rint(1000*h[m]).astype(int)
    if not heights.size:return []
    hist=np.bincount(heights,minlength=258)
    hist=ndi.uniform_filter1d(hist.astype(float),3)
    modes=np.where((hist>=8)&(hist==ndi.maximum_filter1d(hist,5)))[0]
    finds=[]
    for mode in [*reversed(modes),None]:
        band=m&(abs(h-mode/1000.)<.0026) if mode is not None else (h>.012)&(h>=maxima-.003)
        groups,n=ndi.label(ndi.binary_dilation(band,np.ones((5,5))),np.ones((3,3)))
        grouping=groups[tuple(ij.T)]
        top=xyz[:,2]>=z0+maxima[tuple(ij.T)]-(.0024 if mode is not None else .003)
        if mode is not None:top&=np.abs((xyz[:,2]-z0)-mode*.001)<.0026
        for k in np.flatnonzero(np.bincount(grouping[top],minlength=n+1)>=32):
            if not k:continue
            use=top&(grouping==k)
            ring=xyz[use,:2]
            mid,rad,span,err=fit(ring)
            if not (.028<rad<.124 and span>=15 and np.median(err)<.004):continue
            keep=err<.004
            if keep.sum()<27:continue
            mid,rad,span,err=fit(ring[keep])
            if span<15 or np.quantile(err,.9)>.0032:continue
            height=np.quantile(xyz[use,2],.88)
            if mode is None:
                # Tall angular offsets from stacking can tilt a round rim.
                z=xyz[use,2][keep]
                plane=np.column_stack((ring[keep]-mid,np.ones(keep.sum())))
                abc=np.linalg.lstsq(plane,z,rcond=None)[0]
                if np.linalg.norm(abc[:2])>.52 or np.quantile(np.abs(plane@abc-z),.9)>.0034:continue
                height=abc[2]
            dist=np.linalg.norm(xyz[:,:2]-mid,axis=1)
            center=(dist<.54*rad)
            if center.sum()<18:continue
            floor=np.quantile(xyz[center,2],.25)
            depth=height-floor
            if not .006<depth<.130:continue
            inside=(dist<rad+.002)&(xyz[:,2]<=height+(.003 if mode is not None else .028))&(xyz[:,2]>=floor-.007)
            pts_in=pix[inside]
            if len(pts_in)<64:continue
            r,c=pts_in.min(0);rr,cc=pts_in.max(0)
            extent=tuple(map(int,(c,r,cc+1,rr+1)))
            luminance=float(np.median(camera['color'][tuple(pts_in.T)].mean(-1)))
            finds.append(Rim(mid,rad,height,depth,floor-.006,extent,np.median(err),span,luminance))
    result=[]
    for u in sorted(finds,key=lambda v:(-v.top,-v.bins,v.scatter)):
        if not any(np.linalg.norm(v.center-u.center)<.52*max(u.radius,v.radius) and abs(v.top-u.top)<.018 for v in result):
            result.append(u)
    return result
