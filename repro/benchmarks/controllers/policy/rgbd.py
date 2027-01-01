"""Observer for PyRUA-Lean. RGB-D, camera matrices and link masks only, in the robot frame."""
import math
from dataclasses import dataclass
import numpy as np
from scipy import ndimage as ndi

def back_project(camera):
    z=np.asarray(camera['depth'],dtype=np.float64)
    intr=np.asarray(camera['intrinsic_matrix'],dtype=float)
    ext=np.asarray(camera['extrinsic_matrix'],dtype=float)
    assert z.ndim==2 and intr.shape==(3,3) and ext.shape==(4,4) and min(intr[0,0],intr[1,1])>0
    h,w=z.shape
    xy=np.empty((h,w,3))
    j,i=np.ogrid[:h,:w]
    xy[:,:,0]=(i-intr[0,2])/intr[0,0]
    xy[:,:,1]=(intr[1,2]-j)/intr[1,1]
    xy[:,:,2]=-1
    xyz=((xy*z[:,:,None]) @ ext[:3,:3].T) + ext[:3,3]
    xyz[~np.isfinite(z) | (z<=0)] = np.nan
    return xyz

@dataclass(frozen=True)
class Detection:
    x:float
    y:float
    bottom:float
    top:float
    width:float
    length:float
    yaw:float
    cavity:float
    rect:tuple
    n:int
    pts:np.ndarray
    rgb:np.ndarray
    @property
    def height(self):return self.top-self.bottom
    @property
    def xy(self):return np.array([self.x,self.y])
    def pose(self):
        return dict(found=True,center_xyz=[self.x,self.y,self.top-self.height/2],top_z=self.top,
                    height_m=self.height,width_m=self.width,length_m=self.length,yaw_deg=self.yaw,
                    grasp_yaw=self.yaw,hollow_m=self.cavity)
    def short(self):
        return 'box %s mm %s yaw %+03.0f' % (self.rect,[round(x*1000) for x in
                (self.x,self.y,self.width,self.length,self.height,self.cavity)],self.yaw)

def measure(points,colors,rect,bottom,prior_yaw=0.):
    # Search parallel-jaw directions with robust support lines. Prefer modest rotations for symmetric objects.
    if len(points)<38:return None
    top=float(np.quantile(points[:,2],.988))
    h=top-bottom
    if h<.011:return None
    cloud=points[points[:,2]<=top+.003]
    theta=np.radians(np.arange(-90,90,3))
    axes=np.stack((np.cos(theta),np.sin(theta)))
    uv=cloud[::max(1,len(cloud)//1400),:2]@axes
    lo,hi=np.quantile(uv,[.006,.994],axis=0)
    extent=hi-lo
    at=np.roll(np.arange(len(theta)),-len(theta)//2)
    area=extent*extent[at]
    candidates=np.where((extent<=extent[at]+.0001)&(area<=np.min(area)*1.045))[0]
    if not len(candidates):return None
    angles=np.degrees(theta)
    loss=area/np.min(area).clip(min=1.e-9)+.15*extent/extent.max().clip(min=1.e-9)
    loss+=.08*np.abs(np.sin(theta-math.radians(prior_yaw)))
    i=int(candidates[np.argmin(loss[candidates])])
    j=at[i]
    width,length=map(float,(extent[i],extent[j]))
    if min(width,length)<.012 or max(width,length)>.48:return None
    center=.5*((hi[i]+lo[i])*axes[:,i]+(hi[j]+lo[j])*axes[:,j])
    # Estimate a lip from the top band. A tall side wall pulls a visible-point centroid off-center.
    disk=cloud[np.linalg.norm(cloud[:,:2]-center,axis=1)<min(width,length)*.235,2]
    cavity=float(max(0.,top-np.quantile(disk,.7))) if len(disk)>=10 else 0.
    return Detection(float(center[0]),float(center[1]),float(bottom),top,width,length,float(angles[i]),cavity,rect,len(points),points,colors)

def components(camera,table_z,workspace=(-.475,.475,-.395,.43),max_h=.30):
    xyz=back_project(camera)
    color=np.asarray(camera['color'])
    assert color.shape==xyz.shape
    x,y,z=xyz.transpose(2,0,1)
    x0,x1,y0,y1=workspace
    valid=np.isfinite(x)&np.isfinite(y)&np.isfinite(z)&(x>x0)&(x<x1)&(y>y0)&(y<y1)&(z>table_z+.006)&(z<table_z+max_h)
    if 'robot' in camera:
        valid&=~np.asarray(camera['robot'],bool)
    if not valid.any():return []
    pixels=np.column_stack(np.where(valid))
    cloud=xyz[valid]
    rgb=color[valid]
    resolution=.0025
    ij=np.floor((cloud[:,:2]-[x0,y0])/resolution).astype(int)+4
    grid=np.zeros((int((x1-x0)/resolution)+10,int((y1-y0)/resolution)+10),bool)
    grid[tuple(ij.T)]=True
    linked=ndi.binary_dilation(grid,structure=np.ones((3,3),bool),iterations=1)
    labels,n=ndi.label(linked,np.ones((3,3),int))
    instances=labels[tuple(ij.T)]
    drawn=[]
    for k in np.flatnonzero(np.bincount(instances,minlength=n+1)>=38):
        m=instances==k
        r0,c0=pixels[m].min(0)
        r1,c1=pixels[m].max(0)
        box=tuple(map(int,(c0,r0,c1+1,r1+1)))
        val=measure(cloud[m],rgb[m],box,table_z)
        if val is not None:drawn.append(val)
    return sorted(drawn,key=lambda v:(v.rect[0],v.rect[1]))

def observe(d):
    import json,hashlib
    v=json.loads((d/'inputs.json').read_bytes())
    for fn,k in [('camera.npz','camera'),('observation.json','obs')]:
        assert hashlib.sha256((d/fn).read_bytes()).hexdigest()==v[k]
    with np.load(d/'camera.npz',allow_pickle=False) as data:
        views={k:{q.removeprefix(k+'_'):data[q] for q in data if q.startswith(k+'_')}
              for k in ('cam_head','cam_right_wrist')}
    return json.loads((d/'observation.json').read_bytes()),views
