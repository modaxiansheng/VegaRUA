"""Calibrated, public camera and proprioception input to a horizontal handle detector."""
import numpy as np
from scipy.spatial.transform import Rotation
from scipy import ndimage
def rotation(obs):
    return Rotation.from_quat(obs['state.base_rotation']).as_matrix()

def project(obs,z,K,T):
    grid=np.indices(z.shape)[::-1]
    p=np.stack([*grid,np.ones_like(z)],-1)
    world=((p@np.linalg.inv(K).T)*z[...,None])@T[:3,:3].T+T[:3,3]
    return (world-obs['state.base_position'])@rotation(obs)

def analyze(view,obs):
    rgb,z,K,T=view
    cloud=project(obs,z,K,T)
    x,y,h=cloud.transpose(2,0,1)
    valid=(h>.027)&(h<.142)&(np.abs(y)<.86)&(x>.145)&(x<.52)
    if valid.sum()<300:return [],0
    a,b=np.histogram(x[valid],bins=90,range=(.13,.58))
    cands=[]
    fronts=[]
    for n in np.argsort(-a):
        if a[n]<68:break
        front=float((b[n]+b[n+1])*.5)
        if any(abs(front-f)<.011 for f in fronts):continue
        fronts.append(front)
        feature=valid&(x>front-.079)&(x<front-.014)
        mask,n=ndimage.label(ndimage.binary_dilation(feature,structure=np.ones((3,3))),structure=np.ones((3,3)))
        for i in range(1,n+1):
            m=(mask==i)&feature
            if m.sum()<6:continue
            pts=cloud[m]
            xy=np.quantile(pts[:,0],.24)
            face=m&(x<xy+.009)&(x>xy-.006)
            if face.sum()<5:continue
            bar=cloud[face]
            x0=float(np.median(bar[:,0]))
            y0,y1=np.quantile(bar[:,1],[.04,.96])
            z0,z1=np.quantile(bar[:,2],[.04,.96])
            center=[x0+.006,float((y0+y1)*.5),float((z0+z1)*.5)]
            behind=(np.abs(y-center[1])<.085)&(np.abs(h-center[2])<.052)&(np.abs(x-front)<.005)
            if behind.sum()<30:continue
            cands.append((dict(xyz=center,width=float(y1-y0),height=float(z1-z0),support=int(face.sum())),m))
    return cands,fronts

def candidates(views,obs):
    found=[]
    for side,view in enumerate(views):
        pieces,front=analyze(view,obs)
        for r,m in pieces:
            if not .05<r['width']<.225 or not .003<=r['height']<.044 or r['height']*2>r['width']:continue
            if not .058<r['xyz'][2]<.125:continue
            r['view']=side
            found.append((r,m))
    unique=[]
    shape=views[0][0].shape[:2]
    for r,m in sorted(found,key=lambda t:(-t[0]['support'],t[0]['view'],t[0]['xyz'])):
        if any(np.linalg.norm(np.subtract(r['xyz'],t['xyz']))<.10 for t,_ in unique):continue
        i=r['view']
        full=np.zeros((shape[0],2*shape[1]),dtype=bool)
        full[:,i*shape[1]:(i+1)*shape[1]]=m
        # A context band makes the drawer front and its neighbors visible inside crops.
        region=ndimage.binary_dilation(full,iterations=5)
        r['centroid_rc']=[round(float(z.mean()),2) for z in np.nonzero(full)]
        unique.append((r,region))
    return unique
