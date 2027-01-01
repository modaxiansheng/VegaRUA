"""Depth and joint based commands for a dual X5 in a native RoboDojo layout."""
import sys,os,time,math,hashlib
from pathlib import Path
import numpy as np
class backend:
    # Equivalent neutral data carrier. The simulator adapter reads these four fields.
    from collections import namedtuple
    Target=namedtuple('Target',['arm','xyz','opening','yaw'])

def observation(o):
    camera=o.camera
    return (camera.rgb,camera.depth,camera.K,camera.T,o.instruction,'cam_head')

def segments(obs,table):
    """Use only a point cloud from the calibrated camera. Fit the top face for small prisms."""
    from motor import cloud,sight
    import cv2
    pts=cloud(*obs[1:4])
    h=pts[:,:,2]-table
    mask=(h>.008)&(h<.119)&(np.abs(pts[:,:,0])<.479)&(pts[:,:,1]>-.28)&(pts[:,:,1]<.204)
    n,lbl,stats,_=cv2.connectedComponentsWithStats(mask.astype(np.uint8),8)
    blocks=[]
    for j in range(1,n):
        count=int(stats[j,4])
        if count<34 or count>.08*mask.size:continue
        m=lbl==j
        solid=pts[m]
        top=np.quantile(solid[:,2],.95)
        face=solid[solid[:,2]>top-.0038]
        if len(face)<22:continue
        g=sight.object_geometry(face,table)
        if g is None:continue
        if not (.015<g['height_m']<=.164 and .013<=g['width_m']<.116 and .016<=g['length_m']<.135):continue
        rows,cols=np.nonzero(m)
        g.update(centroid_rc=[round(float(rows.mean()),2),round(float(cols.mean()),2)],support_pixels=count)
        blocks.append((g,m))
    blocks.sort(key=lambda a:(-a[0]['support_pixels'],a[0]['centroid_rc']))
    return blocks

class Driver:
    def __init__(self,env,base):
        self.env=env
        self.table=base
        self.max_ticks=env.max_steps
        self.actions=[]
        self.records=[]
        self.native=backend()
        self.ended=False
    def over(self):return self.ended or self.env.steps>=self.max_ticks
    def transfer(self,g,xy,support):
        x,y=g['center_xyz'][:2]
        side='left' if x<0 else 'right'
        angle=math.radians((g['grasp_yaw']+45)%90-45)
        floor=self.table
        half=max(.0135,min(.029,g['height_m']*.48))
        touch=np.array([x,y,floor+half])
        hover=touch+np.array([0,0,.08])
        place=np.array([xy[0],xy[1],support+half+.004])
        high=place.copy();high[2]=max(floor+.110,place[2]+.056)
        lift=hover.copy();lift[2]=high[2]
        def reach(tag,target,opening,cap,allow,minimum=2):
            if self.over():return False
            t0=time.monotonic()
            for j in range(cap):
                if self.over():break
                action=self.native.Target(side,target,opening,angle)
                self.actions.append([0 if side=='left' else 1,*target,opening,angle])
                self.ended=self.env.step(action)
                state=self.env.proprio()[side]
                gap=float(state.opening)
                dist=float(np.linalg.norm(target-state.xyz))
                if j+1>=minimum and dist<allow:break
            self.records.append(dict(phase=tag,n=j+1,error=round(dist,5),gap=round(gap,4),
                                      seconds=round(time.monotonic()-t0,3),target=target.tolist(),actual=state.xyz.tolist()))
            return dist<allow
        phase='approach'
        if reach('approach',hover,1.,50,.007,8):
            phase='down'
            if reach('down',touch,1.,20,.004):
                phase='grip'
                if reach('grip',touch,0.,11,.009,9):
                    phase='lift'
                    if reach('lift',lift,0.,23,.008):
                        if self.env.proprio()[side].opening<.055:
                            phase='empty'
                        else:
                            phase='carry'
                            if reach('carry',high,0.,41,.005):
                                phase='lower'
                                if reach('lower',place,0.,22,.004):
                                    phase='released'
        if not self.over():
            state=self.env.proprio()[side]
            reach('open',state.xyz,1.,9,.012,8)
            state=self.env.proprio()[side]
            wait=np.array([*state.xyz[:2],max(high[2],state.xyz[2])])
            reach('withdraw',wait,1.,22,.019)
        return dict(event=phase,arm=side,steps=self.env.steps)
