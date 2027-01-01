"""Frozen image/text retrieval for independent robot initialization frames.
No task identifiers, simulator handles, episode labels or demonstration assets in the resolver.
"""
from pathlib import Path
from dataclasses import dataclass
import hashlib, json, os, re, sys
from collections import Counter
import numpy as np
from PIL import Image
from scipy.optimize import linear_sum_assignment
import torch
from transformers import AutoModel,AutoProcessor
from rgbd import back_project, components, observe
torch.set_num_threads(5)
torch.set_num_interop_threads(1)
@dataclass(frozen=True)
class Request:
    targets:tuple
    relation:str
    dest:str
def phrase(s):
    return re.sub(r'^(?:a |an |the |both |each )+','',s.strip()).strip()
def parse(text):
    # Deliberately narrow syntax. Other actions go to the Python planner.
    s=' '.join(text.lower().strip(' .?!').split())
    m=re.fullmatch(r'(?:pick(?: up)? |put |move |place |transfer )(.+?)(?: and (?:place|put|move|drop) (?:it|them))? (into|inside|onto|in|on) (.+)',s)
    if m is None:return None
    a,q,b=m.groups()
    if re.search(r'\b(?:then|after|before|out of|drawer|shelf|top of|between|next to|left of|right of|behind|front of)\b',a+' '+b):return None
    if ' and ' in b:return None
    parts=tuple(phrase(p) for p in re.split(r', (?:and )?| and ',a))
    if not 1<=len(parts)<=3 or not all(parts) or any(len(p.split())>6 for p in parts):return None
    return Request(parts,q,phrase(b))
def views_of(views,objects):
    head=Image.fromarray(views['cam_head']['color'])
    cam=views['cam_right_wrist']
    wrist=Image.fromarray(cam['color'])
    pts=back_project(cam)
    xyz=back_project(views['cam_head'])
    ids=[];crops=[]
    def keep(i,chip,kind):
        if chip.width<5 or chip.height<5:return
        ids.append((i,kind))
        crops.append(chip)
    for i,u in enumerate(objects):
        a,b,c,d=u.rect
        margin=max(2,round(max(c-a,d-b)*.04))
        keep(i,head.crop((max(0,a-margin),max(0,b-margin),min(c+margin,head.width),min(d+margin,head.height))),'head')
        # Suppress nearby distractors using only the actual measured RGB-D points.
        inside=np.linalg.norm(xyz[b:d,a:c,:2]-u.xy,axis=2)<np.hypot(u.width,u.length)*.57
        inside&=(xyz[b:d,a:c,2]>=u.bottom+.002)&(xyz[b:d,a:c,2]<=u.top+.007)
        masked=views['cam_head']['color'][b:d,a:c].copy()
        masked[~inside]=164
        keep(i,Image.fromarray(masked),'isolated')
        theta=np.radians(u.yaw)
        x=pts[:,:,0]-u.x;y=pts[:,:,1]-u.y
        mask=(np.abs(x*np.cos(theta)+y*np.sin(theta))<u.width*.52+.004)&(np.abs(y*np.cos(theta)-x*np.sin(theta))<u.length*.52+.004)
        mask&=(pts[:,:,2]>u.bottom+.003)&(pts[:,:,2]<u.top+.009)&~cam['robot']
        rr,cc=np.where(mask)
        if len(rr)<80:continue
        block=(cc.min(),rr.min(),cc.max()+1,rr.max()+1)
        data=np.asarray(wrist.crop(block)).copy()
        if np.count_nonzero(mask)/float(data.shape[0]*data.shape[1])<.32:continue
        data[~mask[block[1]:block[3],block[0]:block[2]]]=164
        keep(i,Image.fromarray(data),'wrist')
    return ids,crops
class Retrieve:
    def __init__(self,root):
        md=json.loads(Path(__file__).with_name('CHECKED.json').read_bytes())
        assert md['source']=='google/siglip2-base-patch16-224'
        self.revision=md['revision']
        self.processor=AutoProcessor.from_pretrained(root,local_files_only=True,trust_remote_code=False,use_fast=True)
        self.model=AutoModel.from_pretrained(root,local_files_only=True,trust_remote_code=False,use_safetensors=True).eval().requires_grad_(False)
    @torch.inference_mode()
    def score(self,texts,views,objects):
        ids,img=views_of(views,objects)
        phrasings=['a photo of a {}.','{}','a close-up photo of the {} on a table.']
        tokens=[p.format(word) for word in texts for p in phrasings]
        x=self.processor(text=tokens,images=img,return_tensors='pt',padding='max_length',truncation=True,max_length=64)
        out=self.model(**x)
        per=out.logits_per_image.numpy().reshape(len(img),len(texts),-1).mean(2)
        proposal=np.full((len(texts),len(objects),3),np.nan)
        for (k,v),z in zip(ids,per):proposal[:,k,['head','isolated','wrist'].index(v)]=z
        # One good view is enough to read the label. Use both overlapping head crops as one measurement.
        feats=proposal[:,:,:2].mean(2)
        joint=np.fmax(feats,proposal[:,:,2])
        score=.7*joint+.3*feats
        return score,proposal
    def resolve(self,request,views,pieces):
        words=list(request.targets)+[request.dest]
        if len(pieces)<len(words):return None
        score,probes=self.score(words,views,pieces)
        assert np.isfinite(score).all()
        a,b=linear_sum_assignment(-score)
        assert list(a)==list(range(len(words)))
        choice=score[a,b].sum()
        penalties=[]
        for j,k in enumerate(b):
            keep=score.copy()
            keep[j,k]=-1.e6
            r,c=linear_sum_assignment(-keep)
            penalties.append(float(choice-keep[r,c].sum()))
        report=dict(words=words,sources=b[:-1].tolist(),destination=int(b[-1]),gap=penalties,score=score.round(3).tolist(),
              per_view=[[[round(float(f),3) if np.isfinite(f) else None for f in view] for view in row] for row in probes])
        return report
