"""X3. Fixed questions in the established bank format. No labels, step rewards or task IDs enter the context."""
from __future__ import annotations
import hashlib,json,io,re,math,copy
from pathlib import Path
import numpy as np
from PIL import Image,ImageOps
import many_bank as mb
import many_run as mr
import rendering as rc

ARMS=('T0','T1','V0','V1','P0','P1','W0','X0')
REF=('T0','V0','P0','W0','X0')
SAMPLES=5
QUERY=('A robot has this task instruction:\n"{task}"\n'
       'Name the general object category of the first thing the robot itself should touch, move or operate. '
       'Answer with a singular English noun or short noun phrase, with no color, location, size, number, '
       'articles or explanation. If unspecified, answer object.')
REF_TASK='Select the object in the first scene that matches the separate unlabelled cutout.'
def stamp(x):return hashlib.sha256(x).hexdigest()
def key_of(s):return stamp(s.encode('utf-8'))
def noun(answer):
    v=(answer or '').strip().strip('."\' ').lower()
    v=re.sub(r'^(a|an|the) +','',v)
    return v if re.fullmatch(r'[a-z][a-z-]*(?: [a-z][a-z-]*){0,3}',v) and len(v)<=54 else 'object'

def geometry(depth,K,mask,score):
    """Observed surface centre in the camera frame. Raw mask centroids are always present."""
    r,c=np.nonzero(mask)
    z=depth[r,c].astype(float)
    ok=np.isfinite(z)&(z>0)
    if min(len(r),int(ok.sum()))<20 or ok.mean()<.5:return None
    u=np.column_stack([c[ok],r[ok],np.ones(ok.sum())])
    points=(u@np.linalg.inv(K).T)*z[ok,None]
    mid=np.median(points,axis=0)
    return dict(center_xyz=np.round(mid,5).tolist(),centroid_rc=[round(float(r.mean()),1),round(float(c.mean()),1)],
                score=round(float(score),6))

def distinct(mask,other):
    # Permit small occlusions, reject nested and near-duplicate masks.
    common=np.count_nonzero(mask & other)
    return common<=.20*min(mask.sum(),other.sum())

def proposals(sam,obs,query):
    """Use exactly one text prompt for each reported pair, never combine scores from different prompts."""
    rgb=obs['rgb']
    counts=[]
    for word in dict.fromkeys([query,'object']):
        candidates=sam.segment_many(rgb,text_prompt=word,min_score=.2)
        counts.append([word,len(candidates)])
        retained=[]
        for item in candidates:
            mask=np.asarray(item.mask,dtype=bool)
            assert mask.shape==rgb.shape[:2] and .2<=item.score<=1
            if not max(32,math.ceil(.0003*mask.size))<=mask.sum()<=mask.size*.35:continue
            if any(not distinct(mask,old) for old,_ in retained):continue
            g=geometry(obs['depth'],obs['K'],mask,item.score)
            if g is None:continue
            retained.append((mask,g))
            if len(retained)==2:
                assert retained[0][1]['score']>=retained[1][1]['score']
                return dict(calls=counts,query=word,specific=word!='object',candidates=[g for _,g in retained]),np.stack([m for m,_ in retained])
    return dict(calls=counts,candidates=[]),None

def png(im):
    s=io.BytesIO()
    im.save(s,format='PNG')
    return s.getvalue()

def target_icon(rgb,mask):
    r,c=np.nonzero(mask)
    part=np.where(mask[...,None],rgb,np.uint8(128))[r.min():r.max()+1,c.min():c.max()+1]
    return ImageOps.pad(Image.fromarray(part),(144,144),method=Image.Resampling.BICUBIC,color=(128,128,128))

def item(meta,obs,props,masks,put,target):
    a,b=masks
    rgb=obs['rgb']
    task=meta['instruction']
    assert target in (0,1)
    assert distinct(a,b) and a.any() and b.any()
    scene=Image.fromarray(rgb)
    plain=put(scene)
    q=props['query']
    camera=meta['camera']
    native=dict(role='user',content=[dict(type='text',text='You are planning one step of a robot task. The instruction is: "'+task+'"\n'
                'The image is the initial camera view. In a locate report, center_xyz is the surface center in metres in the camera frame '
                '(x right, y down, z forward) and centroid_rc gives pixel row and column from top left.'),
                dict(type='picture',name=plain)])
    report=dict(query=q,ambiguous=True,reason='several candidates fit the description.',candidates=props['candidates'])
    assert mb.can_move(report)
    pics=[]
    for numbering in ((1,2),(2,1)):
        ims=[rc.marked(rgb,[a,b],numbering),rc.montage(rgb,[a,b],numbering)]
        pics.append([put(p) for p in ims])
    assert all(x!=y for x,y in zip(*pics)), 'marking did not separate the proposals'
    sizes=[list(p.size) for p in ims]
    ico=put(target_icon(rgb,masks[target]))
    return dict(id=meta['id'],instruction=task,query=q,camera=camera,cell=1,elapsed_s=0.,report=report,
                history=[native],pictures=pics[0],moved_pictures=pics[1],plain=plain,sizes=sizes,moves=True,icon=ico)

def prompts(it,arm,ref=False):
    assert arm in (REF if ref else ARMS)
    o=copy.deepcopy(it)
    if ref:
        o['instruction']=REF_TASK
        content=o['history'][0]['content']
        content[0]['text']=content[0]['text'].replace(it['instruction'],REF_TASK)
        content+=[dict(type='text',text='Unlabelled cutout of the requested object:'),dict(type='picture',name=it['icon'])]
    if arm=='X0':
        # Inconsistent binding. All text, ranks, pose, scores and pixel count stay at V0.
        o['pictures']=o['moved_pictures']
    if arm=='P1':o['report']=mb.moved(o['report'])
    return mb.messages(o,{'T0':'text','V0':'show','W0':'text_warn','X0':'show',
                          'T1':'text_moved','V1':'show_moved','P0':'text_plain','P1':'text_plain'}[arm])

def jobs(ident):
    result=[]
    for ref,arms,n in ((False,ARMS,SAMPLES),(True,REF,1)):
        for k in range(n):
            seed=mr.seed_of('x3-'+('ref-' if ref else 'native-')+ident,k)
            for arm in arms:
                result.append((ref,k,arm,seed))
    # Counterbalance carryover within a slot. Each request is stateless and supplies its full context.
    # Keep the five seeds next to each other for prefix reuse, as in the original five-model bank.
    return sorted(result,key=lambda r:(key_of(f'x3-job-v1/{ident}/{int(r[0])}/{r[2]}'),r[1]))

def target_map(ids):
    # Balance the icon target within every task before running a model.
    groups={}
    for i in ids:groups.setdefault(i.rsplit('-',1)[0],[]).append(i)
    return {i:(j+int(key_of('x3-side/'+group),16))%2 for group,order in groups.items()
            for j,i in enumerate(sorted(order,key=lambda v:key_of('x3-target/'+v)))}
