"""Render all control variants locally with invented inputs. No data or credentials required."""
from pathlib import Path
import argparse,json,io,base64,sys,tempfile,hashlib
import numpy as np
from PIL import Image
sys.path.insert(0,str(Path(__file__).resolve().parent))
import questions as q
import many_run as mr
import block_prompt,drawer_prompt

def sample():
    rgb=np.full((256,512,3),157,np.uint8)
    masks=np.zeros((2,256,512),bool)
    masks[0,78:104,34:99]=True
    masks[1,111:146,333:408]=True
    rgb[masks[0]]=[178,44,56]
    rgb[masks[1]]=[11,148,61]
    props=[dict(center_xyz=[.14,-.15,.26],centroid_rc=[90,66],score=.811),
           dict(center_xyz=[-.11,-.16,.32],centroid_rc=[128,370],score=.644)]
    return rgb,masks,props

def choices(tmp):
    rgb,masks,props=sample()
    instruction='Build a stack with the green block below the red one.'
    observed=dict(rgb=rgb)
    desc=dict(id='fixture00',camera='head',instruction=instruction)
    def put(image):
        data=q.png(image)
        key=hashlib.sha256(data).hexdigest()
        (tmp/(key+'.png')).write_bytes(data)
        return key
    item=q.item(desc,observed,dict(query='block',candidates=props),masks,put,1)
    vision=mr.Pictures(tmp)
    for field,arms in [('fixed',q.ARMS),('cutout',q.REF)]:
        for a in arms:
            msg=vision.filled(q.prompts(item,a,field=='cutout'))
            yield field,a,msg
    def encode(img):return base64.b64encode(q.png(Image.fromarray(img))).decode()
    for d in ('twin','dojo'):
        args=dict(instruction=instruction,rgb=encode(rgb),masks=[encode(255*k.astype('uint8')) for k in masks],
                  mode='stack',placed=0,note='',options=props,turn=0)
        if d=='dojo':args.update(camera='cam_head')
        for a in q.ARMS:yield d,a,block_prompt.messages(dict(**args,arm=a))
    handles=[dict(xyz=[.5,y,.11],width=.142,height=.019,support=20-j,centroid_rc=p['centroid_rc'])
                 for j,(p,y) in enumerate(zip(props,[-.233,.215]))]
    for a in q.ARMS:yield 'drawer',a,drawer_prompt.messages('Open the left drawer.',drawer_prompt.entries(handles),rgb,masks,a)

def render(out=None):
    versions={}
    imgs={}; reports={}
    with tempfile.TemporaryDirectory() as d:
        for domain,arm,msg in choices(Path(d)):
            assert [t['role'] for t in msg]==['user','assistant','user']
            key=domain+'-'+arm
            assert key not in versions
            raw=json.dumps(msg,ensure_ascii=False,separators=(',',':'),sort_keys=True).encode()
            assert b'fixture00' not in raw and b'grounding' in raw
            versions[key]=hashlib.sha256(raw).hexdigest()
            if out:(out/(key+'.json')).write_bytes(raw)
            content=msg[-1]['content']
            labels=json.loads(content[0]['text'])['stdout']
            reports[domain,arm]=labels
            imgs[domain,arm]=[e['image_url']['url'] for e in content if e['type']=='image_url']
    assert len(versions)==37
    for d in ('twin','dojo','drawer','fixed','cutout'):
        assert reports[d,'X0']==reports[d,'V0']==reports[d,'T0']==reports[d,'P0']
        assert not imgs[d,'T0'] and not imgs[d,'W0']
        assert len(imgs[d,'V0'])==len(imgs[d,'X0'])==len(imgs[d,'P0'])==2
        assert imgs[d,'V0']!=imgs[d,'X0']!=imgs[d,'P0']
        def sizes(a):
            return [Image.open(io.BytesIO(base64.b64decode(s.split(',')[1]))).size for s in imgs[d,a]]
        assert sizes('V0')==sizes('P0')==sizes('X0')
        if d!='cutout':
            assert reports[d,'P1']==reports[d,'V1']==reports[d,'T1']!=reports[d,'V0']
            assert imgs[d,'X0']==imgs[d,'V1']
            assert imgs[d,'P0']==imgs[d,'P1']
    assert mr.parse("pose.grounding['candidates'][1]",2)==1
    assert mr.parse("pose.grounding['candidates'][2]",2) is None
    assert mr.parse("pose.grounding['candidates'][1].",2) is None
    assert mr.parse("pose.grounding['candidates'][1]",2,'length') is None
    return versions

if __name__=='__main__':
    assert __debug__
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path)
    p.add_argument('--hashes',action='store_true')
    opt=p.parse_args()
    if opt.out:opt.out.mkdir()
    versions=render(opt.out)
    print(json.dumps(versions,sort_keys=True,indent=1) if opt.hashes else 'Verified 37 synthetic message variants.')
