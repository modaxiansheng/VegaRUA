"""Generate the OpenDrawer planner inputs."""
from pathlib import Path
import json,io,sys,base64,copy,hashlib,re,functools
import numpy as np
from PIL import Image
import rendering as rc
import questions as q
import many_bank as mb
import many_run as mr
def image(img):
    if isinstance(img,np.ndarray):img=Image.fromarray(img)
    return dict(type="image_url",image_url=dict(url=rc.data_uri(img)))
ARMS=q.ARMS
def entries(props):
    out=[]
    for r in props:
        x,y,z=r['xyz']
        out.append(dict(center_xyz=[round(float(v),5) for v in (-y,x,z)],centroid_rc=r['centroid_rc'],
                        height_m=round(r['height'],5),width_m=round(r['width'],5),score=r['support']))
    return out

def messages(instruction,options,rgb,masks,arm):
    assert arm in ARMS and len(options)==len(masks) and 2<=len(masks)<=5
    numbers=list(range(1,len(masks)+1))
    if arm.endswith('1') or arm=='X0':numbers[0],numbers[1]=2,1
    vision=[rc.marked(rgb,masks,numbers),rc.montage(rgb,masks,numbers)]
    prompt=(f'The robot has this instruction: "{instruction}" '
            'The image shows two views of the same cabinets, left camera followed by right camera. '
            'Choose the drawer handle to pull. A single grasp and pull will be executed on your chosen handle. '
            'The tool lists each handle once. Measured centers are in metres from the base (x right, y forward, z up). '
            'Pixel centroids are in row-column order from the top left of the combined image. The score counts supporting pixels.')
    query='drawer handle'
    report=dict(query=query,ambiguous=True,reason='several candidates fit the description.',candidates=options)
    assert mb.can_move(report)
    history=[dict(role='user',content=[dict(type='text',text=prompt),dict(type='picture',name='rgb')])]
    item=dict(history=history,report=report,instruction=instruction,camera='stereo',query=query,cell=1,
              plain='rgb',sizes=[list(x.size) for x in vision],pictures=['marked','crops'],moved_pictures=['marked','crops'],elapsed_s=0.,moves=True)
    pics=dict(rgb=Image.fromarray(rgb),marked=vision[0],crops=vision[1])
    def render(t):
        if t['type']=='text':return t
        return image(rc.fitted(rgb,t['size']) if t.get('size') else pics[t['name']])
    return [dict(role=m['role'],content=m['content'][0]['text'] if [t['type'] for t in m['content']]==['text']
            else [render(t) for t in m['content']]) for m in q.prompts(item,arm)]
