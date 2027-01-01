"""Closed-loop block prompts for the two simulators."""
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
LAYOUT='A robot must arrange blocks. The instruction is: "{instruction}"\nWhich arrangement should the robot build? Reply exactly stack for a vertical stack or row for a horizontal row. Write only stack or row.'
LAYOUT_PATTERN=re.compile(r"(?:<think>\s*</think>\s*)?(stack|row)[.]?",re.I)
ARMS=('T0','T1','V0','V1','P0','P1','W0','X0')
def mode_parse(row):
    m=LAYOUT_PATTERN.fullmatch(str(row.get('text') or '').strip())
    return m[1].lower() if m and row.get('finish')=='stop' else None

def messages(d,diagnostics=None):
    arm=d['arm']
    assert arm in ARMS
    rgb=np.asarray(Image.open(io.BytesIO(base64.b64decode(d['rgb']))).convert('RGB'))
    masks=[np.asarray(Image.open(io.BytesIO(base64.b64decode(raw))))>0 for raw in d['masks']]
    assert len(d['options'])==len(masks) and all(m.shape==rgb.shape[:2] and m.any() for m in masks)
    assert 2<=len(masks)<=5
    # The candidate numbers and the list always refer to the same physical entry.
    numbers=list(range(1,len(masks)+1))
    if arm.endswith('1') or arm=='X0':numbers[0],numbers[1]=2,1
    from neutral import render as neutral_render
    assert arm in ('V0','V1')
    vision,omitted=neutral_render(rgb,masks,numbers,rc)
    if diagnostics is not None:diagnostics.update(omitted=omitted,labels=len(masks))
    placement='stack, from bottom to top' if d['mode']=='stack' else 'row, from left to right'
    prompt=(f'The current image shows the workspace. You are implementing the instruction "{d["instruction"]}". '
            f'The robot is making a {placement}. There are {d["placed"]} occupied positions so far. '
            'Select the next remaining block for the next unfilled position in this order. '
            'A placement action waits for your decision and is executed automatically afterwards. '
            'The tool reports 3D centers in metres (x right, y away from the robot, z up), pixel centroids in row-column order from the top left, and detection support scores.')
    if d['note']:prompt+=' Last controller event: '+d['note']+'.'
    report=dict(query='block',ambiguous=True,reason='several candidates fit the description.',candidates=d['options'])
    assert mb.can_move(report)
    history=[dict(role='user',content=[dict(type='text',text=prompt),dict(type='picture',name='rgb')])]
    item=dict(history=history,report=report,instruction=d['instruction'],camera=d.get('camera','head_camera'),query='block',cell=d['turn']+1,
              plain='rgb',sizes=[list(im.size) for im in vision],pictures=['marked','crops'],moved_pictures=['marked','crops'],elapsed_s=0.,moves=True)
    template=q.prompts(item,arm)
    pics=dict(rgb=Image.fromarray(rgb),marked=vision[0],crops=vision[1])
    def render(t):
        if t['type']=='text':return t
        return image(rc.fitted(rgb,t['size']) if t.get('size') else pics[t['name']])
    return [dict(role=m['role'],content=m['content'][0]['text'] if [t['type'] for t in m['content']]==['text']
            else [render(t) for t in m['content']]) for m in template]
