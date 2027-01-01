"""Offline evaluator. Neither the simulator client nor the policy imports this module."""
import json,hashlib,re
from pathlib import Path
import numpy as np

COLOR={1:'blue',2:'green',3:'red',7:'yellow',8:'orange',9:'cyan'}
def decode(path,row):
    raw=path.read_bytes()
    layout=json.loads(raw)
    blocks=[t for ts in layout['Rigid'].values() for t in ts if (t.get('label') or '').startswith('block_')]
    blocks.sort(key=lambda t:t['label'])
    assert [t['label'] for t in blocks]==['block_0','block_1','block_2']
    pos=np.array([t['default_pos'] for t in blocks],dtype=float)
    assert pos.shape==(3,3) and np.isfinite(pos).all()
    out=dict(position=pos.tolist(),sha=hashlib.sha256(raw).hexdigest())
    if row['task']=='stack_blocks_by_language':
        out['ordered']=[COLOR[int(t['category_idx'])] for t in blocks]
    else:assert row['task']=='stack_blocks'
    return out

def label(ref,xyz,instruction):
    if 'ordered' in ref:
        s=', '.join(ref['ordered'][:2])+', and '+ref['ordered'][2]
        assert s in instruction
    pos=np.asarray(ref['position'])
    out=[]
    for pt in xyz:
        d=np.linalg.norm(pos-pt,axis=1)
        best,second,_=np.argsort(d)
        out.append(int(best) if d[best]<=.012 and d[second]>.025 else None)
    return [j if j is not None and out.count(j)==1 else None for j in out]
