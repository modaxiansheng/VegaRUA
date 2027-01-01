"""Change to measured regions under a reconstruction of both label assignments, before any decision."""
import json,gzip,re
from pathlib import Path
import numpy as np
def counts(rows):
    assert len(rows)==len({r['id'] for r in rows})==471
    categories={'color':lambda r:r['dataset']=='blocks' and r['task']!='blocks_ranking_size',
           'size':lambda r:r['dataset']=='blocks' and r['task']=='blocks_ranking_size',
           'ordered':lambda r:r['task']=='stack_blocks_by_language','free':lambda r:r['task']=='stack_blocks'}
    out={}
    for j,keep in categories.items():
        g=[a for a in rows if keep(a)]
        ok=[a for a in g if a.get('conditions')]
        assert ok and all(2<=a['count']<=(4 if a['dataset']=='blocks' else 5) for a in ok)
        obs=[]
        for r in ok:
            assert [a['s'] for a in r['conditions']]==[0,1]
            assert all(0<=a['v']<=r['pixels'] and a['n']==0 and re.fullmatch('[a-f0-9]{64}',a['crops']) for a in r['conditions'])
            obs.append([a['v']/r['pixels'] for a in r['conditions']])
        out[j]=dict(starts=len(g),eligible=len(ok),mask_pixels=sum(a['pixels'] for a in ok),
           changed_mask_pixels=[sum(a['conditions'][i]['v'] for a in ok) for i in range(2)],
           new_mask_pixels=[sum(a['conditions'][i]['n'] for a in ok) for i in range(2)],
           omitted=[sum(a['conditions'][i]['omitted'] for a in ok) for i in range(2)],
           iqr=np.percentile(obs,[25,50,75],axis=0).tolist())
    assert sum(r['starts'] for r in out.values())==len(rows)
    return out
def load():return json.loads(gzip.decompress((Path(__file__).resolve().parent/'records/initial_pixels.json.gz').read_bytes()))
if __name__=='__main__':print(json.dumps(counts(load()),indent=2))
