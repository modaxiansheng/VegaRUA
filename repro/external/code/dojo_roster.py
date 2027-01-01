"""Balanced layout roster. Each shard is exclusive to one named model and holds four scenes."""
import json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from live_roster import MODELS,ARMS
ROOT=Path(__file__).resolve().parents[1]
P=ROOT/'protocol'
TASKS=['stack_blocks_by_language','stack_blocks']
def make(t,b,e,dev=False):
    tag='dtry' if dev else 'dtower'
    return dict(id=f'{tag}-{t}-{b}-{e:02d}',task=TASKS[t],seed=b,ep=e,domain='dojo',split='native')
def manifest(dev):
    label='dtcheck' if dev else 'dtower'
    for model in MODELS:
        for t in range(2):
            if dev:
                name='do-'+('d' if not t else 'e')+'-'+model[0]
                yield name,dict(study=label,model=model,arms=['T0','V1','P0','X0'],
                               rows=[make(t,1,2,True)])
            else:
                for b in range(2):
                    for j in range(5):
                        rank=4*j+t+2*b
                        name=f'dtr-{model[0]}-{rank:02d}'
                        rows=[make(t,b,e) for e in range(5+j,25,5)]
                        yield name,dict(study=label,model=model,arms=ARMS,rows=rows)
def write():
    seen=set()
    for dev in [False,True]:
        for name,b in manifest(dev):
            p=P/(name+'.json')
            for r in b['rows']:
                k=(b['model'],r['task'],r['seed'],r['ep'])
                assert k not in seen and r['seed']<2
                seen.add(k)
            data=(json.dumps(b,separators=(',',':'),sort_keys=True)+'\n').encode()
            if p.exists():assert p.read_bytes()==data
            else:p.write_bytes(data)
    assert len(seen)==164
    other=json.loads((P/'roster.json').read_bytes())
    assert all(r['seed']==2 for run in other.values() for r in run if r['domain']=='dojo')
    for p in list(P.glob('pair-dojo*.json'))+list(P.glob('do-[abc]-*.json')):
        records=json.loads(p.read_bytes())
        if type(records)==dict:records=records['rows']
        assert not any(r['seed']<2 and r['ep']>=5 for r in records)
    print('80 paired layouts, 2 development layouts, no overlap with bank 2.')
if __name__=='__main__':write()
