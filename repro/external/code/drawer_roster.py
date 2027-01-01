"""Fixed, held-out RoboCasa365 starts. CPU trajectories and planner assignments are separate."""
from pathlib import Path
import json,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from live_roster import MODELS,ARMS
P=Path(__file__).resolve().parents[1]/'protocol'
def samples(dev):
    prefix,first,n=('icheck',92601712,2) if dev else ('rcg',79573000,120)
    return [dict(domain='casa',task='OpenDrawer',split='target',seed=first+i,study=prefix,id=f'{prefix}-{i:03d}') for i in range(n)]

def cpu(dev):
    records=samples(dev)
    jobs=2 if dev else 30
    tag='idev' if dev else 'rcg'
    for i in range(jobs):yield f'{tag}-a-{i:02d}',records[i::jobs]
def policy(dev):
    records=samples(dev)
    jobs=1 if dev else 4
    tag='idev' if dev else 'rcg'
    for m in MODELS:
        for i in range(jobs):
            yield f'{tag}-{m[0]}-{i:02d}',dict(rows=records[i::jobs],model=m,arms=ARMS)
def save():
    prev=set(r['seed'] for x in json.loads((P/'roster.json').read_bytes()).values() for r in x)
    for path in P.glob('handdev-*.json'):
        prev.update(t['seed'] for t in json.loads(path.read_bytes()))
    for dev in (True,False):
        for row in samples(dev):
            assert row['seed'] not in prev
            prev.add(row['seed'])
        for k,data in [*cpu(dev),*policy(dev)]:
            target=P/(k+'.json')
            raw=(json.dumps(data,sort_keys=True,separators=(',',':'))+'\n').encode()
            if target.is_file():assert raw==target.read_bytes()
            else:target.write_bytes(raw)
if __name__=='__main__':save()
