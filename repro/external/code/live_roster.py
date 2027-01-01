"""Create fixed, non-overlapping RoboTwin starts. The file names carry no task names into the conversation."""
import json,hashlib
from pathlib import Path
P=Path(__file__).resolve().parents[1]/'protocol'
TASKS=['stack_blocks_two','stack_blocks_three','blocks_ranking_rgb','blocks_ranking_size']
MODELS=('qwen','gemma')
ARMS=['T0','T1','V0','V1','P0','P1','W0','X0']
def by_hash(x):return hashlib.sha256(('twin-live-v1/'+x['id']).encode()).hexdigest()
def manifest():
    for dev,number,shards,offset in [(True,1,1,8949600),(False,100,32,63980000)]:
        label='bcheck' if dev else 'blocks'
        rows=[dict(id=f'{label}-{i:02d}-{j:03d}',domain='twin',task=t,split='demo_clean',
                   ep=j,seed=offset+i*100+j) for i,t in enumerate(TASKS) for j in range(number)]
        assert len(set(e['seed'] for e in rows))==4*number
        rows.sort(key=by_hash)
        for model in MODELS:
            for rank in range(shards):
                name=f'{label}-{model[0]}-{rank:02d}'
                yield name,dict(model=model,study=label,rank=rank,size=shards,
                                arms=ARMS if not dev else ['X0','V0','P1'],rows=rows[rank::shards])
if __name__=='__main__':
    frozen=json.loads((P/'roster.json').read_bytes())
    earlier={row['seed'] for a in frozen.values() for row in a if row['domain']=='twin'}
    cases=set()
    for name,m in manifest():
        for e in m['rows']:
            assert e['seed'] not in earlier
            key=m['model'],e['seed']
            assert key not in cases
            cases.add(key)
        target=P/(name+'.json')
        raw=(json.dumps(m,sort_keys=True,separators=(',',':'))+'\n').encode()
        if target.exists():assert raw==target.read_bytes()
        else:target.write_bytes(raw)
    assert len(cases)==808
    print('400 pre-screen starts, two models, 32 disjoint partitions per model, eight conditions. Four other starts held for development.')
