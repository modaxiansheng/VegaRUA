"""Replay specified estimators on the small scored records; no simulator, GPU or download."""
from pathlib import Path
import json,sys,csv,hashlib,gzip,collections
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path[:0]=[str(ROOT),str(ROOT/'code')]
from independent import load,compare,DOMAINS,POLICIES,SETTINGS
import estimate,physical_effects,dojo_effects,drawer_effects

def same(a,b,where=''):
    if isinstance(a,dict):
        assert set(a)==set(b),(where,set(a)^set(b))
        for k in a:same(a[k],b[k],where+'/'+str(k))
    elif isinstance(a,list):
        assert len(a)==len(b)
        for i,(v,w) in enumerate(zip(a,b)):same(v,w,where+'/'+str(i))
    elif isinstance(a,float):compare(a,b)
    else:assert a==b,(where,a,b)

def normalize(t):return json.loads(json.dumps(t,allow_nan=False))

def census(path):
    with path.open() as f:catalog=list(csv.DictReader(f))
    assert len(catalog)==len({r['id'] for r in catalog})==1848
    assert len({(r['domain'],r['task'],r['seed'],r['ep']) for r in catalog})==1848
    assert len({r['source_rgb'] for r in catalog if r['source_rgb']})==1629
    ref=load(ROOT/'reference/census.json')
    output={}
    for d in DOMAINS:
        data=[x for x in catalog if x['domain']==d]
        kept=[x for x in data if x['stage'] in ('specific','generic')]
        check=ref[d]
        assert collections.Counter(r['stage'] for r in data)==check['statuses']
        assert len(kept)==check['eligible'] and len(data)==check['scheduled']
        assert len(set(r['group'] for r in kept))==check['represented']
        assert len(set(r['task'] for r in kept))==check['covered']
        assert len({r['source_rgb'] for r in data if r['source_rgb']})==check['retained']
        output[d]={r['id']:r for r in kept}
    return output

def verify_fields(study,records):
    if study=='x3':
        tests=census(ROOT/'records/census.csv')
        n=0
        for d,data in records.items():
            assert {r['id'] for r in data}==set(tests[d])
            for r in data:
                src=tests[d][r['id']]
                assert r['group']==src['group'] and r['task']==src['task'] and r['specific']==(src['stage']=='specific')
                assert r['expert'] in ([0,1,None] if d=='twin' else [None]) and r['icon_target'] in (0,1)
                for m in POLICIES:
                    for f,num,arms in [('native',5,SETTINGS),('ref',1,estimate.REFERENCE)]:
                        assert len(r[f][m])==num
                        for draws in r[f][m]:
                            assert set(arms)==set(draws) and set(draws.values())<={None,0,1}
                            n+=len(draws)
        assert n==129600
        return
    for r in records:
        if study=='dtower' and r['gaps']:continue
        data=r['decisions']
        assert set(data)==set(POLICIES)
        for m in POLICIES:
            assert set(data[m])==set(SETTINGS)
            for a,v in data[m].items():
                assert v['native'] in (0,1) and (v['selected'] is None or 0<=v['selected']<len(r['mapping']))
                assert v['ticks']>=0 and v['calls']>=0 and v['transfers']>=0
                if study=='rcg':
                    t=r['table']
                    choice=drawer_effects.physical(v['index'],a,len(t))
                    assert v==dict(index=v['index'],**drawer_effects.action(choice,t))
        if study=='rcg':
            t=r['table']
            direction=drawer_effects.direction('Open the '+r['side']+' drawer.',
                        [dict(xyz=[0,y,0]) for y in r['y_left']])
            for k,v in [('rank',0 if t else None),('direction',direction)]:
                assert r['baselines'][k]==drawer_effects.action(v,t)
            for endpoint,key in [('final','native'),('ever','ever')]:
                assert r['baselines']['ceiling'][key]==int(any(z[endpoint] for z in t))
        if study=='blocks':assert r['task'] in physical_effects.TASKS

def run():
    for study in ('x3','blocks','dtower','rcg'):
        records=load(ROOT/'records'/(study+'.json.gz'))
        verify_fields(study,records)
        if study=='x3':
            result=estimate.summarize(records)
        elif study=='blocks':
            result=physical_effects.summarize(records)
        elif study=='dtower':
            result=dojo_effects.summarize([r for r in records if not r['gaps']])
        else:
            result=drawer_effects.summarize([r for r in records if r['first']])
        target=load(ROOT/'reference'/(study+'.json'))
        same(normalize(result),target)
        print('Verified '+study,flush=True)
if __name__=='__main__':
    assert __debug__
    run()
