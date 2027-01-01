"""Descriptive coverage only. Shared labels do not imply identical simulators or permissions."""
from pathlib import Path
import json, sys, hashlib, collections, itertools
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from check_scale import loads, SUITES, VAR, truth

# Values are published rates with one decimal per 500-trial cell. Reconstruct integer counts exactly.
SPAR=(100.,100.,99.8,98.4)
K9D={
  'libero_goal': (90.6,98.8,99.4,93.,99.),
  'libero_spatial':(95.2,96.6,93.8,97.,94.6),
  'libero_10':(77.,82.6,95.2,84.4,91.),
  'libero_object':(98.6,100.,100.,100.,89.2)}
KORDER=('object','swap','lan','task','env')
FSUITES=('libero_spatial','libero_object','libero_10')
FORD=('swap','lan','task','object')
def extract(data):
    assert len(data)==12000 and SUITES==('libero_spatial','libero_object','libero_goal','libero_10')
    cell=collections.defaultdict(list)
    for r in data:
        cell[r['base'],r['variant']].append(r)
    assert set(cell)==set(itertools.product(SUITES,VAR))
    for u,rows in cell.items():
        assert len(rows)==500
        assert {(r['task'],r['seed']) for r in rows}==set(itertools.product(range(10),range(50)))
    def report(z):
        a=len(z);m=sum(1 for t in z if not t['measured'])
        assert all(0<=t['finish']<=t.get('at_end',0)<=t['native']<=1 for t in z)
        assert not any(t['native'] and not t['measured'] for t in z)
        return dict(assigned=a,missing=m,reused=sum(t['reused'] for t in z),
                    native=sum(t['native'] for t in z),final=sum(t.get('at_end',0) for t in z),finish=sum(t['finish'] for t in z))
    def block(systems,keys,official,maxseed):
        assert len(keys)==len(set(keys))
        rows=[[v for v in cell[k] if v['seed']<maxseed] for k in keys]
        observed=report(sum(rows,[]))
        assert observed['assigned']==len(keys)*10*maxseed
        for method in systems.values():
            assert len(method)==len(keys) and all(type(x)==int and 0<=x<=10*maxseed for x in method)
        return dict(source=official,vectors=[dict(base=k,change=variant,**report(r)) for (k,variant),r in zip(keys,rows)],
                    aggregate=observed,published={s:dict(counts=vec,complete=sum(vec),assigned=len(keys)*10*maxseed) for s,vec in systems.items()})
    def counts(p):
        assert all(round(5*x)==5*x for x in p)
        return [round(x*5) for x in p]
    a=block({'SPAR-9B Fast':counts(SPAR)},[(k,'lib') for k in SUITES],'https://arxiv.org/pdf/2612.22941v2#page=14',50)
    b=block({'K9D-v2':counts([x for k in SUITES for x in K9D[k]])},list(itertools.product(SUITES,KORDER)),'https://arxiv.org/pdf/2612.08663v1#page=8',50)
    c=block({'Free-RUA Qwen3.8-27B':[13,20,9],'Free-RUA InternVL3.5-14B':[11,19,4]},
            [(k,'lib') for k in FSUITES],'https://arxiv.org/pdf/2612.32974v1#page=3',2)
    d=block({'Free-RUA Qwen3.8-27B':[20,18,17,12],'Free-RUA InternVL3.5-14B':[18,18,17,11]},
            [('libero_object',v) for v in FORD],'https://arxiv.org/pdf/2612.32974v1#page=5',2)
    assert [list(z['published'].values())[0]['complete'] for z in (a,b,c,d)]==[1991,9380,42,67]
    assert [z['aggregate']['reused'] for z in (a,b,c,d)]==[0,800,0,80]
    assert [z['aggregate']['assigned'] for z in (a,b,c,d)]==[2000,10000,60,80]
    return dict(standard=a,pro=b,standard_small=c,pro_object=d)
def main():
    inv=json.loads((HERE/'inventory.json').read_text())
    source=HERE/'records.jsonl.gz'
    assert inv['new']==11200 and len(inv['release_sha256'])==64
    assert hashlib.sha256(source.read_bytes()).hexdigest()==inv['files'][source.name]
    data=loads(source)
    truth(data,loads(HERE.parent/'closed/pro.jsonl.gz'))
    v=extract(data)
    print(json.dumps(v,sort_keys=True,indent=1))
if __name__=='__main__':
    assert __debug__
    main()
