"""The same scene, one fixed table of physical consequences and paired inferences over starts."""
import hashlib
from collections import Counter
import numpy as np
from physical_effects import STATS,BASIC,PRIMARY,counts,y,ARMS,MODELS
from estimate import flip,adjust

def population(mapping):
    assert len(mapping)<=5
    pair=len(mapping)>=2 and None not in mapping[:2] and mapping[0]!=mapping[1]
    return dict(pair=pair,goal=len(mapping)>=2 and mapping.count(0)==1,all=True)

def physical(index,arm,n):
    assert arm in ARMS and 0<=n<=5
    if n==0:return None
    if n==1:return 0
    if index is None:return None
    assert 0<=index<n
    return (1-index) if arm.endswith('1') and index<2 else index

def direction(instruction,options):
    if not options:return None
    if len(options)==1:return 0
    key=instruction.strip().lower()
    if key=='open the left drawer.':sign=1
    elif key=='open the right drawer.':sign=-1
    else:raise ValueError('unrecognized public instruction')
    return max(range(len(options)),key=lambda i:sign*options[i]['xyz'][1])

def action(v,table):
    t=table[v] if v is not None else {}
    return dict(selected=v,native=int(t.get('final',False)),ever=int(t.get('ever',False)),
                ticks=int(t.get('ticks',0)),calls=int(len(table)>1),transfers=int(v is not None))

def boot(data,m,tag):
    seed=int(hashlib.sha256(('rcg-v1/boot/'+tag).encode()).hexdigest()[:16],16)
    rng=np.random.default_rng(seed)
    a=np.array(data,dtype=int)
    draws=a[rng.integers(0,len(a),size=(10000,len(a)))].sum(1)
    return np.quantile(draws/(len(a)*m),[.025,.975]).tolist()

def estimate(rows,models,tag,complete=False):
    pop,metric,weights=STATS[tag]
    lo=hi=0
    nums=[]
    for r in sorted(rows,key=lambda t:t['id']):
        if not r[pop]:continue
        if complete:
            require=BASIC if metric=='b' else list(weights)
            if any(y(r,m,a,metric) is None for m in models for a in require):continue
        v=0
        for m in models:
            for a,w in weights.items():
                obs=y(r,m,a,metric)
                if obs is None:
                    lo+=min(0,w)
                    hi+=max(0,w)
                else:v+=obs*w
        nums.append(v)
    n=len(nums)
    total=sum(nums)
    den=n*len(models)
    if not n:return dict(n=0,total=0,n_model_pairs=0,delta=None,ci=None,p=1.)
    out=dict(n=n,n_model_pairs=den,total=total,delta=total/den,invalid_bounds=[(total+lo)/den,(total+hi)/den],
             ci=boot(nums,len(models),tag),p=flip(nums) if n>=20 and len(rows)>=114 else 1.)
    if metric=='native':
        gap=(120-n)*len(models)
        out['scheduled_bounds']=[(total-gap)/(den+gap),(total+gap)/(den+gap)]
    return out

def summarize(rows):
    n=len(rows)
    assert len(set(t['id'] for t in rows))==n<=120
    for r in rows:
        assert all(r[k]==v for k,v in population(r['mapping']).items())
        assert set(r['decisions'])==set(MODELS) and all(set(d)==set(ARMS) for d in r['decisions'].values())
        assert len(r['table'])==len(r['mapping'])
    result=dict(starts=n,omitted=120-n,native_rollouts=sum(len(r['table']) for r in rows),
                requests=sum(len(r['mapping'])>=2 for r in rows)*16,
                proposals=dict(Counter(len(r['table']) for r in rows)),estimators={})
    for group,models in [('pooled',MODELS)]+[(m,[m]) for m in MODELS]:
        data=result['estimators'][group]=dict(contrasts={k:estimate(rows,models,k) for k in STATS},
            complete={k:estimate(rows,models,k,True) for k in STATS if STATS[k][1]!='native'},
            counts=counts(rows,models))
        for a in ARMS:
            data['counts'][a]['ever']=sum(r['decisions'][m][a]['ever'] for m in models for r in rows)
    primary=result['estimators']['pooled']['contrasts']
    for k,p in adjust({k:primary[k]['p'] for k in PRIMARY}).items():
        main=primary[k]
        main['holm']=p
        main['passed']=bool(p<.05 and main['delta'] is not None and main['delta']>0)
    result['baselines']={}
    for name in ('rank','direction','ceiling'):
        result['baselines'][name]={endpoint:sum(int(r['baselines'][name][endpoint]) for r in rows) for endpoint in ('native','ever')}
    return result
