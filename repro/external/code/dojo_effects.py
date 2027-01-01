"""Paired inference conditional on named tasks and checkpoints, stratified by layout bank."""
from collections import Counter,defaultdict
import hashlib,math
import numpy as np
from physical_effects import STATS,BASIC,PRIMARY,y,counts
from estimate import adjust,flip
from dojo_roster import TASKS,MODELS,ARMS

def boot(series,den,tag):
    seed=int(hashlib.sha256(('dtower/boot/'+tag).encode()).hexdigest()[:16],16)
    rng=np.random.default_rng(seed)
    draws=np.zeros(10000,dtype=int)
    for k,v in sorted(series.items()):
        a=np.asarray(v,dtype=int)
        draws+=a[rng.integers(0,len(a),size=(10000,len(a)))].sum(axis=1)
    return np.quantile(draws/den,[.025,.975]).tolist()

def estimate(rows,models,tag,complete=False):
    eligible,metric,weights=STATS[tag]
    lo=hi=0
    groups=defaultdict(list)
    for row in sorted(rows,key=lambda z:z['id']):
        if not row[eligible]:continue
        if complete:
            arms=BASIC if metric=='b' else list(weights)
            if any(y(row,m,a,metric) is None for m in models for a in arms):continue
        total=0
        for m in models:
            for a,w in weights.items():
                value=y(row,m,a,metric)
                if value is None:
                    lo+=min(w,0)
                    hi+=max(w,0)
                else:total+=w*value
        groups[row['bank']].append(total)
    nums=[d for a in groups.values() for d in a]
    n=len(nums)
    if not n:return dict(n=0,banks=0,n_model_pairs=0,delta=None,ci=None,total=0,p=1.)
    denom=n*len(models)
    whole=sum(nums)
    out=dict(n=n,banks=len(groups),n_model_pairs=denom,delta=whole/denom,ci=boot(groups,denom,tag),total=whole,
             invalid_bounds=[(whole+lo)/denom,(whole+hi)/denom],
             p=flip(nums) if n>=20 and len(groups)==2 and len(rows)>=36 else 1.)
    if metric=='native':
        gap=(40-n)*len(models)
        out['scheduled_bounds']=[(whole-gap)/(40*len(models)),(whole+gap)/(40*len(models))]
    return out

def summarize(rows):
    assert len(set(r['id'] for r in rows))==len(rows)
    out={}
    for j,task in enumerate(TASKS):
        data=[r for r in rows if r['task']==task]
        assert len(data)<=40 and all(r['bank'] in (0,1) for r in data)
        for r in data:
            assert set(r['decisions'])==set(MODELS) and all(set(v)==set(ARMS) for v in r['decisions'].values())
            assert j==0 or not r['goal']
        keys=[k for k in STATS if j==0 or STATS[k][0]!='goal']
        s=out[task]=dict(starts=len(data),excluded=40-len(data),estimators={})
        for name,models in [('pooled',MODELS)]+[(m,[m]) for m in MODELS]:
            s['estimators'][name]=dict(contrasts={k:estimate(data,models,k) for k in keys},
                                        complete={k:estimate(data,models,k,True) for k in keys if STATS[k][1]!='native'},
                                        counts=counts(data,models))
        if j==0:
            prim=s['estimators']['pooled']['contrasts']
            for name,p in adjust({k:prim[k]['p'] for k in PRIMARY}).items():
                prim[name]['holm']=p
                prim[name]['passed']=bool(p<.05 and prim[name]['delta'] is not None and prim[name]['delta']>0)
    return dict(total=len(rows),paired_rollouts=len(rows)*16,tasks=out)
