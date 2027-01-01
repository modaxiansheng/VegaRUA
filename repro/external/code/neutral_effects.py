"""Additional display controls. One sign per start, both models kept together."""
import numpy as np
from collections import defaultdict
from estimate import adjust,flip
from physical_effects import y,boot
from live_roster import MODELS,TASKS,ARMS
from dojo_roster import TASKS as DT
STRICT=('T0','T1','P0','P1','V0','V1','N0','N1')
STATS={
    'BN':('pair','b',dict(T1=1,T0=-1,N1=-1,N0=1)),
    'CN':('goal','target',dict(N0=1,W0=-1)),
    'UN':('all','native',dict(N0=1,T0=-1)),
    'BN-B':('pair','b',dict(V1=1,V0=-1,N1=-1,N0=1)),
    'CN-C':('goal','target',dict(N0=1,V0=-1)),
    'UN-U':('all','native',dict(N0=1,V0=-1)),
    'P-gap':('pair','b',dict(P1=1,P0=-1,N1=-1,N0=1)),
    'UN-P':('all','native',dict(N0=1,P0=-1)),
    'D-N':('pair','b',dict(N1=1,N0=-1)),
    'A':('pair','b',dict(T1=1,T0=-1)),
    'B':('pair','b',dict(T1=1,T0=-1,V1=-1,V0=1)),
    'C':('goal','target',dict(V0=1,W0=-1)),
    'U':('all','native',dict(V0=1,T0=-1)),
}
TESTS=list(STATS)[:6]

def join(old,new,domain):
    a={r['id']:r for r in old}; b={r['id']:r for r in new}
    assert len(a)==len(old) and len(b)==len(new)
    if domain=='ntwin':assert set(a)==set(b)
    allkeys=set(a)|set(b)
    rows=[]; missing={}; marks=lost=requests=0
    for k in sorted(allkeys):
        if k in b:
            for d in b[k]['decisions'].values():
                for case in d.values():
                    marks+=case['labels'];lost+=case['omitted'];requests+=case['calls']
        if k not in a or k not in b or a[k].get('gaps') or b[k].get('gaps'):
            assert domain=='ndojo'
            missing[k]=dict(base=a.get(k,{}).get('gaps','all'),outline=b.get(k,{}).get('gaps','all'))
            continue
        o,z=a[k],b[k]
        for q in ('task','mapping','pair','goal','all','bank','ep','layout'):
            assert o.get(q)==z.get(q)
        d={}
        for m in MODELS:
            assert set(o['decisions'][m])==set(ARMS) and set(z['decisions'][m])=={'V0','V1'}
            d[m]={**o['decisions'][m],**{'N'+j:z['decisions'][m]['V'+j] for j in '01'}}
        rows.append(dict(o,decisions=d))
    return rows,dict(paired=len(rows),missing=missing,labels=marks,omitted=lost,requests=requests)

def estimate(rows,models,tag,key,strict=False,primary=False):
    eligible,metric,weights=STATS[key]
    groups=defaultdict(list)
    total=lo=hi=0
    dojo=tag in ('ordered','free')
    for r in rows:
        if not r[eligible]:continue
        if strict:
            assert metric=='b'
            if any(r['decisions'][m][j]['selected'] is None for j in STRICT for m in MODELS):continue
        v=0
        for m in models:
            for a,w in weights.items():
                choice=y(r,m,a,metric)
                if choice is None:lo+=min(w,0);hi+=max(w,0)
                else:v+=w*choice
        groups[r['bank' if dojo else 'task']].append(v)
        total+=v
    nums=[i for g in groups.values() for i in g]
    n=len(nums);denom=n*len(models)
    ok=n>=20 and len(groups)>=2 and (not dojo or len(rows)>=36)
    result=dict(n=n,denom=denom,groups=len(groups),delta=None,ci=None,total=total)
    if n:
        result.update(delta=total/denom,bounds=[(total+lo)/denom,(total+hi)/denom],
                      ci=boot(groups,denom,'N-only/'+tag+'/'+key+'/'+str(int(strict))))
    if primary:result.update(support=ok,p=flip(nums) if ok else 1.)
    return result

def analyze(by):
    families={}
    main={}
    for tag,rows in by.items():
        result=families[tag]=dict(starts=len(rows),models={})
        for label,models in [('pooled',MODELS)]+[(m,[m]) for m in MODELS]:
            metrics={}; strict={}
            for key,(population,measure,_) in STATS.items():
                if tag=='free' and population=='goal':continue
                primary=tag in ('ordered','color') and label=='pooled' and key in TESTS
                metrics[key]=estimate(rows,models,tag,key,primary=primary)
                if primary:main[tag+'/'+key]=metrics[key]
                if measure=='b':strict[key]=estimate(rows,models,tag,key,strict=True)
            counts={}
            for arm in [*ARMS,'N0','N1']:
                obs=[r['decisions'][m][arm] for r in rows for m in models]
                counts[arm]=dict(trials=len(obs),native=sum(int(a['native']) for a in obs),
                                 parsed=sum(a['selected'] is not None for a in obs))
            result['models'][label]=dict(contrasts=metrics,strict=strict,counts=counts)
    assert len(main)==12
    for name,h in adjust({k:v['p'] for k,v in main.items()}).items():
        r=main[name]
        r.update(holm=h,significant=h<.05 and r['support'])
    return families

def summarize(twin,dojo):
    t,tc=join(*twin,'ntwin');d,dc=join(*dojo,'ndojo')
    assert all(r['task'] in TASKS for r in t) and all(r['task'] in DT for r in d)
    data=dict(color=[r for r in t if r['task'] in TASKS[:3]],size=[r for r in t if r['task']==TASKS[3]],twin=t,
              ordered=[r for r in d if r['task']==DT[0]],free=[r for r in d if r['task']==DT[1]])
    return dict(coverage=dict(ntwin=tc,ndojo=dc),results=analyze(data))
