"""Prespecified physical transfer contrasts. Only accepts already decoded complete paired starts."""
from collections import Counter,defaultdict
import hashlib,math
import numpy as np
from estimate import adjust,flip
from live_roster import MODELS,ARMS,TASKS

STATS={
    'A':('pair','b',{'T1':1,'T0':-1}),
    'B':('pair','b',{'T1':1,'T0':-1,'V1':-1,'V0':1}),
    'P-gap':('pair','b',{'P1':1,'P0':-1,'V1':-1,'V0':1}),
    'C':('goal','target',{'V0':1,'W0':-1}),
    'U':('all','native',{'V0':1,'T0':-1}),
    'U-P':('all','native',{'V0':1,'P0':-1}),
    'D-V':('pair','b',{'V1':1,'V0':-1}),
    'D-P':('pair','b',{'P1':1,'P0':-1}),
    'U-X':('all','native',{'V0':1,'X0':-1}),
    'U-W':('all','native',{'V0':1,'W0':-1}),
    'C-X':('goal','target',{'V0':1,'X0':-1}),
    'C-T':('goal','target',{'V0':1,'T0':-1}),
    'C-P':('goal','target',{'V0':1,'P0':-1}),
}
PRIMARY=('A','B','C','P-gap','U','U-P')
BASIC=('T0','T1','V0','V1','P0','P1')

def resolve(sensor,actors):
    """Return native block indices for sensor proposals. Block 0 is the first place, not the first expert grasp."""
    assert sensor.ndim==actors.ndim==3 and sensor.shape[1:]==actors.shape[1:] and 2<=len(actors)<=3
    assert sensor.dtype==actors.dtype==np.dtype(bool)
    out=[]
    for m in sensor:
        assert m.any()
        iou=np.asarray([float((m&a).sum()/(m|a).sum()) for a in actors])
        j=int(iou.argmax())
        out.append(j if iou[j]>=.5 and np.delete(iou,j).max()<.25 and actors[j].sum()>=20 else None)
    return [j if j is not None and out.count(j)==1 else None for j in out]

def populations(mapping):
    count_ok=2<=len(mapping)<=4
    pair=count_ok and all(a is not None for a in mapping[:2]) and mapping[0]!=mapping[1]
    goal=count_ok and mapping.count(0)==1
    return dict(pair=pair,goal=goal,all=True)

def boot(group,den,name,n=10000):
    seed=int(hashlib.sha256(('twin-live-v1/boot/'+name).encode()).hexdigest()[:16],16)
    rng=np.random.default_rng(seed)
    total=np.zeros(n,dtype=np.int64)
    for key in sorted(group):
        a=np.asarray(group[key],dtype=np.int64)
        if not len(a):continue
        total+=a[rng.integers(0,len(a),size=(n,len(a)))].sum(axis=1)
    return np.quantile(total/den,[.025,.975]).tolist()

def y(r,m,arm,measure):
    a=r['decisions'][m][arm]
    v=a['selected']
    if measure=='native':return int(a['native'])
    if v is None:return None
    assert 0<=v<len(r['mapping'])
    if measure=='b':return int(v==1)
    if measure=='target':return int(r['mapping'][v]==0)
    raise ValueError(measure)

def estimate(rows,models,name,complete=False,interval=True):
    eligible,metric,weights=STATS[name]
    group=defaultdict(list)
    lower=upper=0
    for r in sorted(rows,key=lambda x:x['id']):
        if not r[eligible]:continue
        if complete:
            arms=BASIC if metric=='b' else tuple(weights)
            if any(y(r,m,a,metric) is None for a in arms for m in models):continue
        value=0
        for m in models:
            for a,w in weights.items():
                chosen=y(r,m,a,metric)
                if chosen is None:
                    lower+=min(0,w);upper+=max(0,w)
                else:value+=w*chosen
        group[r['task']].append(value)
    ends=[v for g in group.values() for v in g]
    n=len(ends)
    if not n:return dict(delta=None,ci=None,n=0,tasks=0,p=1.,total=0,n_model_pairs=0)
    total=int(sum(ends))
    den=n*len(models)
    return dict(n=n,tasks=len(group),delta=total/den,n_model_pairs=den,total=total,
                ci=boot(group,den,name) if interval else None,
                p=flip(ends) if n>=20 and len(group)>=2 else 1.,
                balanced=float(np.mean([np.mean(x)/len(models) for x in group.values()])),
                invalid_bounds=[(total+lower)/den,(total+upper)/den])

def counts(rows,models):
    results={}
    for a in ARMS:
        c=Counter()
        for r in rows:
            for m in models:
                d=r['decisions'][m][a]
                c.update(trials=1,chosen=int(d['selected'] is not None),native=int(d['native']),
                         ticks=int(d['ticks']),calls=int(d['calls']),transfers=int(d['transfers']))
                for status,measure in [('goal','target'),('pair','b')]:
                    if r[status]:
                        v=y(r,m,a,measure)
                        c[status]+=1
                        c[measure]+=int(v==1)
                        c[measure+'_observed']+=int(v is not None)
        results[a]=dict(c)
    for f in ('T','V','P'):
        c=Counter()
        for r in rows:
            if not r['pair']:continue
            for m in models:
                old,new=[r['decisions'][m][f+a]['selected'] for a in ('0','1')]
                key=lambda x:'missing' if x is None else ('a','b')[x] if x in (0,1) else 'other'
                c[key(old)+'_to_'+key(new)]+=1
        results[f+'-transition']=dict(c)
    return results

def summarize(rows):
    assert len(set(r['id'] for r in rows))==len(rows)
    for r in rows:
        assert set(r['decisions'])==set(MODELS) and r['task'] in TASKS
        assert all(set(v)==set(ARMS) for v in r['decisions'].values())
        assert all(r[k]==v for k,v in populations(r['mapping']).items())
    table={}
    for label,models in [('pooled',MODELS)]+[(m,[m]) for m in MODELS]:
        t={name:estimate(rows,models,name) for name in STATS}
        complete={name:estimate(rows,models,name,True) for name in STATS if STATS[name][1]!='native'}
        table[label]=dict(contrasts=t,strict=complete,counts=counts(rows,models))
    tests=table['pooled']['contrasts']
    for key,p in adjust({k:tests[k]['p'] for k in PRIMARY}).items():
        tests[key]['holm']=p
        tests[key]['passed']=bool(p<.05 and tests[key]['delta'] is not None and tests[key]['delta']>0)
    tasks={}
    for task in TASKS:
        s=[r for r in rows if r['task']==task]
        tasks[task]={'n':len(s),'pooled':{name:estimate(s,MODELS,name,interval=False) for name in STATS},
                     'counts':{m:counts(s,[m]) for m in MODELS}}
    return dict(starts=len(rows),physical_episodes=len(rows)*len(ARMS)*len(MODELS),
                tasks=tasks,results=table,passed={k:tests[k]['passed'] for k in PRIMARY})
