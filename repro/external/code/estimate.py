"""Prespecified paired analysis in integer units. This module never opens run files."""
from __future__ import annotations
from collections import Counter,defaultdict
import hashlib,math
import numpy as np

BASIC=('T0','T1','V0','V1','P0','P1')
CONDITIONS=(*BASIC,'W0','X0')
REFERENCE=('T0','V0','P0','W0','X0')
MODELS=('qwen','gemma')
SAMPLES=5
CONTRASTS={
    'A':dict(T1=1,T0=-1),
    'B':dict(T1=1,T0=-1,V1=-1,V0=1),
    'P-gap':dict(P1=1,P0=-1,V1=-1,V0=1),
    'D-V':dict(V1=1,V0=-1),
    'D-P':dict(P1=1,P0=-1)
}

def flip(values):
    """Exact two-sided P(|T*| >= |T|), one shared sign per cluster."""
    counts=Counter({0:1})
    values=list(values)
    if not all(isinstance(a,(int,np.integer)) for a in values):raise TypeError('integer required')
    end=abs(sum(int(a) for a in values))
    if not end:return 1.
    for x in sorted(abs(int(a)) for a in values if a!=0):
        more=Counter()
        for k,v in counts.items():
            more[k-x]+=v
            more[k+x]+=v
        counts=more
    return sum(v for k,v in counts.items() if abs(k)>=end)/sum(counts.values())

def adjust(p):
    result={}
    high=0.
    for i,k in enumerate(sorted(p,key=p.get)):
        assert 0<=p[k]<=1.
        high=max(high,(len(p)-i)*p[k])
        result[k]=min(1.,high)
    return result

def boot(delta,unit,domain,n=10000):
    """delta & unit are already summed by task cluster. Resample paired numerator and denominator."""
    seed=int(hashlib.sha256(('x3-boot-v1/'+domain).encode()).hexdigest()[:16],16)
    gen=np.random.default_rng(seed)
    d,u=map(np.asarray,(delta,unit))
    assert u.min()>0 and len(u)==len(d)
    draw=gen.integers(0,len(u),size=(n,len(u)))
    return np.quantile(d[draw].sum(axis=1)/u[draw].sum(axis=1),[.025,.975]).tolist()

def describe(rows,domain):
    if not rows:return dict(n=0,clusters=0,delta=None,ci=None,p=1.)
    g=defaultdict(lambda:[0,0])
    for unit,y,n in rows:
        assert n>0
        g[unit][0]+=int(y);g[unit][1]+=int(n)
    pairs=[g[k] for k in sorted(g)]
    delta,den=map(list,zip(*pairs))
    return dict(n=len(rows),clusters=len(delta),n_pairs=sum(den),sum=sum(delta),delta=sum(delta)/sum(den),
                ci=boot(delta,den,domain),p=flip(delta) if len(delta)>=10 else 1.,
                task_balanced=float(np.mean(np.asarray(delta)/np.asarray(den))))

def signed(row,keys,coef,no_missing=False):
    signed_sum=lo=hi=n=0
    for m in keys:
        for k in range(SAMPLES):
            votes=row['native'][m][k]
            if no_missing and any(votes[a] is None for a in BASIC):continue
            n+=1
            for arm,w in coef.items():
                if votes[arm] not in (None,0,1):raise ValueError('out-of-range')
                if votes[arm]==1:signed_sum+=w
                elif votes[arm] is None:lo+=min(0,w);hi+=max(0,w)
    return signed_sum,n,lo,hi

def contrasts(rows,keys,domain,no_missing=False):
    stats={}
    for name,coef in CONTRASTS.items():
        pairs=[];low=high=0
        for item in rows:
            value,n,lo,hi=signed(item,keys,coef,no_missing)
            if n:
                pairs.append((item['group'],value,n))
                low+=lo;high+=hi
        result=describe(pairs,domain)
        if pairs:
            result['invalid_bounds']=[(result['sum']+x)/result['n_pairs'] for x in [low,high]]
        stats[name]=result
    return stats

def raw(rows,keys):
    result={}
    for arm in CONDITIONS:
        v=[item['native'][m][k][arm] for item in rows for m in keys for k in range(SAMPLES)]
        result[arm]=dict(total=len(v),invalid=v.count(None),a=v.count(0),b=v.count(1))
    return result

def agreement(rows,keys,domain,ref=False):
    field,truth,arms,n=('ref','icon_target',REFERENCE,1) if ref else ('native','expert',CONDITIONS,SAMPLES)
    data=[r for r in rows if r[truth] in (0,1)]
    def by_arm(r,m,k,a):
        v=r[field][m][k][a]
        return int(v==r[truth])
    counts={}
    for arm in arms:
        all_calls=[(by_arm(r,m,k,arm),int(r[truth]==int(arm[-1]))) for r in data for m in keys for k in range(n)]
        counts[arm]=dict(n=len(all_calls),agreement=sum(v for v,_ in all_calls),
              favored_n=sum(b for _,b in all_calls),favored_correct=sum(a*b for a,b in all_calls),
              other_correct=sum(a*(1-b) for a,b in all_calls))
    stats={}
    for b in ('W0','T0','P0','X0'):
        pairs=[]
        for r in data:
            y=sum(by_arm(r,m,k,'V0')-by_arm(r,m,k,b) for m in keys for k in range(n))
            pairs.append((r['group'],y,n*len(keys)))
        stats['V0-'+b]=describe(pairs,domain)
    return dict(starts=len(data),evidence=counts,paired=stats)

def summarize(by_domain):
    assert set(by_domain)=={'twin','dojo','casa'}
    p={}
    reports={}
    for d,rows in sorted(by_domain.items()):
        assert len(rows)==len({r['id'] for r in rows})
        primary=contrasts(rows,MODELS,d)
        for c in ('A','B','P-gap'):p[(d,c)]=primary[c]['p']
        second={}
        for tag,keys in [('pooled',MODELS),('qwen',('qwen',)),('gemma',('gemma',))]:
            res=dict(contrasts=contrasts(rows,keys,d),raw=raw(rows,keys),
                     complete_pairs=contrasts(rows,keys,d,True),
                     icon=agreement(rows,keys,d,True))
            if d=='twin':res['expert']=agreement(rows,keys,d)
            second[tag]=res
        for spec in [True,False]:
            subset=[r for r in rows if r['specific']==spec]
            second['typed' if spec else 'generic']=contrasts(subset,MODELS,d)
        reports[d]=dict(primary=primary,secondary=second,items=len(rows),tasks=len({r['task'] for r in rows}),
                    clusters=len({r['group'] for r in rows}),typed=sum(r['specific'] for r in rows))
    adjusted=adjust(p)
    for (d,c),v in adjusted.items():
        r=reports[d]['primary'][c]
        r['holm']=v;r['passed']=bool(v<.05 and r['delta'] is not None and r['delta']>0)
    for d,r in reports.items():
        r['attenuation']=all(r['primary'][k]['passed'] for k in ('A','B'))
        r['beyond_views']=r['attenuation'] and r['primary']['P-gap']['passed']
    return reports
