"""Independent verification of the 27 prespecified pooled endpoints.

No imports from the original estimators. The input consists of decoded identities,
motion receipts summarized at arm level, and the frozen reports. The resampling
draws are reconstructed from the documented seeds. Individual draws and policies
are always kept together when resampling the same initial condition.
"""
from collections import Counter,defaultdict
from pathlib import Path
import json,math,sys,hashlib,gzip,csv
import numpy as np
ROOT=Path(__file__).resolve().parent
POLICIES=('qwen','gemma')
SETTINGS=('T0','T1','V0','V1','P0','P1','W0','X0')
FIX=('A','B','P-gap')
LIVE=(*FIX,'C','U','U-P')
ORDERED='stack_blocks_by_language'
DOMAINS=('twin','dojo','casa')

def load(p):
    if p.suffix=='.gz':
        with gzip.open(p,'rt',encoding='utf8') as f:return json.load(f)
    return json.loads(p.read_bytes())

def compare(x,y):
    assert x is not None and y is not None
    if type(x)==list or type(y)==list:
        assert len(x)==len(y)
        for v,w in zip(x,y):compare(v,w)
    else:
        assert math.isfinite(float(x)) and math.isfinite(float(y))
        assert math.isclose(x,y,rel_tol=2e-12,abs_tol=0 if abs(y)<1e-10 else 2e-15),(x,y)

def randomization(values):
    # Number of subsets with signed sum at least this far into either tail.
    # Combine equal absolute values via powers of (1 + t^w) before multiplying.
    observed=abs(sum(values))
    if observed==0:return 1.
    weights=Counter(abs(int(x)) for x in values if x)
    total=sum(k*v for k,v in weights.items())
    small=(total-observed)//2
    poly={0:1}
    for step,n in sorted(weights.items(),reverse=True):
        terms=[(a*step,math.comb(n,a)) for a in range(min(n,small//step)+1)]
        tmp=defaultdict(int)
        for v,w in poly.items():
            for b,c in terms:
                if v+b>small:break
                tmp[v+b]+=w*c
        poly=tmp
    return 2*sum(poly.values())/2**sum(weights.values())

def holm(ps):
    pairs=sorted(ps.items(),key=lambda p:p[1])
    x=[(len(ps)-i)*t[1] for i,t in enumerate(pairs)]
    return {k:float(min(1,max(x[:j+1]))) for j,(k,_) in enumerate(pairs)}

def point(arm,metric,which):
    selected=arm['selected']
    if metric in ('U','U-P'):return int(arm['native'])
    return int(selected in which)

def contribution(a,tag):
    if tag=='A':return a['T1']-a['T0']
    if tag=='B':return (a['T1']+a['V0'])-(a['T0']+a['V1'])
    if tag=='P-gap':return (a['P1']+a['V0'])-(a['P0']+a['V1'])
    if tag=='C':return a['V0']-a['W0']
    if tag=='U':return a['V0']-a['T0']
    if tag=='U-P':return a['V0']-a['P0']
    raise KeyError(tag)

def eligible(r,s,k):
    if s in DOMAINS:return True
    array=r['mapping']
    multi=2<=len(array)<=(4 if s=='blocks' else 5)
    pair=multi and len(set(array[:2])-{None})==2
    goal=multi and array.count(0)==1 and (s!='dtower' or r['task']==ORDERED)
    assert r['pair']==pair and r['goal']==goal and r['all']
    if k in FIX:return pair
    if k=='C':return goal
    return True

def unit(r,s,tag,models):
    if s in DOMAINS:
        value=0
        for m in models:
            assert len(r['native'][m])==5 and len(r['ref'][m])==1
            for d in r['native'][m]:
                assert set(d)==set(SETTINGS) and set(d.values())<={None,0,1}
                value+=contribution({a:int(v==1) for a,v in d.items()},tag)
        return r['group'],value,len(models)*5
    assert all(set(r['decisions'][m])==set(SETTINGS) for m in POLICIES)
    choice={1} if tag!='C' else {r['mapping'].index(0)}
    value=sum(contribution({a:point(info,tag,choice) for a,info in r['decisions'][m].items()},tag) for m in models)
    return (r['task'] if s=='blocks' else r.get('bank',0)),value,len(models)

def endpoints(groups,s,tag):
    if s in DOMAINS:
        prefix='x3-boot-v1/'+s
        strata=[[(sum(v for v,n in g),sum(n for v,n in g)) for _,g in sorted(groups.items())]]
        gate=len(groups)>=10
    else:
        prefix={'blocks':'twin-live-v1','rcg':'rcg-v1','dtower':'dtower'}[s]+'/boot/'+tag
        strata=[g for _,g in sorted(groups.items())]
        gate=(s=='rcg' or len(groups)>=2) and sum(map(len,strata))>=20
    points=[i for j in strata for i in j]
    num=sum(x[0] for x in points)
    den=sum(x[1] for x in points)
    rng=np.random.Generator(np.random.PCG64(int(hashlib.sha256(prefix.encode()).hexdigest()[:16],16)))
    res=np.zeros((10000,2),dtype=np.int64)
    for band in strata:
        m=np.asarray(band,dtype=np.int64)
        res+=m[rng.integers(len(m),size=(10000,len(m)))].sum(axis=1)
    ci=np.percentile(res[:,0]/res[:,1],[2.5,97.5]).tolist()
    return dict(total=num,den=den,delta=num/den,ci=ci,
                p=randomization([a for a,b in points]) if gate else 1.,
                units=len(points))

def inference(data,s,tag,models=POLICIES):
    groups=defaultdict(list)
    n=0
    for sample in sorted(data,key=lambda r:r['id']):
        if not eligible(sample,s,tag):continue
        n+=1
        key,v,k=unit(sample,s,tag,models)
        groups[key].append((v,k))
    if not n:return dict(n=0,p=1.,delta=None,ci=None,total=0,den=0,units=0)
    out=endpoints(groups,s,tag)
    if (s=='dtower' and len(data)<36) or (s=='rcg' and len(data)<114):out['p']=1.
    out['n']=n
    return out

def crosscheck(data,s,table):
    assert len(set(r['id'] for r in data))==len(data)
    keys=FIX if s in DOMAINS else LIVE
    total={}
    for name,models in [('pooled',POLICIES),('qwen',('qwen',)),('gemma',('gemma',))]:
        if s in DOMAINS:
            reference=table['primary'] if name=='pooled' else table['secondary'][name]['contrasts']
        elif s=='blocks':reference=table['results'][name]['contrasts']
        elif s=='dtower':reference=table['tasks'][ORDERED]['estimators'][name]['contrasts']
        else:reference=table['estimators'][name]['contrasts']
        for tag in keys:
            result=inference(data,s,tag,models)
            target=reference[tag]
            for k in ('p','ci','delta','n'):
                if result[k] is None:assert target[k] is None
                else:compare(result[k],target[k])
            assert result['total']==target.get('total',target.get('sum',0))
            assert result['den']==target.get('n_model_pairs',target.get('n_pairs',0))
            if name=='pooled':
                result.update(holm=target['holm'],passed=target['passed'])
                total[s+'/'+tag]=result
    return total

def all_checks(records,reports):
    x3=records['x3']
    groups=[]
    group={}
    for d in DOMAINS:group.update(crosscheck(x3[d],d,reports['x3'][d]))
    groups.append(group)
    for study in ('blocks','dtower','rcg'):
        data=records[study]
        if study=='dtower':data=[r for r in data if not r['gaps'] and r['task']==ORDERED]
        if study=='rcg':data=[r for r in data if r['first']]
        groups.append(crosscheck(data,study,reports[study]))
    assert list(map(len,groups))==[9,6,6,6]
    results={}
    for family in groups:
        p=holm({k:t['p'] for k,t in family.items()})
        for key,x in family.items():
            compare(p[key],x['holm'])
            assert x['passed']==bool(p[key]<.05 and x['delta'] is not None and x['delta']>0)
        results.update(family)
    # A supplementary, deliberately conservative check alongside the prespecified families.
    for k,p in holm({key:t['p'] for key,t in results.items()}).items():
        results[k]['all27_sensitivity']=p
    return results

def main():
    tags=['x3','blocks','dtower','rcg']
    records={s:load(ROOT/'records'/(s+'.json.gz')) for s in tags}
    reports={s:load(ROOT/'reference'/(s+'.json')) for s in tags}
    print(json.dumps(all_checks(records,reports),sort_keys=True,indent=2,allow_nan=False))
if __name__=='__main__':
    assert __debug__
    main()
