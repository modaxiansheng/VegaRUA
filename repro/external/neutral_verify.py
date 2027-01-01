"""Paired audit of the external-outline comparison. All units are starts, not calls."""
import collections,hashlib,sys,json
import numpy as np
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from independent import POLICIES,eligible,holm,randomization,compare,ROOT,load,SETTINGS,ORDERED
TESTS=('BN','CN','UN','BN-B','CN-C','UN-U')
OTHER=('P-gap','UN-P','D-N','A','B','C','U')
CHOICE=('BN','BN-B','P-gap','D-N','A','B')
POSITION={'BN':'A','BN-B':'A','P-gap':'A','D-N':'A','A':'A','B':'A','CN':'C','CN-C':'C','C':'C'}
VALID=['T0','T1','P0','P1','V0','V1','N0','N1']
def merge(old,new,key,stamp):
    base={r['id']:r for r in old}
    extra={r['id']:r for r in new}
    assert len(base)==len(old) and len(extra)==len(new)
    if key=='ntwin':assert set(base)==set(extra)
    usable=sorted(k for k in set(base)&set(extra) if not base[k].get('gaps') and not extra[k].get('gaps'))
    assert len(usable)==stamp['paired']
    assert set(stamp['missing'])==set(base).union(extra)-set(usable)
    episodes=[a for r in new for choices in r['decisions'].values() for a in choices.values()]
    for source,tag in [('labels','labels'),('omitted','omitted'),('calls','requests')]:
        assert sum(a[source] for a in episodes)==stamp[tag]
    rows=[]
    for k in usable:
        a,b=base[k],extra[k]
        for name in ('mapping','task','pair','all','goal','bank','layout','ep'):
            assert a.get(name)==b.get(name)
        decisions={}
        for m in POLICIES:
            d=b['decisions'][m];orig=a['decisions'][m]
            assert set(d)=={'V0','V1'} and set(orig)==set(SETTINGS)
            decisions[m]=dict(orig,N0=d['V0'],N1=d['V1'])
            for v in d.values():
                assert v['native'] in (0,1)
                assert v['selected'] is None or 0<=v['selected']<len(b['mapping'])
        rows.append(dict(a,decisions=decisions))
    return rows

def measure(a,obs,truth):
    x=obs[a]['selected']
    if truth=='U':return int(obs[a]['native'])
    if x is None:return None
    return int(x==truth)

def delta(v,name):
    if name=='D-N':return v['N1']-v['N0']
    if name=='A':return v['T1']-v['T0']
    if name=='B':return delta(v,'A')-(v['V1']-v['V0'])
    if name=='P-gap':return v['P1']-v['P0']-delta(v,'D-N')
    if name=='BN':return delta(v,'A')-delta(v,'D-N')
    if name=='CN':return v['N0']-v['W0']
    if name=='C':return v['V0']-v['W0']
    if name=='UN':return v['N0']-v['T0']
    if name=='U':return v['V0']-v['T0']
    if name=='UN-P':return v['N0']-v['P0']
    left,right=name.split('-')
    return delta(v,left)-delta(v,right)

def verify_stat(data,tag,members,name,strict,expected):
    field=POSITION.get(name,'U')
    env='dtower' if tag in ('ordered','free') else 'blocks'
    by=collections.defaultdict(list)
    lo=hi=0
    for r in data:
        if not eligible(r,env,field):continue
        if strict and any(r['decisions'][m][a]['selected'] is None for m in POLICIES for a in VALID):continue
        answer=1 if field=='A' else r['mapping'].index(0) if field=='C' else 'U'
        key=r['bank' if env=='dtower' else 'task'];diff=0
        for m in members:
            available=r['decisions'][m]
            values={a:measure(a,available,answer) for a in available}
            obs={a:j or 0 for a,j in values.items()}
            d=delta(obs,name)
            diff+=d
            for arm,x in values.items():
                if x is None:
                    weight=delta(dict(obs,**{arm:1}),name)-d
                    lo+=min(weight,0);hi+=max(weight,0)
        by[key].append(diff)
    n=sum(map(len,by.values()));den=n*len(members)
    vals=sum(by.values(),[]);num=sum(vals)
    assert expected['n']==n and expected['denom']==den and expected['total']==num and expected['groups']==len(by)
    if n:
        compare(num/den,expected['delta'])
        compare([(num+lo)/den,(num+hi)/den],expected['bounds'])
        label='twin-live-v1/boot/N-only/'+tag+'/'+name+'/'+str(int(strict))
        state=int.from_bytes(hashlib.sha256(label.encode()).digest()[:8],byteorder='big')
        rng=np.random.Generator(np.random.PCG64(state))
        reps=np.zeros(10000,np.int64)
        for key in sorted(by):
            q=by[key];size=len(q)
            draws=rng.integers(size,size=(10000,size))
            reps+=np.take(q,draws).sum(axis=-1)
        compare(np.percentile(reps/den,(2.5,97.5)).tolist(),expected['ci'])
    else:assert expected['ci'] is None and expected['delta'] is None
    if 'p' in expected:
        supports=n>=20 and len(by)>=2 and (env!='dtower' or len(data)>=36)
        assert supports==expected['support']
        prob=randomization(vals) if supports else 1.
        compare(prob,expected['p'])
        return prob

def verify(twin,dojo,reference):
    t=merge(*twin,'ntwin',reference['coverage']['ntwin'])
    d=merge(*dojo,'ndojo',reference['coverage']['ndojo'])
    parts={'twin':t,'color':[r for r in t if r['task']!='blocks_ranking_size'],
           'size':[r for r in t if r['task']=='blocks_ranking_size'],
           'ordered':[r for r in d if r['task']==ORDERED],'free':[r for r in d if r['task']=='stack_blocks']}
    assert len(d)==len(parts['ordered'])+len(parts['free'])
    main={};nominal={}
    for tag,entries in parts.items():
        partspec=reference['results'][tag]
        assert partspec['starts']==len(entries)
        for m in ('pooled',*POLICIES):
            members=POLICIES if m=='pooled' else (m,)
            metadata=partspec['models'][m]
            for arm in [*SETTINGS,'N0','N1']:
                sub=[r['decisions'][model][arm] for model in members for r in entries]
                assert metadata['counts'][arm]==dict(trials=len(sub),native=sum(int(r['native']) for r in sub),
                                  parsed=sum(r['selected'] is not None for r in sub))
            for metric in TESTS+OTHER:
                if tag=='free' and POSITION.get(metric)=='C':continue
                value=metadata['contrasts'][metric]
                p=verify_stat(entries,tag,members,metric,False,value)
                if metric in CHOICE:verify_stat(entries,tag,members,metric,True,metadata['strict'][metric])
                if p is not None:
                    assert metric in TESTS and tag in ('ordered','color') and m=='pooled'
                    main[tag+'/'+metric]=value
                    nominal[tag+'/'+metric]=p
    assert len(main)==12
    for k,q in holm(nominal).items():
        compare(q,main[k]['holm'])
        assert main[k]['significant']==(q<.05 and main[k]['support'])
    return main

def run():
    z=ROOT/'records'
    pair=lambda x,y:(load(z/(x+'.json.gz')),load(z/(y+'.json.gz')))
    return verify(pair('blocks','ntwin'),pair('dtower','ndojo'),load(ROOT/'reference/neutral.json'))
if __name__=='__main__':
    assert __debug__
    print(json.dumps(run(),sort_keys=True,indent=2))
