"""Independent reconstruction of the full-program study, using paired endpoints and no simulator."""
from pathlib import Path
import math,itertools,json,gzip,hashlib,sys
from collections import Counter,defaultdict
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from independent import randomization,holm,compare,load,ROOT
M=('gemma','qwen')
A=('text','show','view')
def digest(s):return hashlib.sha256(s.encode()).hexdigest()
def check_keys(rows,source,expected=473):
    source={v['id']:v for v in source}
    assert len(source)==expected and len({v['task'] for v in source.values()})==50
    assert len({v['seed'] for v in source.values()})==expected
    keys=set();hashes={};prefix={};proof=set()
    for item in rows:
        k,m,a=[item[q] for q in ['id','model','arm']]
        assert source[k]['task']==item['task'] and m in M and a in A
        assert (k,m,a) not in keys
        keys.add((k,m,a))
        assert hashes.setdefault(k,item['start_sha'])==item['start_sha']
        seed=int(digest('VegaRUA-program-v1/'+k+'/'+m)[:8],16)&2147483646
        order=sorted(A,key=lambda t:digest('program-order-v1/'+m+'/'+k+'/'+t))
        assert item['seed']==seed and item['order']==order.index(a)
        if not item['valid']:
            assert item['native'] is None and item['reason'] in ('transport','client','node','inference','recorder','quota','simulator')
            continue
        assert item['native'] in (0,1)
        assert prefix.setdefault((k,m),item['prompt'])==item['prompt']
        assert item['audit'] not in proof
        proof.add(item['audit'])
        assert item['status'] in ('completed','call_budget','timeout','context_budget')
        assert 0<=item['ticks']<=item['observation_ceiling'] and item['requests']>=1
        assert item['reports']==sum(v['groups']!=0 for v in item['returns'])
        assert item['groups']==sum(v['groups'] for v in item['returns'])
        assert a=='show' or not item['marked']
        assert a=='view' or not item['plain']
        assert item['marked']+item['plain']==2*item['n_attached_pairs']
    assert keys==set(itertools.product(source,M,A))

def estimate(rows,group_count=50,draws=10000):
    # Encode every observed outcome and its two attainable extremes when missing.
    ids=sorted({a['id'] for a in rows})
    at={k:j for j,k in enumerate(ids)}
    task=[None]*len(ids)
    y=np.full((len(ids),2,3),-2,dtype=np.int8)
    for a in rows:
        k=at[a['id']]
        if task[k] is None:task[k]=a['task']
        assert task[k]==a['task']
        ix=(k,M.index(a['model']),A.index(a['arm']))
        assert y[ix]==-2
        if a['valid']:
            assert a['native'] in (0,1)
            y[ix]=a['native']
        else:
            assert a['native'] is None
            y[ix]=-1
    assert np.all(y>=-1) and len(set(task))==group_count
    complete=(y>=0).all(axis=(1,2))
    n=int(complete.sum())
    missing=[k for k,ok in zip(ids,complete) if not ok]
    kept=np.asarray(task)[complete]
    groups=np.unique(kept)
    counts=dict(n=n,omitted=missing,incomplete_keys=int((y<0).sum()),
         missing_tasks=sorted(set(task)-set(groups)),coverage=n>=.98*len(ids) and len(groups)==group_count)
    if n==0:return dict(**counts,decision=False,contrasts={},arms={})
    # Reconstruct cluster resampling through a matrix of frequencies for each task.
    members=(kept[None,:]==groups[:,None]).astype(np.int64)
    rng=np.random.Generator(np.random.PCG64(202612301547))
    g=len(groups)
    samples=rng.integers(0,g,(draws,g))
    reps=np.zeros_like(samples)
    np.add.at(reps,(np.arange(draws)[:,None],samples),1)
    assert (reps.sum(axis=1)==g).all()
    den=members.sum(axis=1)
    out={};raw={};arms={}
    for label,col in [('both',[0,1]),('gemma',[0]),('qwen',[1])]:
        v=y[:,col,:]
        w=v[complete]
        trials=int(n*len(col))
        arms[label]=dict(n=trials,**{a:int(w[:,:,A.index(a)].sum()) for a in A})
        for x,z in [('show','text'),('show','view'),('view','text')]:
            key=label+'-'+x+'-'+z
            i,j=A.index(x),A.index(z)
            dif=w[:,:,i]-w[:,:,j]
            total=members@dif.sum(axis=1)
            p=randomization(total.tolist())
            if key!='both-show-text':raw[key]=p
            observed=v[:,:,i].clip(min=0).sum()-v[:,:,j].clip(min=0).sum()
            low=int(observed-np.count_nonzero(v[:,:,j]<0))
            high=int(observed+np.count_nonzero(v[:,:,i]<0))
            groups_n=den*len(col)
            sampling=(reps@total)/(reps@groups_n)
            result=dict(n=trials,estimate=float(dif.mean()),p=p,
                equal_task=float(np.mean(total/groups_n)),
                gains=int((dif==1).sum()),losses=int((dif==-1).sum()),
                ci=np.quantile(sampling,[.025,.975]).tolist(),
                tasks={str(k):[int(s),int(t)] for k,s,t in zip(groups,groups_n,total)},
                bounds=[low/(len(ids)*len(col)),high/(len(ids)*len(col))])
            assert result['gains']-result['losses']==arms[label][x]-arms[label][z]
            out[key]=result
    adjust=holm(raw)
    for key,a in out.items():
        a['holm']=adjust.get(key)
        a['positive']=bool(counts['coverage'] and min(a['estimate'],a['ci'][0],a['bounds'][0])>0 and adjust.get(key,a['p'])<=.05)
    primary=out['both-show-text']['positive']
    return dict(**counts,arms=arms,contrasts=out,decision=primary,beyond_view=primary and out['both-show-view']['positive'])

def verify(rows,baseline,group_count=50):
    x=estimate(rows,group_count)
    for k in x:
        if k!='contrasts':assert x[k]==baseline[k],k
    assert x['contrasts'].keys()==baseline['contrasts'].keys()
    for key,data in x['contrasts'].items():
        r=baseline['contrasts'][key]
        for metric,v in data.items():
            if v is None or metric in ('tasks','n','positive','gains','losses'):assert r[metric]==v,(key,metric)
            else:compare(r[metric],v)
        compare(r['p'],r['fraction'][0]/r['fraction'][1])
    return x
def verify_activity(rows,ref,omit):
    joined={(r['id'],r['model'],r['arm']):r for r in rows if r['id'] not in omit}
    ids=sorted(set(k for k,m,a in joined))
    for m in M:
        for x,z in (('show','text'),('show','view'),('view','text')):
            first=lambda reco:next((a for a in reco['returns'] if a['groups']>0),None)
            pairs=[(first(joined[k,m,x]),first(joined[k,m,z])) for k in ids]
            labels=Counter(('both' if u and v else 'first_only' if u else 'second_only' if v else 'neither') for u,v in pairs)
            key=m+'-'+x+'-'+z
            expected=ref['opportunities'][key]
            assert expected['n']==len(ids)
            for k in ['both','first_only','second_only','neither']:assert labels[k]==expected.get(k,0)
            both=[(u,v) for u,v in pairs if u and v]
            for name,col in [('tick','same_first_tick'),('digest','same_first_report')]:
                assert sum(u[name]==v[name] for u,v in both)==expected.get(col,0)
            assert sum(u==v for u,v in both)==expected.get('same_first_report_and_tick',0)
        for a in A:
            rows_m=[joined[k,m,a] for k in ids]
            if not rows_m:continue
            baseline=ref['diagnostics'][m+'-'+a]
            assert len(rows_m)==baseline['n']
            assert Counter(row['status'] for row in rows_m)==baseline['statuses']
            for metric,v in baseline.items():
                if metric=='statuses' or metric=='n':continue
                if metric=='per_episode':
                    for field,val in v.items():assert val==sum(bool(r[field]) for r in rows_m)
                elif metric.endswith('_quantiles'):
                    numbers=[r[metric[:-10]] for r in rows_m]
                    compare(v,np.quantile(numbers,[.25,.50,.75]).tolist())
                else:assert sum(r[metric] for r in rows_m)==v

def run():
    rows=load(ROOT/'records/program.json.gz')
    ref=load(ROOT/'reference/program.json')
    check_keys(rows,load(ROOT/'records/program_starts.json.gz'))
    x=verify(rows,ref)
    verify_activity(rows,ref,x['omitted'])
    return x
if __name__=='__main__':
    assert __debug__
    print(json.dumps(run(),indent=2,sort_keys=True))
