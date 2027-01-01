"""Analysis of paired native task completion. One reference sign per task for both models."""
from collections import Counter,defaultdict
from fractions import Fraction
import numpy as np

POLICIES=('gemma','qwen')
CONDITIONS=('show','text','view')
REPLICATES=10000
BOOT=202612301547

def signed(xs):
    """Count the entire distribution, including ties, with arbitrary precision integers."""
    states=Counter({0:1})
    for delta in xs:
        a=int(delta)
        assert a==delta
        now=Counter()
        for z,n in states.items():
            now[z-a]+=n
            now[z+a]+=n
        states=now
    assert sum(states.values())==2**len(xs)
    boundary=abs(sum(xs))
    return Fraction(sum(n for k,n in states.items() if abs(k)>=boundary),2**len(xs))

def family(pvalues):
    order=sorted(pvalues,key=pvalues.get)
    result={}; prev=Fraction()
    for j,k in enumerate(order):
        prev=max(prev,min(Fraction(1),(len(order)-j)*pvalues[k]))
        result[k]=prev
    return result

def report(rows,expected=473,tasks=50):
    """A row stores id, task, model, arm, valid, native (0/1, null on technical loss)."""
    assert expected>0 and len(rows)==expected*6
    table=defaultdict(dict); groups={}
    for r in rows:
        k=r['id'];key=r['model'],r['arm']
        assert key[0] in POLICIES and key[1] in CONDITIONS
        assert key not in table[k] and r['task']==groups.setdefault(k,r['task'])
        v=r['native']
        assert (type(v) in (bool,int) and v in (0,1)) if r['valid'] else v is None
        table[k][key]=v
    assert len(table)==expected and len(set(groups.values()))==tasks
    assert all(len(v)==6 for v in table.values())
    complete=sorted(k for k,v in table.items() if None not in v.values())
    tg=sorted(set(groups[k] for k in complete))
    observed=defaultdict(list)
    for k in complete:observed[groups[k]].append(k)
    cover=(len(tg)==tasks and len(complete)*100>=expected*98)
    missing=sorted(set(table)-set(complete))
    n=len(tg)
    res=dict(n=len(complete),omitted=missing,missing_tasks=sorted(set(groups.values())-set(tg)),
             incomplete_keys=sum(a is None for v in table.values() for a in v.values()),
             coverage=cover,arms={},contrasts={},decision=False)
    if not n:return res
    sizes=np.array([len(observed[t]) for t in tg])
    # Same 10,000 lists of tasks for each comparison, including the two fixed policies.
    picks=np.random.Generator(np.random.PCG64(BOOT)).integers(n,size=(REPLICATES,n))
    den=sizes[picks].sum(axis=1)
    secondary={}
    for level,models in [('both',POLICIES)]+[(m,[m]) for m in POLICIES]:
        total=len(complete)*len(models)
        res['arms'][level]=dict(n=total,**{a:sum(int(table[k][m,a]) for k in complete for m in models) for a in CONDITIONS})
        for a,b in [('show','text'),('show','view'),('view','text')]:
            name='-'.join((level,a,b))
            by_task={t:[int(table[k][m,a])-int(table[k][m,b]) for k in observed[t] for m in models] for t in tg}
            changes=[z for vec in by_task.values() for z in vec]
            delta=[sum(z) for z in by_task.values()]
            nums=np.asarray(delta)
            probs=signed(delta)
            boot=nums[picks].sum(axis=1)/(den*len(models))
            ci=np.percentile(boot,[2.5,97.5])
            worst=best=0
            for k in table:
                for m in models:
                    x,y=table[k][m,a],table[k][m,b]
                    worst+=int(x==1)-int(y!=0)
                    best+=int(x!=0)-int(y==1)
            bound=[x/(expected*len(models)) for x in (worst,best)]
            main=(level,a,b)==('both','show','text')
            if not main:secondary[name]=probs
            res['contrasts'][name]=dict(n=total,estimate=sum(changes)/total,ci=ci.tolist(),p=float(probs),
              fraction=[probs.numerator,probs.denominator],gains=changes.count(1),losses=changes.count(-1),
              equal_task=float(np.mean(nums/(sizes*len(models)))),bounds=bound,
              tasks={t:[len(observed[t])*len(models),sum(by_task[t])] for t in tg})
    assert len(secondary)==8
    primary='both-show-text'
    adjust=family(secondary)
    for key,r in res['contrasts'].items():
        r['holm']=float(adjust[key]) if key!=primary else None
        p=r['p'] if key==primary else r['holm']
        r['positive']=bool(cover and r['bounds'][0]>0 and r['estimate']>0 and r['ci'][0]>0 and p<=.05)
    res.update(decision=res['contrasts'][primary]['positive'])
    res['beyond_view']=res['decision'] and res['contrasts']['both-show-view']['positive']
    return res

def diagnostics(rows):
    """Descriptive counts only. Keep unpaired valid observations out of the contrasts."""
    omitted={a['id'] for a in rows if not a['valid']}
    out={}
    for m in POLICIES:
        for a in CONDITIONS:
            part=[r for r in rows if r['model']==m and r['arm']==a and r['id'] not in omitted]
            if not part:continue
            obs={k:sum(r[k] for r in part) for k in ('reports','groups','selectors','refusals','marked','plain',
                     'input_tokens','output_tokens','cached_input_tokens','requests','ticks','calls','tool_errors','images_sent')}
            obs.update(n=len(part),statuses=dict(Counter(r['status'] for r in part)),
                       per_episode={k:sum(r[k]>0 for r in part) for k in ('reports','selectors','marked','plain','refusals','ticks','tool_errors')})
            for k in ('ticks','requests','calls','input_tokens','output_tokens','wall_s'):
                obs[k+'_quantiles']=np.percentile([r[k] for r in part],[25,50,75]).tolist()
            out[m+'-'+a]=obs
    return out

def opportunity(rows):
    """Compare first reports. No question text, condition outcomes, or private scene data in strata."""
    skip={a['id'] for a in rows if not a['valid']}
    bank={(r['model'],r['arm'],r['id']):r for r in rows}
    ids=sorted({a['id'] for a in rows}-skip)
    out={}
    def first(row):return next((a for a in row['returns'] if a['groups']),None)
    for m in POLICIES:
        for x,y in (('show','text'),('show','view'),('view','text')):
            counts=Counter()
            for k in ids:
                a,b=bank[m,x,k],bank[m,y,k]
                u,v=first(a),first(b)
                flag='both' if u and v else 'first_only' if u else 'second_only' if v else 'neither'
                counts[flag]+=1
                if flag=='both':
                    counts['same_first_tick']+=int(u['tick']==v['tick'])
                    counts['same_first_report']+=int(u['digest']==v['digest'])
                    counts['same_first_report_and_tick']+=int(u==v)
            assert sum(counts[k] for k in ('both','first_only','second_only','neither'))==len(ids)
            out[m+'-'+x+'-'+y]=dict(counts,n=len(ids))
    return out
