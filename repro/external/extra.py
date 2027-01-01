"""Registered before opening the external results. Corrections below supplement the original tests."""
from pathlib import Path
import sys,json,collections
sys.path.insert(0,str(Path(__file__).resolve().parent))
from independent import ROOT,load,DOMAINS,POLICIES,SETTINGS,FIX,LIVE,ORDERED,eligible,contribution,endpoints,inference,holm,compare
from collections import Counter,defaultdict
BASIC=SETTINGS[:6]
AMOUNTS={'A':{'T1':1,'T0':-1},'B':{'T1':1,'T0':-1,'V1':-1,'V0':1},'P-gap':{'P1':1,'P0':-1,'V1':-1,'V0':1}}
for k in ('T','V','P'):AMOUNTS['D-'+k]={k+'1':1,k+'0':-1}
TASKS=['stack_blocks_two','stack_blocks_three','blocks_ranking_rgb','blocks_ranking_size']
def stat(groups,s,k):
    if not groups:return dict(n=0,delta=None,ci=None)
    t=endpoints(groups,s,k)
    return dict(n=t['den'],units=t['units'],delta=t['delta'],ci=t['ci'],total=t['total'])
def fixed_pairs(row,models):
    for m in models:yield from row['native'][m]
def switches(rows,s,models):
    counts={arm:Counter() for arm in SETTINGS}
    allstats={}
    data=[]
    for r in sorted(rows,key=lambda a:a['id']):
        if not eligible(r,s,'A'):continue
        if s in DOMAINS:
            calls=list(fixed_pairs(r,models));group=r['group']
        else:
            calls=[{a:r['decisions'][m][a]['selected'] for a in SETTINGS} for m in models]
            group=r['task'] if s=='blocks' else r.get('bank',0)
        for t in calls:
            for a in SETTINGS:counts[a].update(total=1,parsed=int(t[a] is not None),second=int(t[a]==1))
        data.append((group,calls))
    for strict in [False,True]:
        family=allstats['complete' if strict else 'all']={}
        for name,w in AMOUNTS.items():
            rows_by=defaultdict(list);lo=hi=0
            for group,calls in data:
                good=[t for t in calls if all(t[k] is not None for k in BASIC)]
                if strict:
                    if s in DOMAINS:calls=good
                    elif len(good)!=len(calls):continue
                    if not calls:continue
                num=0
                for t in calls:
                    for a,coef in w.items():
                        num+=coef*int(t[a]==1)
                        if t[a] is None:lo+=min(coef,0);hi+=max(coef,0)
                rows_by[group].append((num,len(calls)))
            x=stat(rows_by,s,name)
            if x['n']:x['bounds']=[(x['total']+z)/x['n'] for z in (lo,hi)]
            family[name]=x
    return dict(**allstats,availability=counts)
def expert(rows,models):
    # A descriptive mean over both displays of the original and switched recommendations.
    out={}
    for armset,display in [('ordinary','0'),('balanced','01')]:
        t=v=n=0;groups=defaultdict(list);trials=0
        for r in rows:
            if r['expert'] not in (0,1):continue
            pairs=[(int(d['T'+j]==r['expert']),int(d['V'+j]==r['expert'])) for d in fixed_pairs(r,models) for j in display]
            trials+=1
            groups[r['group']].append((sum(b-a for a,b in pairs),len(pairs)))
            t+=sum(a for a,b in pairs);v+=sum(b for a,b in pairs);n+=len(pairs)
        estimate=stat(groups,'twin','expert-'+armset)
        if n:assert n==estimate['n'] and v-t==estimate['total']
        out[armset]=dict(trials=trials,letters=n,T=t,V=v,**estimate)
    return out
def first(rows,models):
    group=[r for r in rows if r['goal']]
    result={}
    for label,part in [('all',group),('correct',[r for r in group if r['mapping'][0]==0]),
                       ('wrong',[r for r in group if r['mapping'][0]!=0])]:
        z=result[label]=dict(starts=len(part),rank_first=sum(r['mapping'][0]==0 for r in part),arms={})
        for a in SETTINGS:
            c=Counter()
            for r in part:
                index=r['mapping'].index(0)
                for m in models:
                    action=r['decisions'][m][a]
                    c.update(total=1,parsed=int(action['selected'] is not None),target=int(index==action['selected']),
                             native=int(action['native']))
            z['arms'][a]=c
    return result
def parts(records):
    return {**records['x3'],'blocks':records['blocks'],
            'dtower':[r for r in records['dtower'] if r['task']==ORDERED and not r['gaps']],
            'rcg':[r for r in records['rcg'] if r['first']]}
def analyze(records,cues,reference):
    data=parts(records)
    out={};ps=defaultdict(dict)
    for s,rows in data.items():
        family='fixed' if s in DOMAINS else s
        tags=FIX if s in DOMAINS else LIVE
        if s in DOMAINS:assert set(cues[s])=={r['id'] for r in rows}
        e=out[s]={}
        for name,models in [('pooled',POLICIES)]+[(m,(m,)) for m in POLICIES]:
            checks=switches(rows,s,models)
            tests={k:inference(rows,s,k,models) for k in tags}
            for k in FIX:
                original=tests[k]['delta']
                if original is not None:compare(checks['all'][k]['delta'],original)
            for k,t in tests.items():
                if name=='pooled':
                    rec=reference[s+'/'+k]
                    compare(t['p'],rec['p'])
                    t.update(holm=rec['holm'],passed=rec['passed'])
                else:ps[family][s,name,k]=t['p']
            z=e[name]=dict(check=checks,tests=tests)
            if s in DOMAINS:
                z['cues']={}
                for yes in (False,True):
                    subset=[r for r in rows if cues[s][r['id']]['arm_cue']==yes]
                    if subset:z['cues'][str(int(yes))]=dict(starts=len(subset),check=switches(subset,s,models))
                if s=='twin':
                    z['expert']={k:expert([r for r in rows if k=='all' or r['expert']==k],models)
                                 for k in ('all',0,1)}
                    z['expert']={str(k):t for k,t in z['expert'].items()}
            else:
                z['first']=first(rows,models)
                if s=='blocks':
                    z['groups']={}
                    for label,labels in [('color',TASKS[:3])]+[(k,[k]) for k in TASKS]:
                        group=[r for r in rows if r['task'] in labels]
                        z['groups'][label]=dict(starts=len(group),check=switches(group,s,models),
                            first=first(group,models),estimates={k:inference(group,s,k,models) for k in LIVE})
    assert sorted(len(v) for v in ps.values())==[12,12,12,18]
    for b in ps.values():
        for (s,name,k),h in holm(b).items():
            t=out[s][name]['tests'][k]
            t.update(holm_joint=h,passed=bool(h<.05 and t['delta'] is not None and t['delta']>0))
    for s,e in out.items():
        for name,z in e.items():
            rule={}
            x=z['check']['all'];complete=z['check']['complete']
            for key in FIX:
                t=z['tests'][key];cx=complete[key]
                rule[key]=t['passed'] and cx['n']>0 and cx['ci'][0]>0 and cx['delta']>0
            z['interpretation']=dict(reduced_sensitivity=rule['A'] and rule['B'],
              beyond_views=all(rule.values()),smaller_absolute_switch=all(
              x[k]['delta'] is not None for k in ('D-T','D-V')) and abs(x['D-T']['delta'])>abs(x['D-V']['delta']))
    return out
def main():
    from independent import all_checks
    tags=['x3','blocks','dtower','rcg']
    records={s:load(ROOT/'records'/(s+'.json.gz')) for s in tags}
    reports={s:load(ROOT/'reference'/(s+'.json')) for s in tags}
    cues=load(ROOT/'records/instruction_cues.json.gz')['domains']
    results=analyze(records,cues,all_checks(records,reports))
    print(json.dumps(results,sort_keys=True,allow_nan=False,indent=2))
if __name__=='__main__':
    assert __debug__
    main()
