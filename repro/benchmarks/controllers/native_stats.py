"""Frozen score functions for the two single-policy evaluations."""
from collections import Counter
import random

SUITES=('libero_spatial','libero_object','libero_goal','libero_10')
CATEGORIES=('swap','object','lan','task','env')
LIMITS=dict(zip(SUITES,(220,280,300,520)))

def stats(values):
    count=Counter()
    wall=[];cpu=[]
    for r in values:
        count['total']+=1
        if r['missing']:continue
        count['obs']+=1
        count['ever']+=r['native']
        count['last']+=r['terminal']
        count['steps']+=r['steps']
        count['tools']+=r['num_tools']
        count['limit']+=r['limit_reached']
        count['blocked']+=r['blocked']>0
        count['refused']+=r['no_motion_ik']>0
        wall.append(r['total']['wall'])
        cpu.append(r['total']['cpu'])
    n=count['total'];m=count['obs']
    def rate(x):
        return dict(count=x,rate=x/n,available=x/m if m else None,upper=(x+n-m)/n)
    return dict(n=n,observed=m,missing=n-m,native=rate(count['ever']),terminal=rate(count['last']),
       unstable=count['ever']-count['last'],steps=count['steps'],visits=count['tools'],limit=count['limit'],
       episodes_blocked=count['blocked'],episodes_refused_motion=count['refused'],wall_sum_s=sum(wall),cpu_sum_s=sum(cpu))

def table(cases):
    assert len(cases)==2000
    suites={};tasks={}
    for s in SUITES:
        group=[]
        for i in range(10):
            k=f'{s}_t{i}'
            rows=[cases[k+'_s'+str(j)] for j in range(50)]
            group.extend(rows)
            tasks[k]=stats(rows)
        suites[s]=stats(group)
    total=stats(cases[k] for k in sorted(cases))
    generator=random.Random(20261231)
    pairs=[(a['native']['count'],a['terminal']['count']) for a in tasks.values()]
    draws=[]
    for _ in range(20000):
        x=y=0
        for _ in range(40):
            a,b=pairs[int(generator.random()*40)]
            x+=a;y+=b
        draws.append((x,y))
    for i,k in enumerate(('native','terminal')):
        dist=sorted(row[i] for row in draws)
        total[k]['interval']=[dist[500]/2000,dist[19500]/2000]
        assert total[k]['count']==sum(r[k]['count'] for r in suites.values())
    return dict(tasks=tasks,suites=suites,all=total)

def code(suite,v,t,i):return f'{suite}_{v}_t{t}_s{i}'

def population():
    return {code(s,v,t,i):(s,v,t,i) for s in SUITES for v in CATEGORIES for t in range(10) for i in range(50)}

def arrange(events):
    assert events.keys()==population().keys()
    def evaluate(keys):
        return stats(events[k] for k in sorted(keys))
    def many(suites,changes,tasks):
        return evaluate(code(s,v,t,i) for i in range(50) for t in tasks for v in changes for s in suites)
    suites={s:many([s],CATEGORIES,range(10)) for s in SUITES}
    changes={v:many(SUITES,[v],range(10)) for v in CATEGORIES}
    cells={s+'_'+v:many([s],[v],range(10)) for s in SUITES for v in CATEGORIES}
    tasks={s+'_t'+str(t):many([s],CATEGORIES,[t]) for s in SUITES for t in range(10)}
    total=evaluate(events)
    units=[(q['native']['count'],q['terminal']['count']) for q in tasks.values()]
    rng=random.Random(20261231)
    samples=[[],[]]
    for _ in range(20000):
        x=y=0
        for j in range(40):
            n,e=units[int(40*rng.random())]
            x+=n
            y+=e
        samples[0].append(x)
        samples[1].append(y)
    for name,data in zip(('native','terminal'),samples):
        data.sort()
        total[name]['interval']=[data[500]/10000,data[19500]/10000]
    return dict(all=total,suites=suites,variants=changes,cells=cells,tasks=tasks)
