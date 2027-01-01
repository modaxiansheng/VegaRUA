"""Independent locked-arm census and cluster-interval audit. No simulator or GPU."""
import gzip, json, itertools, random, math, re, sys, hashlib
from pathlib import Path
from collections import defaultdict
B=Path(__file__).resolve().parent
SUITES=('libero_spatial','libero_object','libero_goal','libero_10')
CAP=(220,280,300,520)
VAR=('lib','swap','object','task','lan','env')
METRICS=('native','finish')
COST=('steps','requests','wall_s','input_tokens','output_tokens')
def loads(path):
    with gzip.open(path,'rt',encoding='utf-8') as f:return [json.loads(line) for line in f]
def requested():
    for ix,(base,cap) in enumerate(zip(SUITES,CAP)):
        for p,task,tr in itertools.product(VAR,range(10),range(50)):
            suite=base if p=='lib' else base+'_'+p
            if p=='lib':index=tr*500+10*ix+task
            else:
                old=tr<5 and p!='env'
                if p=='env':start=200+tr
                elif old:start=(VAR.index(p)-1)*5+tr
                else:start=20+(VAR.index(p)-1)*45+tr-5
                index=40*start+30-10*ix+task
            yield dict(base=base,suite=suite,task=task,seed=tr,variant=p,cap=cap,
                tag=f'{suite}_t{task}_s{tr}',sample_seed=1234+index*2000,
                reused=(p not in ('lib','env') and tr<5))
def truth(rows,earlier):
    spec={r['tag']:r for r in requested()}
    assert len(rows)==len(spec)==12000
    past={(r['suite'],r['task'],r['seed']):r for r in earlier if r['cell']=='show'}
    assert len(past)==800 and sum(int(r['solved']) for r in past.values())==386
    used=set();seeds=set();old=0
    for r in rows:
        key=r['tag']
        assert key not in used and key in spec
        used.add(key)
        for name,val in spec[key].items():assert type(r[name])==type(val) and r[name]==val,(key,name)
        tup=(r['suite'],r['task'],r['seed'])
        assert (tup in past)==r['reused']
        j=(r['variant']=='lib',r['sample_seed'])
        assert j not in seeds
        seeds.add(j)
        assert type(r['measured'])==bool
        assert all(type(r[n])==int and r[n] in (0,1) for n in METRICS)
        if not r['measured']:
            assert not r['reused'] and r['status'] in ('loss','issue')
            assert r['native']==r['finish']==0 and not any(m in r for m in COST)
            continue
        assert r['status'] in ('completed','call_budget')
        assert type(r['at_end'])==int and 0<=r['finish']<=r['at_end']<=r['native']<=1
        assert all(type(r[n])==int and r[n]>=0 for n in COST if n!='wall_s')
        assert type(r['wall_s']) in (float,int) and math.isfinite(r['wall_s']) and r['wall_s']>=0
        assert r['steps']<=r['cap'] and r['requests']>0
        assert set(r['images'])=={'cam_head.png','cam_right_wrist.png'}
        assert all(re.fullmatch('[0-9a-f]{64}',h) for h in [r['prompt'],*r['images'].values()])
        if r['reused']:
            q=past[tup]
            assert q['solved']==r['finish'] and q['solved_ever']==r['native']
            assert all(q[k]==r[k] for k in COST if k!='wall_s')
            assert abs(q['policy_wall_s']-r['wall_s'])<1e-7
            old+=1
    assert len(seeds)==12000 and old==800
def tabulate(data,ci=False):
    n=len(data);obs=[r for r in data if r['measured']]
    z=n-len(obs)
    # Keep all repeated starts and perturbations together in each base task.
    tasks=defaultdict(list)
    for r in data:tasks[(r['base'],r['task'])].append(r)
    blocks=[tasks[k] for k in sorted(tasks)]
    k=len(blocks);m=n//k
    assert all(len(b)==m for b in blocks)
    row=dict(n=n,tasks=k,reused=sum(r['reused'] for r in data),measured=n-z,unobserved=z)
    for metric in METRICS:
        values=[sum(r[metric] for r in cell if r['measured']) for cell in blocks]
        total=sum(values)
        mu=math.fsum(v/m for v in values)/k
        assert abs(mu-total/n)<1.e-13
        row[metric]=dict(success=total,mean=total/n,observed=(total/len(obs) if obs else None),upper=(total+z)/n)
    if ci:
        # Same uniform draws for each endpoint. Construct the resamples by index.
        x=[sum(v['native'] for v in cell if v['measured']) for cell in blocks]
        y=[sum(v['finish'] for v in cell if v['measured']) for cell in blocks]
        gen=random.Random(202612301806).random
        a=[];b=[]
        for _ in range(10000):
            xn=xf=0
            for j in range(k):
                ix=int(gen()*k);xn+=x[ix];xf+=y[ix]
            a.append(xn);b.append(xf)
        for endpoint,h in zip(METRICS,[a,b]):
            h.sort()
            row[endpoint]['ci']=[h[249]/n,h[9749]/n]
    return row
def calculate(rows,changed):
    assert len(changed)==35
    a=[r for r in rows if r['variant']=='lib']
    b=[r for r in rows if r['variant']!='lib']
    c=[r for r in b if r['variant']=='env' and (r['base'],r['task']) in changed]
    d=[r for r in b if not r['reused']]
    e=[r for r in b if r['reused']]
    assert list(map(len,(a,b,c,d,e)))==[2000,10000,1750,9200,800]
    out=dict(libero=tabulate(a,True),pro=tabulate(b,True),env_changed=tabulate(c,True),
             pro_new=tabulate(d,True),old=tabulate(e),by_perturbation={},by_suite={},cost={})
    for p in VAR:
        subset=[r for r in rows if r['variant']==p]
        out['by_perturbation'][p]=out['libero'] if p=='lib' else tabulate(subset,True)
        for base in SUITES:
            block=[r for r in subset if r['base']==base]
            assert len(block)==500
            out['by_suite'][p+'-'+base]=tabulate(block)
    for name,rr in [('libero',a),('pro_new',d),('pro_earlier',e)]:
        out['cost'][name]={k:sum(v[k] for v in rr if v['measured']) for k in COST}
    return out
def compare(got,want):
    if type(got)==dict:
        assert set(got)==set(want)
        for k in got:compare(got[k],want[k])
    elif type(got)==list:
        assert len(got)==len(want)
        for a,b in zip(got,want):compare(a,b)
    elif type(got)==float:
        assert math.isclose(got,want,rel_tol=1e-12,abs_tol=1e-14)
    else:assert type(got)==type(want) and got==want
def review(path=B):
    assert __debug__
    plan=json.loads((path/'environment.json').read_bytes())
    assert len(plan)==40 and len({(q['base'],q['task']) for q in plan})==40
    assert all((q['original']!='living_room_table')==q['changed'] for q in plan)
    changed={(q['base'],q['task']) for q in plan if q['changed']}
    rows=loads(path/'records.jsonl.gz')
    past=loads(path.parent/'closed/pro.jsonl.gz')
    truth(rows,past)
    verified=calculate(rows,changed)
    compare(verified,json.loads((path/'summary.json').read_bytes()))
    print('Verified 12,000 unique assignments, 800 archived episodes, both endpoints, technical losses, task intervals, 24 cells and totals.')
    return verified
if __name__=='__main__':
    assert len(sys.argv)==1
    review()
