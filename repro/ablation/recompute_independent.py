"""Independent CPU reconstruction of the two frozen LIBERO ablation studies. Standard library only."""
import csv,hashlib,math,sys,json,random,gzip,re
from pathlib import Path
from collections import defaultdict,Counter
from functools import lru_cache
D=Path(__file__).resolve().parent

def get(path):return json.loads(path.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def idx(tag):
    a=re.fullmatch('(libero_(?:goal|object|10|spatial))_t([0-9])_s([0-9]+)',tag)
    assert a
    return a[1],int(a[2]),int(a[3])

def records(folder):
    rows=defaultdict(dict)
    visits=Counter()
    for line in csv.DictReader(open(D/'episodes.csv')):
        k=idx(line['tag'])
        assert str(k[-1])==line['state'] and 50<=k[-1]<=73
        study,arm=line['study'],line['arm']
        assert study in ('g','q')
        kind=rows[study,arm]
        assert k not in kind
        pair=int(line['finish_success']),int(line['solved_within_budget'])
        assert all(z in (0,1) for z in pair) and pair[0]<=pair[1]
        kind[k]=pair
        visits[study,arm,k[-1],line['attempt']]+=1
    assert len(rows)==10 and len(visits)==240 and all(n==40 for n in visits.values())
    assert Counter(a[-1] for a in visits)==Counter({'r1':236,'-r2':4})
    for m,arm,f in [('q','revised','replication/qwen_revised'),('g','old_orig','paired/original'),('g','old_full','closed/fresh')]:
        with gzip.open(folder/(f+'.jsonl.gz'),'rt') as file:
            for a in map(json.loads,file):
                if a['cell'] not in ('show','text'):continue
                k=a['suite'],a['task'],a['seed']
                col=rows[m,arm+'_'+a['cell']]
                assert k not in col
                col[k]=(int(a['solved']),int(a['solved_ever']))
    keys=[(s,t,i) for s in ('libero_10','libero_goal','libero_object','libero_spatial') for t in range(10) for i in range(50,74)]
    assert len(rows)==16 and all(sorted(v)==keys for v in rows.values())
    return rows,keys

def exact(counts):
    # Multiplying factors (1 + x^(2d)) counts all sign assignments, including ties and zero sums.
    sizes=list(map(abs,counts))
    bound=sum(sizes)
    low=abs(sum(counts))
    coeff=[1]
    for d in sizes:
        extra=[0]*(2*d)
        coeff=[a+b for a,b in zip(extra+coeff,coeff+extra)]
    assert sum(coeff)==1<<len(sizes)
    exceed=sum(n for j,n in enumerate(coeff) if abs(j-bound)>=low)
    return exceed,1<<len(sizes)

@lru_cache(maxsize=1)
def subsamples():
    rng=random.Random(0)
    # Same integer task resamples as choices(range(40),k=40), independent implementation.
    return [[int(40*rng.random()) for j in range(40)] for k in range(10000)]

def test(values):
    assert len(values)==960
    sums=[sum(values[k:k+24]) for k in range(0,len(values),24)]
    n,d=exact(sums)
    boot=sorted(sum(map(sums.__getitem__,b)) for b in subsamples())
    return dict(total=sum(sums),n=960,tasks=len(sums),delta=sum(sums)/960,
                ci95=[boot[j]/960 for j in (250,9750)],p=n/d,flips_at_least_as_extreme=n,total_flips=d,
                by_task=sums,leave_one_range=[(sum(sums)-v)/936 for v in (max(sums),min(sums))])

def compare(result,e):
    assert e['tasks']==result['tasks']==40 and e['n']==result['n']==960
    assert round(result['delta'],4)==e.get('mean',e.get('diff'))
    assert round(result['p'],5)==e['p']
    assert [round(x,4) for x in result['ci95']]==e['ci95']

def main(folder):
    pins={'g':'23868341b854fb2d41269c5d0cc5a54273a218d8f252948e93f30af7ed06b3ac',
          'q':'2e339bec16c996e0d41387ddc9886894ce17c6f6eb1d86ec96c312cc37134703'}
    rows,keys=records(folder)
    result={}
    for m,pin in pins.items():
        src=D/('RESULT_abl_'+m+'.json')
        assert pin==sha(src)
        report=get(src)
        assert report['n']==960 and not report['states_left_out'] and report['states_counted']==24
        assert all(len(a)==1 and a[0]['reason']=='context' for a in report['failed_attempts'].values())
        success={a:[r[k][0] for k in keys] for (study,a),r in rows.items() if study==m}
        assert {a:sum(seq) for a,seq in success.items()}==report['solved']
        assert {a:sum(x[1] for x in r.values()) for (s,a),r in rows.items() if s==m}==report['solved_within_budget']
        for field in ('per_task','per_suite'):
            rec=defaultdict(Counter)
            for j,(suite,t,_) in enumerate(keys):
                name=suite if field=='per_suite' else f'{suite} {t}'
                rec[name]['starts']+=1
                for a in success:rec[name][a]+=success[a][j]
            assert dict(rec)==report[field]
        def diff(x,y):return list(map(int.__sub__,x,y))
        def U(name):return diff(success[name+'_show'],success[name+'_text'])
        def term(a):return U(a[2:]) if a.startswith('U_') else success[a]
        resolved={}
        for name,t in report['gain_of_pictures'].items():
            out=test(U(name))
            compare(out,t);resolved['U_'+name]=out
        for key,t in {**report['primary'],**report['beside']}.items():
            first,second=key.split(' - ')
            x,y=term(first),term(second)
            z=diff(x,y)
            res=test(z)
            compare(res,t)
            if 'a' in t:assert t['a']==sum(x) and t['b']==sum(y)
            resolved[key]=res
        for key,t in report.get('new_versus_old',{}).items():
            delta=diff(success[key],success['old_'+key])
            res=test(delta)
            compare(res,t['new_minus_old'])
            assert [delta.count(1),delta.count(-1),sum(map(abs,delta))]==[t['only_new'],t['only_old'],t['disagree']]
            resolved['repeat '+key]=res
        top=sorted(report['primary'],key=lambda name:resolved[name]['p'])
        running=0.
        for i,k in enumerate(top):
            t=resolved[k]
            running=min(1.,max(running,(len(top)-i)*t['p']))
            if m=='g':assert round(running,5)==report['primary'][k]['p_holm']
            t['test_p']=running
            t['holds']=bool(t['delta']>0 and running<.05)
            assert t['holds']==report['primary'][k]['holds']
        extra={}
        if m=='g':
            for a,b in [('U_pause','U_guide'),('pause_show','orig_text')]:
                extra[a+' - '+b]=test(diff(term(a),term(b)))
        result[m]=dict(sentence=report['sentence'],success=report['solved'],within=report['solved_within_budget'],
                       confirmatory=list(report['primary']),contrasts=resolved,posthoc=extra)
    return result
if __name__=='__main__':
    assert __debug__
    print(json.dumps(main(Path(sys.argv[1]) if len(sys.argv)>1 else D.parent),sort_keys=True,indent=2))
