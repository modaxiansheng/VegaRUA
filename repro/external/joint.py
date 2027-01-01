"""Sensitivity only. Preserve each locked family and recompute an additional 40-way adjustment."""
import sys,csv,json,hashlib,math,itertools
from pathlib import Path
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parent))
from independent import ROOT,load,holm,compare
import program_verify as program
def adjust(core,neutral,primary):
    assert len(core)==27 and len(neutral)==12
    raw={'base/'+k:val['p'] for k,val in core.items()}
    raw.update({'outline/'+k:val['p'] for k,val in neutral.items()})
    raw['program/V-T']=primary.get('p',1.)
    assert len(raw)==40 and all(math.isfinite(v) and 0<=v<=1 for v in raw.values())
    adj=holm(raw)
    for k,p in raw.items():
        # Holm is the maximum of the individual sequential thresholds seen up to this value.
        v=max(t*sum(z>=t for z in raw.values()) for t in set(raw.values()) if t<=p)
        compare(adj[k],min(1.,v))
    return {k:dict(p=p,holm40=adj[k]) for k,p in sorted(raw.items())}
def starts(rows):
    ids={r['id'] for r in rows}
    rank={k:i%120 for i,k in enumerate(sorted(ids,key=lambda k:program.digest('program-shard-v1/'+k)))}
    assert len(ids)==473 and Counter(Counter(rank.values()).values())=={3:7,4:113}
    return rank
def subsets(rows):
    """Descriptive check, remove *all* initial ten rank pairs regardless of their outcomes."""
    rank=starts(rows)
    earlier={k for k,i in rank.items() if i<10}
    assert len(earlier)==40
    intact=set(rank)-{r['id'] for r in rows if not r['valid']}
    stats={}
    for period,cohort in [('all',set(rank)),('initial',earlier),('later',set(rank)-earlier)]:
        use=cohort&intact
        members=[r for r in rows if r['id'] in use]
        failures=[dict(id=r['id'],policy=r['model'],condition=r['arm'],reason=r['reason'])
                  for r in rows if r['id'] in cohort and not r['valid']]
        assert len(members)==len(use)*6
        out=dict(assigned=len(cohort),complete_starts=len(use),complete_tasks=len({r['task'] for r in members}),
                 missing=failures,counts={})
        for label,models in [('both',program.M),*[(m,(m,)) for m in program.M]]:
            counts={a:sum(r['native'] for r in members if r['model'] in models and r['arm']==a) for a in program.A}
            total=len(use)*len(models)
            out['counts'][label]=dict(n_per_arm=total,**counts,
                v_minus_t=(counts['show']-counts['text'])/total if total else None,
                v_minus_p=(counts['show']-counts['view'])/total if total else None)
        stats[period]=out
    for m in ['both',*program.M]:
        for key in ('n_per_arm',*program.A):
            v=lambda tag:stats[tag]['counts'][m][key]
            assert v('initial')+v('later')==v('all')
    return stats
def run():
    ref=ROOT/'reference'
    base=load(ref/'independent.json')
    outline=load(ref/'neutral_verify.json')
    whole=load(ref/'program_verify.json')
    prog=load(ROOT/'records/program.json.gz')
    subjects=load(ROOT/'records/program_starts.json.gz')
    program.check_keys(prog,subjects)
    with open(ROOT/'records/census.csv',encoding='utf8',newline='') as f:
        census={r['id']:r for r in csv.DictReader(f) if r['domain']=='twin' and r['source_rgb']}
    assert {s['id'] for s in subjects}==set(census)
    for s in subjects:
        for key in ('seed','task','split','domain','ep','group','id'):
            assert str(s[key])==census[s['id']][key]
    primary=whole['contrasts'].get('both-show-text',{})
    subset=subsets(prog)
    assert subset['all']['complete_starts']==whole['n']
    if primary:compare(subset['all']['counts']['both']['v_minus_t'],primary['estimate'])
    return dict(family=adjust(base,outline,primary),program_shards=subset)
if __name__=='__main__':
    assert __debug__
    print(json.dumps(run(),sort_keys=True,indent=2,allow_nan=False))
