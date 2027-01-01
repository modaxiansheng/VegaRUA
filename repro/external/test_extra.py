from pathlib import Path
import sys,json,copy
sys.path.insert(0,str(Path(__file__).resolve().parent))
from test_statistics import design
import independent as ind,extra
def main():
    records,reports=design()
    cues={d:{r['id']:dict(arm_cue=i%3==0) for i,r in enumerate(records['x3'][d])} for d in ind.DOMAINS}
    ref=ind.all_checks(records,reports)
    a=extra.analyze(records,cues,ref)
    assert len(json.dumps(a,allow_nan=False,sort_keys=True))
    assert len(a['blocks']['qwen']['groups'])==5
    for d in ind.DOMAINS:
        for name in ('pooled','qwen','gemma'):
            source=reports['x3'][d]
            k=a[d][name]['check']['complete']
            s=source.get('complete_pairs') if name=='pooled' else source['secondary'][name].get('complete_pairs')
            if s:
                for metric in ind.FIX:ind.compare(k[metric]['delta'],s[metric]['delta'])
    # B entirely due to omissions must never be called a reduction in sensitivity.
    fixed=copy.deepcopy(records['x3']['twin'])
    for i,r in enumerate(fixed):
        for m in ind.POLICIES:
            for t in r['native'][m]:
                for a in ind.SETTINGS:t[a]=int(a.endswith('1'))
                if i%2==0:t['V1']=None
    c=extra.switches(fixed,'twin',ind.POLICIES)
    assert c['all']['B']['delta']>0 and c['complete']['B']['delta']==0
    e=extra.expert(fixed,ind.POLICIES)
    assert e['balanced']['n']==2*e['ordinary']['n']
    print('Supplementary design, pairing, missingness and stratification checked on simulations.')
if __name__=='__main__':main()
