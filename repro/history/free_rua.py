"""Post hoc descriptive overlap with Free-RUA, Table 2. Reuse only the historical PRO panel."""
import json,csv,gzip,sys,argparse
from pathlib import Path
from collections import Counter

HERE=Path(__file__).resolve().parent
ORDER=('swap','lan','task','object')
SCORES=('finish','solved_at_end','solved_within_budget')
def rows():
    result={}
    with gzip.open(HERE/'episodes.csv.gz','rt',newline='',encoding='utf8') as f:
        for r in csv.DictReader(f):
            if r['panel']!='PRO':continue
            k=(r['suite'],int(r['task']),int(r['state']),r['arm'])
            assert k not in result
            v=tuple(int(r[t]) for t in SCORES)
            assert set(v)<={0,1} and list(v)==sorted(v)
            result[k]=v
    assert len(result)==1600
    return result

def main():
    paper=json.loads((HERE/'free_rua_v1.json').read_bytes())
    assert paper['setting_order']==list(ORDER)
    assert paper['denominator']==80 and sum(paper['reported'])==paper['total']
    assert len(paper['reported'])==4 and all(0<=x<=20 for x in paper['reported'])
    source=rows()
    output={}
    for arm in ('text','show'):
        raw=[]
        for d in ORDER:
            outcomes=[source['libero_object_'+d,t,i,arm] for t in range(10) for i in [0,1]]
            assert len(outcomes)==20
            raw.append([sum(t) for t in zip(*outcomes)])
        output[arm]={k:dict(by_condition=list(v),total=sum(v)) for k,v in zip(SCORES,zip(*raw))}
    assert set(range(5))=={k[2] for k in source}
    return dict(post_hoc=True,per_condition=20,total_per_arm=80,vegarua=output,free_rua=paper)

def tex(data):
    for m in ('text','show'):
        for s,label in [('finish','Finish'),('solved_within_budget','Within budget')]:
            rec=data['vegarua'][m][s]
            print(' & '.join(['VegaRUA '+m,label]+list(map(str,rec['by_condition']))+[str(rec['total'])])+r'\\')
    print(r'\midrule')
    r=data['free_rua']
    print(' & '.join(['Free-RUA','Deadline']+list(map(str,r['reported']))+[str(r['total'])])+r'\\')

if __name__=='__main__':
    assert __debug__
    ap=argparse.ArgumentParser()
    ap.add_argument('--tex',action='store_true')
    args=ap.parse_args()
    if args.tex:tex(main())
    else:print(json.dumps(main(),indent=2,sort_keys=True))
