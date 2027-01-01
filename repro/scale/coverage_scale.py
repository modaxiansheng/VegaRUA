"""Coverage for a published six-cell comparison. No claim of a matched pipeline."""
import sys, json, gzip
from pathlib import Path
from statistics import mean
from collections import Counter
B=Path(__file__).resolve().parent
sys.path.insert(0,str(B))
from check_scale import loads,SUITES,VAR
def compute(data,reference):
    assert len(data)==12000
    suites=['libero_'+a+'_'+b for a in ['object','goal','spatial'] for b in ['swap','task']]
    assert [r['suite'] for r in reference['cells']]==suites
    assert reference['tasks_per_cell']==10 and reference['starts_per_task']==50
    def one(z):
        n=len(z);m=sum(v['measured'] for v in z)
        assert n and 0<=m<=n
        return dict(assignments=n,observed=m,missing=n-m,archived=sum(v['reused'] for v in z),
                    finish=sum(v['finish'] for v in z),end=sum(v.get('at_end',0) for v in z),native=sum(v['native'] for v in z))
    cells={}
    for suite in suites:
        block=[r for r in data if r['suite']==suite]
        assert len(block)==500 and {(r['task'],r['seed']) for r in block}=={(i,j) for i in range(10) for j in range(50)}
        cells[suite]=one(block)
    allcells=[r for r in data if r['suite'] in suites]
    total=one(allcells)
    assert total['assignments']==3000 and total['archived']==300
    for metric in ('finish','end','native'):
        assert sum(v[metric] for v in cells.values())==total[metric]
    spark=[w['reported_pct'] for w in reference['cells']]
    assert round(mean(spark),1)==reference['published_mean_pct']
    # All 2,000 standard starts and 10,000 PRO starts stay visible.
    base={b:one([r for r in data if r['variant']=='lib' and r['base']==b]) for b in SUITES}
    pro={b:one([r for r in data if r['variant']!='lib' and r['base']==b]) for b in SUITES}
    return dict(suites=suites,cells=cells,intersection=total,excl_archived=one([r for r in allcells if not r['reused']]),
                standard=base,pro=pro,source=reference['url'],reported_strict_pct=spark,reported_mean_pct=reference['published_mean_pct'])
def main():
    ref=json.loads((B.parent/'history/spark_v6.json').read_bytes())
    v=compute(loads(B/'records.jsonl.gz'),ref)
    print(json.dumps(v,sort_keys=True,indent=1))
if __name__=='__main__':
    assert __debug__
    main()
