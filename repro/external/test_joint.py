"""Run on generated request indicators, with ties and two independent sources of loss."""
from pathlib import Path
import itertools,json,sys,random,collections,math
sys.path.insert(0,str(Path(__file__).resolve().parent))
from joint import adjust,subsets,starts
def synthetic():
    case=[]
    for j,m,a in itertools.product(range(473),('qwen','gemma'),('text','show','view')):
        row=dict(id='test-%03d'%j,model=m,arm=a,native=int((j+int(a=='show')+int(m=='gemma'))%3==0),valid=True,task='task-%d'%(j%50))
        case.append(row)
    rank=starts(case)
    for r in case:
        if (rank[r['id']],r['model'],r['arm']) in {(3,'qwen','show'),(45,'gemma','text')}:
            r.update(valid=False,reason='recorder',native=None)
    out=subsets(case)
    assert out['all']['complete_starts']==465
    assert out['initial']['complete_starts']==36 and out['later']['complete_starts']==429
    assert len(out['all']['missing'])==8
    assert out['all']['counts']['both']['n_per_arm']==930
    shuffled=list(case)
    random.Random(5414).shuffle(shuffled)
    for s,meta in subsets(shuffled).items():
        assert meta['counts']==out[s]['counts']
        assert sorted(r['id'] for r in meta['missing'])==sorted(r['id'] for r in out[s]['missing'])
    records=[{'p':t} for t in [0,0,.001,.01,.05,1]+[.5]*34]
    corr=adjust({str(k):v for k,v in enumerate(records[:27])},{str(k):v for k,v in enumerate(records[27:39])},records[-1])
    assert len(corr)==40 and corr['base/0']['holm40']==corr['base/1']['holm40']==0
    assert math.isclose(corr['base/2']['holm40'],.038)
    assert math.isclose(corr['base/3']['holm40'],.37)
    assert corr['program/V-T']['holm40']==1
    print('Verified family-wide adjustment and original-shard omission with synthetic data.')
if __name__=='__main__':synthetic()
