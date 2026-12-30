"""Sensitivity analyses added after the prespecified reports. All start and task IDs are paired."""
import sys,json,csv,collections
from pathlib import Path
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D))
from recompute_independent import records,exact,subsamples
def analysis():
    rows,keys=records(D.parent)
    retried={s:{int(r['state']) for r in csv.DictReader(open(D/'episodes.csv'))
                   if r['study']==s and r['attempt']!='r1'} for s in 'gq'}
    assert retried==dict(g={58,65},q={67})
    retried['q'].update(g['seed'] for g in json.loads((D.parent/'replication/groups.json').read_bytes()) if g['accepted_attempt']!=1)
    ans={}
    for label,when,prune in [('finish',0,False),('omit',0,True),('ever',1,False)]:
        result=ans[label]={}
        for m,names in [('g',['guide','pause']),('q',['revised'])]:
            keep=[k for k in keys if not prune or k[-1] not in retried[m]]
            n=len(keep)
            rec=result[m]=dict(removed=sorted(retried[m]) if prune else [],starts=n,variants={})
            t=rec['variants']
            for v in names:
                def chg(x,k):return rows[m,v+'_'+x][k][when]-rows[m,'orig_'+x][k][when]
                show=[chg('show',k) for k in keep]
                text=[chg('text',k) for k in keep]
                paired=[a-b for a,b in zip(show,text)]
                r=collections.defaultdict(int)
                for k,d in zip(keep,paired):r[k[:2]]+=d
                sums=list(r.values())
                assert len(sums)==40
                b=sorted(sum(map(sums.__getitem__,idx))/n for idx in subsamples())
                num,den=exact(sums)
                t[v]=dict(show=sum(show),text=sum(text),shift=sum(sums),rate=sum(sums)/n,interval=[b[250],b[9750]],
                          p=num/den,increase=sum(x>0 for x in sums),decrease=sum(x<0 for x in sums),
                          tie=sums.count(0),suite_changes={s:sum(v for (suite,j),v in r.items() if s==suite) for s,j in r})
            max_p=0
            for i,v in enumerate(sorted(names,key=lambda k:t[k]['p'])):
                max_p=max(max_p,(len(names)-i)*t[v]['p'])
                t[v]['adjusted']=min(1,max_p)
    return ans
if __name__=='__main__':print(json.dumps(analysis(),indent=2,sort_keys=True))
