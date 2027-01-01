"""Describe the application-level results for all 50 RoboTwin tasks. No new hypothesis tests."""
import json,itertools,sys
from pathlib import Path
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
from program_verify import ROOT,load,A,M,check_keys,verify
pairs=(('show','text'),('show','view'),('view','text'))
def tabulate(rows,bank,report):
    check_keys(rows,bank)
    joint=defaultdict(dict)
    for item in rows:
        j=joint[item['id']]
        key=item['model'],item['arm']
        assert key not in j
        j[key]=item['native'] if item['valid'] else None
    assert len(joint)==473 and all(len(a)==6 for a in joint.values())
    drop={i for i,j in joint.items() if None in j.values()}
    assert drop==set(report['omitted'])
    groups=defaultdict(list)
    for row in bank:groups[row['task']].append(row['id'])
    assert len(groups)==50
    def summarize(ids):
        retained=sorted(set(ids)-drop)
        res={'starts':len(ids),'complete':len(retained),'policies':{}}
        for m in (*M,'both'):
            scope=M if m=='both' else (m,)
            data=[{a:joint[i][model,a] for a in A} for i in retained for model in scope]
            n=len(data)
            stats={a:sum(d[a] for d in data) for a in A}
            stats['n']=n
            for x,y in pairs:
                # The four cells are first display only, second display only, both, neither.
                z=[sum((d[x],d[y])==pattern for d in data) for pattern in [(1,0),(0,1),(1,1),(0,0)]]
                assert sum(z)==n and stats[x]==z[0]+z[2] and stats[y]==z[1]+z[2]
                stats[x+'-'+y]=z
            res['policies'][m]=stats
        return res
    out={'all':summarize(joint),'tasks':{task:summarize(ids) for task,ids in sorted(groups.items())}}
    assert sum(v['complete'] for v in out['tasks'].values())==out['all']['complete']==report['n']
    for m in (*M,'both'):
        s=out['all']['policies'][m]
        if s['n']==0:continue
        for a in (*A,'n'):
            assert sum(v['policies'][m][a] for v in out['tasks'].values())==s[a]==report['arms'][m][a]
        for x,y in pairs:
            tag=x+'-'+y
            r=report['contrasts'][m+'-'+tag]
            assert s[tag][:2]==[r['gains'],r['losses']]
            for task,item in out['tasks'].items():
                row=item['policies'][m]
                if not row['n']:
                    assert task not in r['tasks']
                else:
                    assert [row['n'],row[x]-row[y]]==r['tasks'][task]
    return out
def run():
    bank=load(ROOT/'records/program_starts.json.gz')
    rows=load(ROOT/'records/program.json.gz')
    report=verify(rows,load(ROOT/'reference/program.json'))
    return tabulate(rows,bank,report)
if __name__=='__main__':
    assert __debug__
    print(json.dumps(run(),indent=2,sort_keys=True))
