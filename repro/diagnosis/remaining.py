"""Post hoc failure accounting for the previously released LIBERO panels.

Outcome and first accepted request are not interchangeable. Flags after intervention
are descriptive. Do not interpret counts as failures that an intervention would fix.
"""
from pathlib import Path
import json,gzip,collections,sys
folder=Path(__file__).resolve().parents[1]
def stage(row):
    if row['solved']:return 'success'
    if row['solved_ever']:return 'goal_seen_no_finish'
    if not row['doubt']:return 'no_report'
    if not row['picked']:return 'no_pick_after_report'
    if row['object'] is None:
        assert row['right'] is False
        return 'unknown'
    return 'pending_goal' if row['right'] else 'other'
categories=['success','goal_seen_no_finish','no_report','no_pick_after_report','pending_goal','other','unknown']
def summarize(rows):
    counts=collections.Counter(stage(row) for row in rows)
    assert set(counts)<=set(categories)
    assert sum(counts.values())==len(rows)
    assert sum(r['solved_ever'] for r in rows)==counts['success']+counts['goal_seen_no_finish']
    assert all(not r['solved'] or r['solved_ever'] for r in rows)
    return dict(n=len(rows),**{k:counts[k] for k in categories})
def run():
    official=json.loads((folder/'closed/audit.json').read_bytes())
    official['qnew']=json.loads((folder/'replication/replication.json').read_bytes())['main']
    out={}
    for source,key in [('closed/fresh','fresh'),('replication/qwen_revised','qnew'),('closed/pro','pro')]:
        with gzip.open(folder/(source+'.jsonl.gz'),'rt',encoding='utf8') as reader:rows=list(map(json.loads,reader))
        record={}
        for arm in ['show','text']:
            group=[r for r in rows if r['cell']==arm]
            assert len({(r['suite'],r['task'],r['seed']) for r in group})==len(group)==(800 if key=='pro' else 960)
            suites=sorted(set(d['suite'] for d in group))
            total=summarize(group)
            split={s:summarize([d for d in group if d['suite']==s]) for s in suites}
            for k,t in total.items():assert t==sum(v[k] for v in split.values())
            ref=official[key]['cells'][arm]
            assert total['success']==ref['solved']
            assert total['success']+total['goal_seen_no_finish']==ref['solved_ever']
            if arm=='show':
                unseen=[d for d in group if stage(d)=='no_report']
                assert all(d['doubt'] is False for d in unseen)
            record[arm]=dict(all=total,suites=split)
        out[key]=record
    return out
if __name__=='__main__':
    assert __debug__
    print(json.dumps(run(),sort_keys=True,indent=2))
