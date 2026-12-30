"""Post hoc object-level choices under helpful and misleading recommendations."""
import json,sys
from pathlib import Path
from collections import Counter
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here))
import audit as a
def study(name):
    t=a.load(here/(name+'.jsonl.gz'),name)
    return summarize_table(t)


def summarize_table(t):
    keys=sorted(t['text'])
    primary=a.matched(t,keys)
    others=sorted(set(keys)-set(primary))
    def summarize(kk,outcome):
        result={c:sum(outcome(c,k) for k in kk) for c in a.NORMAL}
        diffs=[(a.base(k),int(outcome('show',k))-int(outcome('text',k))) for k in kk]
        result.update(n=len(kk),tasks=len(a.blocks(diffs)),contrast=a.test(diffs))
        return result
    def b(c,k):
        r=t[c][k]
        return int(r['object']==r['two'][1])
    delta={c:Counter(b(c+'_moved',k)-b(c,k) for k in primary) for c in a.NORMAL}
    transitions={c:dict(toward=delta[c][1],away=delta[c][-1],unchanged=delta[c][0]) for c in a.NORMAL}
    def stable(c,k):
        o=t[c][k]['object']
        return o is not None and o==t[c+'_moved'][k]['object']
    def stable_right(c,k):
        return stable(c,k) and all(t[v][k]['right'] for v in (c,c+'_moved'))
    single=[k for k in primary if len(set(tuple(t[c][k]['two_right']) for c in a.MAIN))==1
            and sum(t['text'][k]['two_right'])==1]
    def chooses_target(c,k,want_valid):
        original=t['text'][k]
        goal=original['two_right'].index(True)
        recommended=goal if want_valid else 1-goal
        arm=c+('_moved' if recommended==1 else '')
        return t[arm][k]['object']==original['two'][goal]
    def harm(c,k):
        return int(chooses_target(c,k,True))-int(chooses_target(c,k,False))
    diffs=[(a.base(k),harm('text',k)-harm('show',k)) for k in single]
    def per_arm(kk):
        return dict(n=len(kk),correct={c:sum(t[c][k]['right'] for k in kk) for c in a.MAIN},
                    second={c:sum(b(c,k) for k in kk) for c in a.MAIN})
    strata={z:per_arm([k for k in primary if t['text'][k]['two_right']==q]) for z,q in a.STRATA.items()}
    tasks={s+'/'+str(i):per_arm([k for k in single if k[:2]==(s,i)]) for s,i in sorted(set(k[:2] for k in single))}
    return dict(overall=per_arm(primary),strata=strata,single_by_task=tasks,transitions=transitions,same_known=summarize(primary,stable),
        same_known_correct=summarize(primary,stable_right),
        ordinary_correct=summarize(primary,lambda c,k:t[c][k]['right']),
        ordinary_finish=summarize(primary,lambda c,k:t[c][k]['solved']),
        outside_finish=summarize(others,lambda c,k:t[c][k]['solved']),
        helpful=summarize(single,lambda c,k:chooses_target(c,k,True)),
        misleading=summarize(single,lambda c,k:chooses_target(c,k,False)),
        help_minus_mislead=a.test(diffs),
        both=summarize(single,lambda c,k:all(chooses_target(c,k,v) for v in (False,True))))
if __name__=='__main__':
    print(json.dumps({k:study(k) for k in ('qwen','gemma','fresh')},indent=2))
