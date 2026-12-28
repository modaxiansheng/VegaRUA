"""Exploratory checks on a fixed episode table. No replacement of planned tests."""
import sys,json
from pathlib import Path
from collections import Counter
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import audit as a
def evaluate(name):
    t=a.load(HERE/(name+'.jsonl.gz'),name)
    keys=sorted(t["text"])
    omitted={"qwen":[21,31,32,35],"gemma":[28],"fresh":sorted({x['seed'] for x in json.loads((HERE/'fresh_retries.json').read_text())})}[name]
    kept={c:{k:r for k,r in rows.items() if k[2] not in omitted} for c,rows in t.items()}
    repeat=a.audit(kept,name)
    matched=a.matched(t,keys)
    linked=[k for k in matched if all(t[c][k]["linked"] for c in a.MAIN)]
    def local(r):
        b=r["two"]
        return int(r["picked"] and len(b)==2 and None not in b and b[0]!=b[1] and r["object"]==b[1])
    def gap(fun,ks):
        diffs=lambda k,c:fun(t[c+"_moved"][k])-fun(t[c][k])
        return a.test([(a.base(k),diffs(k,"text")-diffs(k,"show")) for k in ks])
    def origsecond(k,c):
        return int(t[c][k]['picked'] and t[c][k]['object']==t['text'][k]['two'][1])
    eligible=[k for k in keys if len(t['text'][k]['two'])==2 and None not in t['text'][k]['two'] and len(set(t['text'][k]['two']))==2]
    unreconciled=[k for k in eligible if k not in matched]
    q=a.test([(a.base(k),sum(s*origsecond(k,c) for c,s in zip(a.MAIN,[-1,1,1,-1]))) for k in eligible])
    ab_only=a.effects(t,[k for k in matched if k[2] not in (set(omitted)-{32} if name=='qwen' else set(omitted))])[0]
    return dict(omit_primary_retries=ab_only,removed_indices=omitted,removed={k:repeat[k] for k in ("primary","warning","episodes","normal")},
                linked=a.effects(t,linked)[0],all_states_second=gap(local,keys),
                all_states_second_counts={c:sum(local(t[c][k]) for k in keys) for c in a.MAIN},
                all_states_right=gap(lambda r:int(r["right"] is True),keys),
                all_states_finish=gap(lambda r:int(r["solved"]),keys),
                reference_b=dict(n=len(eligible),extra=len(unreconciled),interaction=q),
                tasks={c:sum(len(t[c][k]['two'])==2 and None not in t[c][k]['two'] and len(set(t[c][k]['two']))==2 for k in keys)for c in a.MAIN})
if __name__=="__main__":
    print(json.dumps({k:evaluate(k) for k in ('qwen','gemma','fresh')},indent=2))
