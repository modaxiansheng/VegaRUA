"""Reproduce the family counts of one blind assistant screen. No policy outputs."""
import collections,gzip,hashlib,json
from pathlib import Path
def counts():
    z=json.loads(gzip.decompress((Path(__file__).resolve().parent/'records/paired_roles.json.gz').read_bytes()))
    h=lambda b:hashlib.sha256(b).hexdigest()
    raw=''.join(json.dumps([a['index'],*list(a['displayed']),a['basis']],ensure_ascii=False)+'\n' for a in z['rows'])
    assert h(raw.encode())==z['files']['labels.jsonl']
    unmapped=[{k:v for k,v in a.items() if k not in ('displayed','basis')} for a in sorted(z['rows'],key=lambda x:x['index'])]
    assert h(json.dumps(unmapped,ensure_ascii=False,indent=1,sort_keys=True).encode())==z['files']['assignment.json']
    assert len(z['rows'])==91
    out={}
    for d,n in (('casa',49),('dojo',42)):
        rr=[a for a in z['rows'] if a['domain']==d]
        assert len(rr)==len(set(a['group'] for a in rr))==n
        assert all(a['randomized']==(h(('role-permute-v1/'+a['id']).encode())[0] in '89abcdef') for a in rr)
        cc=[a['displayed'] for a in rr]
        def bounds(t):
            return [sum(c.count('Y')>=t for c in cc),sum(c.count('N')<=2-t for c in cc)]
        out[d]=dict(n=n,displayed=dict(sorted(collections.Counter(cc).items())),
            both=sum(c=='YY' for c in cc),one=sum(sorted(c)==['N','Y'] for c in cc),
            neither=cc.count('NN'),unresolved=sum('U' in c for c in cc),
            at_least_one=bounds(1),two=bounds(2))
        assert sum(out[d][t] for t in ('both','one','neither','unresolved'))==n
    return out
if __name__=='__main__':print(json.dumps(counts(),indent=1))
