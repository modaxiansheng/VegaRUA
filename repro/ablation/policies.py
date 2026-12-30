"""Supplementary policy comparison on Fresh. This analysis was planned after both marginal results were known."""
import sys,json
from pathlib import Path
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D))
from recompute_independent import records,test

def estimate():
    r,keys=records(D.parent)
    def gain(m,v,k):return r[m,v+'_show'][k][0]-r[m,v+'_text'][k][0]
    estimates={}
    for prefix in ('','old_'):
        name='new' if not prefix else 'earlier'
        g=[gain('g',prefix+'full',k)-gain('g',prefix+'orig',k) for k in keys]
        q=[gain('q','revised',k)-gain('q','orig',k) for k in keys]
        assert sum(q)==8 and sum(g)==(112 if prefix else 127)
        res=test([a-b for a,b in zip(g,q)])
        estimates[name]=dict(gemma=sum(g),qwen=sum(q),result=res)
    return estimates
if __name__=='__main__':print(json.dumps(estimate(),indent=2,sort_keys=True))
