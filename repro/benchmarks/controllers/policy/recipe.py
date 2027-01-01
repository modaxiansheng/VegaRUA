"""Per-observation ranker and frozen LIBERO dispatch."""
import numpy as np
from scipy.optimize import linear_sum_assignment
from packaging_prior import refine
PRET='75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2'
MODEL=PRET

def token(h):
    if type(h) is not str or len(h)!=64 or any(c not in '0123456789abcdef' for c in h):
        raise ValueError('digest')
    return h

def basket(text):
    from v200_route import changed
    use='basket' in ' '.join(text.casefold().strip(' .?!').split())
    if use:assert changed(text)
    return use

def rank(data,proof,pieces):
    import numpy as np
    from scipy.optimize import linear_sum_assignment
    from packaging_prior import refine
    assert data['revision']==PRET and data['candidates']==[q.short() for q in pieces]
    token(proof)
    if data['action'] is None:
        return dict(reason='insufficient visible candidates')
    words=data['action']['words']
    assert len(words) in [2,3] and words[-1]=='basket'
    mat=np.asarray(data['other']['all'])[:len(words)]
    rivals=np.asarray([e['other'] for e in data['other']['exceptions']])
    score=.25*mat+.75*(mat-rivals) if len(words)>2 else mat-.85*np.maximum(0.,rivals-mat-.25)
    i,j=linear_sum_assignment(-score)
    assert i.tolist()==list(range(len(words))) and len(j)==len(set(j))
    prior=dict(words=words,order=j.tolist(),candidates=data['candidates'],proof=proof)
    return refine(data,prior,pieces)

class Bridge:
    def __init__(self,table):
        self.table=table
        self.used=False
    def run(self,robot,words,views,tag):
        from frozen_food import visible
        from p2_basket import run
        assert not self.used and tag=='menu_pre200' and set(self.table)=={visible(words,views)}
        self.used=True
        return run(robot,words,views,self.table)

def apply(robot,words,views,table):
    import updated200,candidate200,food130
    assert updated200.candidate200 is candidate200 and candidate200.food_roof is food130
    want=basket(words)
    assert len(table)==int(want)
    bridge=Bridge(table)
    try:
        # One case at a time in each simulator process, never shared across threads.
        candidate200.food_roof=bridge
        decision=updated200.execute(robot,words,views)
    finally:
        candidate200.food_roof=food130
    assert bridge.used==want
    return decision

def match(item):
    if item['action'] is None:return dict(reason='insufficient visible candidates')
    words=item['action']['words']
    assert len(words) in (2,3)
    logits=np.array(item['other']['all'])[:len(words)]
    rivals=np.array([e['other'] for e in item['other']['exceptions']])
    score=.25*logits+.75*(logits-rivals) if len(words)>2 else logits-.85*np.maximum(0.,rivals-logits-.25)
    i,b=linear_sum_assignment(-score)
    assert list(i)==list(range(len(words))) and len(set(b))==len(words)
    return dict(words=words,order=b.tolist())

def resolve(raw,proof,pieces):
    from packaging_prior import refine
    assert raw['revision']==MODEL and raw['candidates']==[v.short() for v in pieces]
    prior=dict(**match(raw),proof=token(proof),candidates=raw['candidates'])
    return refine(raw,prior,pieces)
