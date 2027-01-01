"""Reconcile frozen semantic evidence with simple package geometry. No episode identifiers."""
import numpy as np
from scipy.optimize import linear_sum_assignment

def plausible_tin(p):
    # Short supermarket tins present a near-square footprint, unlike flat packets or bottles.
    return (.042<p.width<.117 and .055<p.height<.14 and
            p.length<1.35*p.width and 1.02<p.height/p.width<2.15)
def kind(query):
    tokens=set(query.casefold().split())
    if tokens.intersection({'soup','beans','tinned','canned','corn','tuna'}):return 'tin'
    if 'tomato' in tokens and 'sauce' in tokens:return 'cooking'
    return 'other'
def refine(raw,prior,pieces):
    if prior.get('reason'):return dict(prior)
    words=prior['words']
    assert words==raw['action']['words'] and words[-1]=='basket'
    assert len(pieces)==len(raw['candidates']) and [p.short() for p in pieces]==prior['candidates']
    v=raw['other']['lexicon']
    n=len(words)
    mat=np.asarray(raw['other']['all'],float)
    assert mat.shape==(n+len(v),len(pieces)) and np.isfinite(mat).all()
    tin=[j for j,p in enumerate(pieces) if plausible_tin(p)]
    typed=[kind(s) for s in words[:-1]]
    pending=[i for i,x in enumerate(typed) if x!='other']
    assigned=prior['order'].copy()
    # Keep identifications of unrelated items fixed. Reserve one distinct match per noun.
    taken={j for i,j in enumerate(assigned) if i not in pending}
    pool=[j for j in tin if j not in taken]
    if not pending or len(pool)<len(pending):return dict(prior)
    values=[]
    for i in pending:
        if typed[i]=='cooking':
            # When a condiment bottle competes, the exact phrase "tomato sauce" is
            # less specific than the staple ingredient names on similar tins.
            score=mat[i]+.25*(mat[n+v.index('tomato paste')]+mat[n+v.index('tomato')])
        else:
            score=mat[i]
            if 'soup' in words[i] and 'tomato' not in words[i]:
                # Compare against a common canned-food alternative. Absolute text
                # scores on an occluded second row are less reliable.
                score=score-mat[n+v.index('tomato sauce')]
        values.append(score[pool])
    i,j=linear_sum_assignment(-np.asarray(values))
    assert len(i)==len(pending)
    for ix,jx in zip(i,j):assigned[pending[ix]]=pool[jx]
    assert len(set(assigned))==n
    return dict(prior,order=assigned)
