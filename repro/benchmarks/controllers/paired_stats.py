"""Paired exploratory checks on completed runs. No dependency on simulators or their reports."""
import random, statistics
from collections import Counter
from math import comb
def exact(changes):
    """Cluster sign flips using the distribution of a sum of independent signs."""
    assert changes and all(type(x) is int for x in changes)
    bins=Counter(abs(x) for x in changes)
    ways={0:1}
    for magnitude,n in sorted(bins.items()):
        new=Counter()
        for val,weight in ways.items():
            for j in range(n+1):new[val+(2*j-n)*magnitude]+=weight*comb(n,j)
        ways=new
    assert sum(ways.values())==2**len(changes)
    edge=abs(sum(changes))
    return sum(n for s,n in ways.items() if abs(s)>=edge)/2**len(changes)
def interval(changes,size):
    assert len(changes)==40 and size>0 and all(abs(x)<=size for x in changes)
    rng=random.Random(20261231)
    totals=sorted(sum(changes[int(rng.random()*40)] for _ in range(40)) for j in range(20000))
    return [totals[j]/(40*size) for j in (500,19500)]
def describe(pairs):
    assert pairs
    for a,b in pairs:
        for x in (a,b):
            assert type(x['native']) is type(x['final']) is bool and x['native']>=x['final']
            assert type(x['steps']) is int and 0<=x['steps']<=520
    result={'n':len(pairs),'shared':sum(a is b for a,b in pairs)}
    for label in ('native','final'):
        old,new=zip(*[(a[label],b[label]) for a,b in pairs])
        count=sum(new)-sum(old)
        gains=sum(b>a for a,b in zip(old,new))
        falls=sum(a>b for a,b in zip(old,new))
        assert count==gains-falls
        result[label]=dict(before=sum(old),after=sum(new),gain=count/len(old),
            better=gains,worse=falls,same=len(old)-gains-falls)
    costs=list(zip(*[(a['steps'],b['steps']) for a,b in pairs]))
    result['total_steps']=[sum(c) for c in costs]
    result['median_steps']=[statistics.median(c) for c in costs]
    return result
def analysis(grouped):
    assert len(grouped)==40
    width=len(grouped[0])
    assert width and all(len(g)==width for g in grouped)
    result=describe([x for g in grouped for x in g])
    changes=[sum(int(b['native'])-int(a['native']) for a,b in g) for g in grouped]
    result['native'].update(changes=changes,p=exact(changes),interval=interval(changes,width))
    return result
