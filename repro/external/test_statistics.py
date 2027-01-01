"""Synthetic fixtures only, including absent labels, model disagreement and partial choices."""
from pathlib import Path
import sys,json,itertools,unittest,random,copy
ROOT=Path(__file__).resolve().parent
sys.path[:0]=[str(ROOT),str(ROOT/'code')]
import independent as ind
import estimate,physical_effects as block,dojo_effects as dojo,drawer_effects as cabinet

def design():
    rng=random.Random(20261230)
    def decision():
        return {a:rng.choice([0,0,0,1,1,None]) for a in ind.SETTINGS}
    def fixed(k):
        return dict(id=str(k),task=str(k%18),group=str(k%14),specific=k%3==0,
            native={m:[decision() for _ in range(5)] for m in ind.POLICIES},
            ref={m:[{a:v for a,v in decision().items() if a.endswith('0')}] for m in ind.POLICIES},
            icon_target=k%2,expert=rng.choice([None,1,0]))
    def live(k,s):
        task={'blocks':block.TASKS[k%4],'rcg':'OpenDrawer','dtower':ind.ORDERED}[s]
        mapping=[1,0,2] if k%3 else [0,1,2]
        if k%12==2:mapping[1]=None
        if k%17==6:mapping[0]=None
        kwargs={} if s!='dtower' else dict(bank=k%2,gaps=[])
        choices={m:{a:dict(ticks=5,calls=1,transfers=1,selected=v,ever=1,native=rng.randrange(2))
                    for a,v in decision().items()} for m in ind.POLICIES}
        if s=='rcg':
            kwargs.update(first=True,table=[{}, {}, {}],baselines={
                name:dict(native=0,ever=1) for name in ('rank','direction','ceiling')})
        return dict(id=str(k),task=task,mapping=mapping,decisions=choices,**block.populations(mapping),**kwargs)
    rec={'x3':{d:[fixed(i) for i in range(35+j)] for j,d in enumerate(ind.DOMAINS)}}
    for k,n in [('blocks',45),('dtower',40),('rcg',117)]:rec[k]=[live(i,k) for i in range(n)]
    stats={k:m.summarize(rec[k]) for k,m in [('blocks',block),('dtower',dojo),('rcg',cabinet),('x3',estimate)]}
    return rec,stats

class Audit(unittest.TestCase):
    def test_equality(self):
        data,ref=design()
        reports=ind.all_checks(data,ref)
        self.assertEqual(len(reports),27)
        for r in reports.values():self.assertTrue(r['all27_sensitivity']>=r['holm'])
        wrong=copy.deepcopy(ref)
        wrong['x3']['twin']['primary']['B']['delta']+=.00003
        with self.assertRaises(AssertionError):ind.all_checks(data,wrong)
    def test_signs(self):
        for vector in [(0,)*6,(-4,7,0,-5,9),(-1,)*10,(2,2,-2,0,4,3)]:
            values=[abs(sum(z)) for z in itertools.product(*[(v,-v) for v in vector])]
            self.assertEqual(ind.randomization(vector),sum(v>=abs(sum(vector)) for v in values)/len(values))
        self.assertEqual(ind.randomization([1]*120),2**-119)
    def test_shift(self):
        a=dict(T0=0,V1=0,T1=1,V0=1,P0=0,P1=1,W0=1)
        self.assertEqual([ind.contribution(a,k) for k in ind.LIVE],[1,2,2,0,1,1])
        self.assertEqual(ind.holm(dict(a=.03,b=.025,c=.8)),dict(a=.07500000000000001,b=.07500000000000001,c=.8))
    def test_missing(self):
        r=dict(id='A',mapping=[0,None],pair=False,goal=True,all=True)
        self.assertEqual(ind.inference([r],'blocks','B')['delta'],None)
        self.assertEqual(ind.inference([],'dtower','U')['p'],1.)
if __name__=='__main__':unittest.main()
