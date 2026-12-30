"""Descriptive error audit of historical Object trials. No model output or simulator required."""
import gzip,hashlib,sys,json,re
from pathlib import Path
from collections import Counter
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here))
import free_rua
def off(r,cut=None):
    q=r['requests']
    return bool(q) and all(not p['target'] and (cut is None or p['distance_m']<=cut) for p in q)
def before(r):
    return any(r['picture'][:r['requests'][0]['earlier_reports']])
def analyze(pair):
    n=Counter((a['finish'],b['finish']) for a,b in pair)
    both=[(a,b) for a,b in pair if not a['finish'] and not b['finish']]
    non=[(a,b) for a,b in both if off(a) and off(b)]
    def dist(arr):
        return max((p['distance_m'] for t in arr for r in t for p in r['requests']),default=None)
    def describe(arr):
        return dict(n=len(arr),show_claims=sum(b['declared_success'] for a,b in arr),
                    show_placement_checks=sum(b['placement_check'] for a,b in arr),
                    show_off=sum(off(b) for a,b in arr),text_off=sum(off(a) for a,b in arr))
    return dict(pairs=len(pair),neither=n[0,0],text_only=n[1,0],show_only=n[0,1],both=n[1,1],
        common_failure=describe(both),only_non_target_both=describe(non),max_distance_m=dist(non),
        without_earlier_image=sum(not before(b) for a,b in non),
        without_earlier_report=sum(b['requests'][0]['earlier_reports']==0 for a,b in non),
        without_any_image=sum(not any(b['picture']) for a,b in non),
        both_off_within_3cm=sum(off(a,.03) and off(b,.03) for a,b in both))
def main():
    source=free_rua.rows()
    rec=json.loads(gzip.decompress((here/'object_requests.json.gz').read_bytes()))
    data={(r['suite'],r['task'],r['state'],r['arm']):r for r in rec}
    assert set(data)=={k for k in source if k[0].startswith('libero_object_')}
    assert len(rec)==len(data)==len(set(r['run'] for r in rec))==400
    for k,r in data.items():
        r['finish']=source[k][0]
        assert all(re.fullmatch(r'[0-9a-f]{64}',r[z]) for z in ('calls','run'))
        assert all(type(t)==bool for t in r['picture'])
        if k[-1]=='text':assert not any(r['picture'])
        earlier=0
        for p in r['requests']:
            assert type(p['target'])==bool and p['distance_m']>=0
            assert earlier<=p['earlier_reports']<=len(r['picture'])
            earlier=p['earlier_reports']
    cohorts={}
    for label,ids in [('indices_0_1',[0,1]),('indices_2_3_4',[2,3,4])]:
        pairs=[(r,data[s,t,j,'show']) for (s,t,j,m),r in data.items() if m=='text' and j in ids]
        assert len(pairs)==len(ids)*40
        cohorts[label]=analyze(pairs)
    return dict(post_hoc=True,request_count=sum(len(r['requests']) for r in rec),cohorts=cohorts)
if __name__=='__main__':
    assert __debug__
    print(json.dumps(main(),indent=2,sort_keys=True))
