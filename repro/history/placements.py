"""Replay of reported evidence, never a counterfactual change to the policy."""
import sys,hashlib,json,gzip
from pathlib import Path
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here))
import free_rua,paired_failures,request_groups
def sum_group(records):
    def summarize(r):
        req=r['requests']
        shown=r['reports'][:req[0]['earlier_reports']] if req else []
        attached=[s for s in shown if s['attached']]
        checks=[p for p in r['release'] if p['check']]
        assert bool(checks)==r['placement_check']
        return dict(n=1,held=any(p['hold'] for p in r['detail']),declared=r['declared_success'],
            checked=bool(checks),declared_after_any_check_passed=bool(checks) and r['declared_success'],
            passed_with_backoff=any(p['backoff'] for p in checks),
            passed_with_any_no_backoff=any(not p['backoff'] for p in checks),
            passed_only_with_backoff=bool(checks) and all(p['backoff'] for p in checks),
            first_request_previous_report=bool(shown),first_request_previous_picture=bool(attached),
            first_request_picture_includes_target=any(s['includes_target'] for s in attached),
            first_request_picture_includes_target_and_link=bool(req and r['detail'][0]['ref'] is not None and
                shown[r['detail'][0]['ref']]['attached'] and shown[r['detail'][0]['ref']]['includes_target']),
            held_and_within_12mm_first=bool(req and r['detail'][0]['hold'] and req[0]['distance_m']<=0.012),
            no_request=not req,guard=r['recursion_guard'])
    z=[summarize(r) for r in records]
    return {k:sum(int(row[k]) for row in z) for k in z[0]} if z else {'n':0}
def run():
    source=free_rua.rows()
    groups=request_groups.run()
    raw=gzip.decompress((here/'placement_events.json.gz').read_bytes())
    assert hashlib.sha256(raw).hexdigest()=='a3653589c17b1e8c48509d1b2b6c31cca40fd3a445e3891875769c3b1a4b73ae'
    d=json.loads(raw)
    a=json.loads(gzip.decompress((here/'object_requests.json.gz').read_bytes()))
    assert len(d)==len(a)==400 and set(d)=={r['run'] for r in a}
    for r in a:
        ev=d[r['run']]
        assert r['picture']==[s['attached'] for s in ev['reports']]
        assert r['placement_check']==any(s['check'] for s in ev['release'])
        assert len(r['requests'])==len(ev['requests'])
        for req,raw in zip(r['requests'],ev['requests']):
            assert raw['target']==req['target'] and raw['lead_distance']==req['distance_m']
            assert raw['ref'] is None or 0<=raw['ref']<req['earlier_reports']
            assert 0<=req['earlier_reports']<=len(ev['reports'])
            assert all(x['step']<=raw['step'] for x in ev['reports'][:req['earlier_reports']])
            assert raw['lead_distance']<=raw['second_distance']
        r.update(detail=ev['requests'],release=ev['release'],reports=ev['reports'],recursion_guard=ev['recursion_guard'])
        r['finish']=bool(source[r['suite'],r['task'],r['state'],r['arm']][0])
    assert sum(r['recursion_guard'] for r in a)==160
    out={}
    for name,ids in [('indices_0_1',[0,1]),('indices_2_3_4',[2,3,4])]:
        out[name]={}
        for m in ['show','text']:
            cases=[r for r in a if r['arm']==m and r['state'] in ids]
            z={'finished':[],'only_other_and_failed':[],'other_failure':[]}
            for r in cases:
                z['finished' if r['finish'] else 'only_other_and_failed' if paired_failures.off(r) else 'other_failure'].append(r)
            tab={k:sum_group(t) for k,t in z.items()}
            old=groups[name][m]['counts']
            for key in ['n','declared','checked']:
                assert tab['finished'][key]==old['finished'][key]
                assert tab['only_other_and_failed'][key]==old['other_with_picture'][key]+old['other_without_picture'][key]
                assert tab['other_failure'][key]==old['any_target'][key]+old['no_request'][key]
            for row in tab.values():assert row['passed_only_with_backoff']+row['passed_with_any_no_backoff']==row['checked']
            assert sum(row['n'] for row in tab.values())==len(ids)*40
            out[name][m]=tab
    return out
if __name__=='__main__': print(json.dumps(run(),sort_keys=True,indent=2))
