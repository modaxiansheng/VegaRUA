"""Historical LIBERO-PRO Object audit. Inputs end on 25 December. This is a descriptive analysis."""
from pathlib import Path
import json,sys,gzip,collections
base=Path(__file__).resolve().parent
sys.path.insert(0,str(base))
import free_rua,paired_failures
def summarize(records):
    groups=collections.defaultdict(list)
    for row in records:
        if row['finish']:
            key='finished'
        elif not row['requests']:key='no_request'
        elif any(q['target'] for q in row['requests']):key='any_target'
        elif paired_failures.before(row):key='other_with_picture'
        else:key='other_without_picture'
        groups[key].append(row)
    output={}
    for k in ['finished','no_request','any_target','other_with_picture','other_without_picture']:
        selected=groups[k]
        output[k]=dict(n=len(selected),declared=sum(r['declared_success'] for r in selected),
            checked=sum(r['placement_check'] for r in selected),within_30mm=sum(paired_failures.off(r,.03) for r in selected),
            within_12mm=sum(paired_failures.off(r,.012) for r in selected),
            first_target=sum(bool(r['requests']) and r['requests'][0]['target'] for r in selected),
            no_picture_ever=sum(not any(r['picture']) for r in selected))
    assert sum(x['n'] for x in output.values())==len(records)
    return output
def run():
    source=free_rua.rows()
    audit=paired_failures.main()['cohorts']
    d=json.loads(gzip.decompress((base/'object_requests.json.gz').read_bytes()))
    assert set(source)=={(s,t,j,a) for s in {x[0] for x in source} for j in range(5) for t in range(10) for a in ('text','show')}
    assert len(d)==400
    for r in d:
        key=(r['suite'],r['task'],r['state'],r['arm'])
        r['finish']=source[key][0]
        assert r['suite'].startswith('libero_object_')
    out={}
    for cohort,ids in [('indices_0_1',[0,1]),('indices_2_3_4',[2,3,4])]:
        output={}
        for arm in ('show','text'):
            a=[s for s in d if s['arm']==arm and s['state'] in ids]
            all_rows=summarize(a)
            by={k:summarize([s for s in a if s['suite']=='libero_object_'+k]) for k in free_rua.ORDER}
            assert len(a)==40*len(ids)
            for label,row in all_rows.items():
                for key,val in row.items():
                    assert val==sum(x[label][key] for x in by.values())
            assert all_rows['finished']['n']==audit[cohort]['both']+audit[cohort][arm+'_only']
            output[arm]=dict(counts=all_rows,by_perturbation=by)
        out[cohort]=output
    return out
if __name__=='__main__':print(json.dumps(run(),indent=2,sort_keys=True))
