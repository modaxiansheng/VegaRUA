"""Reproduce formal one-GPU process wall time, separately for completed and interrupted jobs."""
from pathlib import Path
import json,sys
folder=Path(__file__).resolve().parent
groups=dict(x3=114,blocks=64,dtower=40,rcg=8,neutral=72,program=240)
def compute(data):
    assert set(data)==set(groups)
    def one(done,rest):
        assert all(type(n)==int and n>0 for n in done+rest)
        return dict(jobs=len(done)+len(rest),finished=len(done),interrupted=len(rest),
                    seconds=sum(done+rest),interrupted_seconds=sum(rest),hours=round(sum(done+rest)/3600,4))
    result={}
    for study,n in groups.items():
        d=data[study];assert set(d)=={'finished','interrupted'}
        assert len(d['finished'])==n
        assert all(sorted(arr)==arr for arr in d.values())
        result[study]=one(d['finished'],d['interrupted'])
    result['total']=one([k for d in data.values() for k in d['finished']],
                        [k for d in data.values() for k in d['interrupted']])
    assert result['total']['finished']==538 and result['program']['interrupted']>=20
    return result
def run():
    data=json.loads((folder/'records/runtime.json').read_bytes())
    doc=compute(data)
    assert doc['total']['jobs']+30==json.loads((folder/'reference/collection.json').read_bytes())['launch_records']
    return doc
if __name__=='__main__':
    assert __debug__ and not sys.argv[1:]
    print(json.dumps(run(),sort_keys=True,indent=2))
