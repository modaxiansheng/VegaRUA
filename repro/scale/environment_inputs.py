"""Offline verification of the input census. Optional export to a new directory."""
import sys,os,argparse,json,gzip,re,hashlib,zipfile,io,itertools,pickle,runpy
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
BASE=('libero_spatial','libero_object','libero_goal','libero_10')
def sha(b):return hashlib.sha256(b).hexdigest()
def file(p):return sha(p.read_bytes())
def safe(k):
    assert re.fullmatch('[a-zA-Z0-9_]+',k)
    return k
def check(assets=None,src=None,out=None):
    assert __debug__
    env=json.loads((ROOT/'environment.json').read_bytes())
    assert len(env)==40
    doc=json.loads(gzip.decompress((ROOT/'state_fingerprints.json.gz').read_bytes()))
    start=doc['distributed'];more=doc['additional']
    assert set(start)=={s+t+'_t'+str(i) for s in BASE for t in ('','_lan','_task','_object','_swap') for i in range(10)}
    assert len(more)==40 and len(start)==200 and doc['initial_goals']==0 and doc['fresh_instances']==2000
    for k,item in start.items():
        assert len(item['states'])==len(set(item['states']))==50
        assert all(re.fullmatch('[a-f0-9]{64}',d) for d in item['states'])
        assert len(item['files'])==2
        for name,hs in item['files']:
            assert re.fullmatch('[a-zA-Z0-9_]+/[a-zA-Z0-9_]+/[a-zA-Z0-9_]+[.](bddl|pruned_init)',name)
            assert re.fullmatch('[a-f0-9]{64}',hs)
            if assets:assert file(assets/name)==hs,name
    if src:
        assert assets and out and not out.exists()
        for name,d in doc['official'].items():
            assert file(src/name)==d,name
        script=src/'perturbation.py'
        assert file(script)=='afac2b294bf3d3db8f23abb3a0c393733958c6bab960b1b7f857c839c3bc01e7'
        module=runpy.run_path(str(script))
        transform=module['BDDLCombinedPerturbator']
        options=module['PerturbFlags'](use_environment=True)
    else:assert not out
    changed=[]
    with np.load(ROOT/'environment_states.npz',allow_pickle=False) as archive:
        assert len(archive.files)==40 and set(archive.files)==set(more)
        for i,item in enumerate(env):
            base=BASE[i//10];idx=i%10
            assert item['ordinal']==i and item['task']==idx and item['base']==base
            assert item['generation_seed']==30300000+i and item['suite']==base+'_env'
            assert item['changed']==(item['original']!='living_room_table')
            changed.append(item['changed'])
            key=base+'_env_t'+str(idx);ref=more[key];name=safe(item['name'])
            distributed=start[base+'_t'+str(idx)]
            assert distributed['task']==name and distributed['files'][0][1]==item['base_sha256']
            x=archive[key]
            assert x.dtype==np.float64 and x.ndim==2 and len(x)==50 and np.isfinite(x).all()
            assert len(np.unique(np.round(x,9),axis=0))==50 and sha(x.tobytes())==ref['array_sha256']
            digest=[sha(np.asarray(r,dtype='<f8').tobytes()) for r in x]
            assert digest==ref['states'] and not set(digest)&set(distributed['states'])
            assert len(ref['settled'])==len(set(ref['settled']))==50
            if src:
                base_file=assets/distributed['files'][0][0]
                op=transform(configs={'environment':str(src/'libero_ood/ood_environment.yaml')})
                scene=op.perturb_content(content=base_file.read_text(),task_suite_name=base,task_name=name,flags=options,seed=28)
                assert sha(scene.encode())==item['file_sha256'],key
                d=out/'bddl_files'/item['suite'];q=out/'init_files'/item['suite']
                d.mkdir(parents=True,exist_ok=True);q.mkdir(parents=True,exist_ok=True)
                with (d/(name+'.bddl')).open('xb') as f:f.write(scene.encode())
                with zipfile.ZipFile(q/(name+'.pruned_init'),'x',compression=zipfile.ZIP_DEFLATED) as z:
                    z.writestr('archive/data.pkl',pickle.dumps(x))
                    z.writestr('archive/version',b'1')
    assert sum(changed)==35
    print('Checked 10,000 distributed state fingerprints, 2,000 distinct generated states within their tasks, and 35 table changes.')
    if assets:print('Matched all 400 distributed files.')
    if src:print('Rebuilt the 40 environment tasks and wrote 40 banks in a new directory.')
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--assets',type=Path,help='Package root containing bddl_files and init_files')
    parser.add_argument('--source',type=Path,help='Trusted local checkout of the cited PRO commit')
    parser.add_argument('--output',type=Path,help='New directory for the four environment suites')
    a=parser.parse_args()
    check(a.assets,a.source,a.output)
