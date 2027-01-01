"""Add four environment suites in a private read-only overlay, leaving the shared installation intact."""
from pathlib import Path
import hashlib,os,shutil,json
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def overlay(sim,extra,root):
    src=sim/'env/liberopro/liberopro'
    assert sha(src/'benchmark/__init__.py')=='629480814de1735eeb2900a65ba6d02586c5e2ed832173886ff20fd80dc1da6a'
    assert sha(src/'benchmark/libero_suite_task_map.py')=='73df09aa5f401d58263c199a7eea6c555fdf4633699ae65de7747993fbce3278'
    assert sha(src/'__init__.py')=='21b21a2421a0479f44c138e7b10ac44f9da25d7b0c5b1a2b0c463db0dd69d4b1'
    top=root/'liberopro';dest=top/'liberopro'
    root.mkdir(exist_ok=False,parents=True)
    dest.mkdir(parents=True)
    shutil.copyfile(src.parent/'__init__.py',top/'__init__.py')
    for name in ['__init__.py','libero_suite_task_map.py']:
        shutil.copyfile(src/name,dest/name)
    for name in ['assets','envs','utils']:
        assert (src/name).is_dir()
        (dest/name).symlink_to(src/name, target_is_directory=True)
    shutil.copytree(src/'benchmark',dest/'benchmark',ignore=shutil.ignore_patterns('__pycache__'))
    suites=['libero_spatial','libero_object','libero_goal','libero_10']
    additions=[k+'_env' for k in suites]
    b=dest/'benchmark/__init__.py'
    old=b.read_text()
    assert old.count('task_maps = {}')==1 and old.count('for _suite in [')==1
    lines='\n'.join('libero_task_map['+repr(k+'_env')+']=list(libero_task_map['+repr(k)+'])' for k in suites)
    b.write_text(old.replace('task_maps = {}',lines+'\nlibero_suites.extend('+repr(additions)+')\ntask_maps = {}').replace('for _suite in [','for _suite in '+repr(additions)+' + ['))
    for kind in ['bddl_files','init_files']:
        (dest/kind).mkdir()
        for d in (src/kind).iterdir():
            if d.is_dir() and d.name not in additions:(dest/kind/d.name).symlink_to(d,target_is_directory=True)
        for k in additions:
            assert (extra/kind/k).is_dir()
            (dest/kind/k).symlink_to(extra/kind/k,target_is_directory=True)
    config=root/'config'
    config.mkdir()
    q=dict(benchmark_root=dest,bddl_files=dest/'bddl_files',init_states=dest/'init_files',assets=dest/'assets',datasets=src/'datasets')
    (config/'config.yaml').write_text(''.join(f"{k}: '{v}'\n" for k,v in q.items()))
    return root
if __name__=='__main__':
    import sys
    assert __debug__ and len(sys.argv)==4
    overlay(*(Path(x).resolve() for x in sys.argv[1:]))
