"""Create a separate source-only tree. Never patch an installed or frozen copy in place."""
import hashlib,json,os,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
PINS={
 'skydive/hooks.py':'0cd317ea503a01d86630d5fb135dc3e9367d48c365ccf449978bf8d09af72a1f',
 'hosts/robotwin_kinematics.py':'d4d5d1f855ab8185cb2e63db2fe62cfcc114e4cb194c07c1307f05b5d856eb9b',
 'hosts/robotwin_dojo_tools.py':'90db8dd0d19e1f97f3420226fb8ff2fa7246ad0f39c0ba8b6f8cc854f8fbfe90',
 'hosts/robotwin_native.py':'4bf7e0e5d96fe3489612109e123f1ade9a607a98e8ba3963506edc1b22125b18',
 'hosts/robodojo_kinematics.py':'51a284d85961578f12b38a696bad0d0e83d66ff2119a29398887ef1feeaa5640'}
OLD=b'''    elif is_robodojo:
        _hook_robodojo_toolkit(tk, robo, controller, config)
'''
NEW=b'''    elif is_robodojo:
        from ..hosts.robotwin_native import RobotwinToolkit
        if isinstance(tk, RobotwinToolkit):
            from .vega_twin import attach_twin
            attach_twin(tk, robo, controller, config, hooks)
        else:
            _hook_robodojo_toolkit(tk, robo, controller, config)
'''
def sha(b):return hashlib.sha256(b).hexdigest()
def members(root):
    assert root.is_dir() and not root.is_symlink()
    d={}
    for p in sorted(root.rglob('*.py')):
        assert p.is_file() and not p.is_symlink() and root.resolve() in p.resolve().parents
        d[p.relative_to(root).as_posix()]=sha(p.read_bytes())
    return d
def build(original,dst,patch=True):
    original=Path(original).resolve(strict=True)
    dst=Path(dst)
    assert not dst.exists() and dst.resolve()!=original and original not in dst.resolve().parents
    seed=members(original)
    assert all(seed[k]==v for k,v in PINS.items())
    subset=HERE.parent/'runtime'
    if original==(subset/'pyrualean').resolve():
        inputs=subset/'files.json'
    else:
        assert len(seed)==80
        inputs=HERE/'sources.json'
    assert seed==json.loads(inputs.read_bytes())
    dst.mkdir(parents=True,mode=0o700)
    for key,h in seed.items():
        b=(original/key).read_bytes()
        assert sha(b)==h
        if key=='skydive/hooks.py' and patch:
            assert b.count(OLD)==1
            b=b.replace(OLD,NEW)
        q=dst/key
        q.parent.mkdir(parents=True,exist_ok=True)
        with q.open('xb') as fd:fd.write(b)
    if patch:
        with (dst/'skydive/vega_twin.py').open('xb') as fd:fd.write((HERE/'vega_twin.py').read_bytes())
    out=members(dst)
    diff={k for k in seed.keys()|out.keys() if out.get(k)!=seed.get(k)}
    assert diff==({'skydive/hooks.py','skydive/vega_twin.py'} if patch else set())
    assert seed==members(original)
    return sha(json.dumps(out,sort_keys=True).encode())

