"""Reconstruct the software deltas actually used for the two single-component arms."""
from pathlib import Path
import sys,tempfile,subprocess,json
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'interface'))
import snapshots as snap

def extract(k,raw,profile):
    if k!='arms.py' or profile!='fresh':
        return snap.extract(k,raw,profile)
    # This variant deletes two lines at the finish check. Preserve the original
    # ranges via a two-line shift for all subsequent selections.
    lines=raw.decode().splitlines(keepends=True)
    assert lines[214].strip()=='refusal = checker()'
    assert lines[215].strip()=='if refusal and last_reply:'
    return (
        snap.HEADER+''.join(lines[:8]+lines[17:19]+lines[20:21]+lines[22:24]+lines[28:29]+lines[30:31]+lines[35:87]+lines[106:107])
        +'    """Feedback and finish methods only. Supply a robot in the replay harness."""\n'
        +''.join(lines[210:230]+lines[233:290])).encode()

def build(variant,output,reference=None):
    info=json.loads((ROOT/'changes.json').read_bytes())[variant]
    target=snap.materialize(info['base'],output)
    patch=ROOT/(variant+'.diff')
    assert snap.sha(patch.read_bytes())==info['patch']
    subprocess.run(['patch','--batch','--silent','--fuzz=0','-p1','-i',str(patch)],cwd=target,check=True)
    for k,meta in info['files'].items():
        data=(target/k).read_bytes()
        assert snap.sha(data)==meta['released']
        compile(data,k,'exec')
        if reference:
            raw=(reference/'pyrualean'/k).read_bytes()
            assert snap.sha(raw)==meta['archived'] and extract(k,raw,info['base'])==data
    return target

if __name__=='__main__':
    for key in ('guide','pause'):
        with tempfile.TemporaryDirectory() as tmp:
            build(key,Path(tmp)/'package')
            print('Reconstructed and verified',key)
