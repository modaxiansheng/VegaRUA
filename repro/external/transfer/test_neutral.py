"""Check preservation, display dimensions and crops on generated and excluded images."""
import sys,os,json,itertools,hashlib
from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parents[2]/'interface'
sys.path.insert(0,str(Path(__file__).resolve().parent))
sys.path.insert(0,str(D/'src'))
import neutral
from pyrualean import referent_choice as rc
def check(rgb,masks):
    n=len(masks); a=list(range(1,n+1));b=a[:];b[:2]=[2,1]
    existing=None
    for numbers in (a,b):
        (scene,strip),missing=neutral.render(rgb,masks,numbers,rc)
        assert strip.size==rc.montage(rgb,masks,numbers).size
        assert scene.size==rc.marked(rgb,masks,numbers).size
        assert np.array_equal(np.array(scene)[np.any(masks,axis=0)],rgb[np.any(masks,axis=0)])
        pixels=np.array(strip)
        orig=np.array(rc.montage(rgb,masks,numbers))
        assert np.array_equal(pixels[np.arange(len(pixels))%198>=30],orig[np.arange(len(pixels))%198>=30])
        if existing!=None:assert existing==missing
        existing=missing
    return existing
rng=np.random.default_rng(22)
for n in range(2,6):
    rgb=rng.integers(0,256,(180,240,3),dtype=np.uint8)
    m=np.zeros((n,180,240),bool)
    for i in range(n):m[i,i*30:i*30+26,i*47:i*47+43]=1
    assert check(rgb,m)==0
    m[-1]=True
    assert check(rgb,m)==n
print('sparse and full masks OK')
