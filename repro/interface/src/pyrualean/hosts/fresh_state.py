# Modified for the anonymous study and offline replay. See NOTICE and SOURCES.json.
# SPDX-License-Identifier: Apache-2.0
"""Simulation only. No policy receives reset metadata or accesses the simulator state."""
import contextlib,hashlib,json,random
from pathlib import Path
import numpy as np
SUITES=('libero_spatial','libero_object','libero_goal','libero_10')
def need(ok,reason):
    if not ok:raise ValueError(reason)
def key(s,t,i):
    need(s in SUITES and t in range(10) and i in range(50,74),'outside split')
    return f'{s}_t{t}_s{i}'
def seed_for(s,t,i,k=0):
    key(s,t,i)
    return 202612280+100*(10*SUITES.index(s)+t)+(i-50)+10000*k
def sha(b):return hashlib.sha256(b).hexdigest()
def read(s,t,i):
    name=key(s,t,i)
    from zipfile import ZipFile
    with ZipFile(Path(__file__).with_name('fresh_bank.zip')) as z:
        record=json.loads(z.read(name+'.json'))
    need(record['tag']==name and record['seed']==seed_for(s,t,i,record['k']),name)
    return record
@contextlib.contextmanager
def seeded(seed):
    """Only for environment construction in this single-simulator subprocess."""
    rng=np.random.default_rng
    stream=np.random.SeedSequence([seed,20261228])
    def exact(seed=None):
        return rng(stream.spawn(1)[0] if seed is None else seed)
    random.seed(seed);np.random.seed(seed)
    np.random.default_rng=exact
    try:yield
    finally:np.random.default_rng=rng
def capture(env):
    model=env.sim.model._model
    return dict(state=env.get_sim_state().tolist(),body_pos=model.body_pos.tolist(),body_quat=model.body_quat.tolist())
def restore(env,record):
    model=env.sim.model._model
    state=np.asarray(record['state'],dtype=np.float64)
    need(state.shape==env.get_sim_state().shape and np.isfinite(state).all(),'bad state')
    for name,arr in [('body_pos',model.body_pos),('body_quat',model.body_quat)]:
        a=np.array(record[name])
        need(a.shape==arr.shape and np.isfinite(a).all(),'model '+name)
        arr[:]=a
    env.set_init_state(state)
def settled(env):
    return sha(np.round(env.get_sim_state(),7).astype('<f8').tobytes())
def finger(env,state):
    m=env.sim.model._model
    offsets=[int(m.jnt_qposadr[j]) for j in range(m.njnt) if m.jnt_type[j]==0]
    need(offsets,'no movable bodies')
    a=np.asarray(state)
    xyz=[a[1+o:4+o] for o in offsets]
    need(all(len(pos)==3 for pos in xyz),'short state')
    return sha(np.rint(np.array(xyz)*1000.).astype('<i8').tobytes())

"""Compare exactly the same 7-decimal vector, treating signs of exact zeros alike."""
def state_matches(env,record):
    old=record['settled']
    if settled(env)==old:
        return True
    arr=np.round(env.get_sim_state(),7).astype('<f8')
    if not np.isfinite(arr).all():
        return False
    arr[arr==0]=0.
    same=sha(arr.tobytes())==json.loads(Path(__file__).with_name('canonical.json').read_bytes())[old]
    if same:
        print('AUDIT_SIGNED_ZERO',record['tag'],flush=True)
    return same
