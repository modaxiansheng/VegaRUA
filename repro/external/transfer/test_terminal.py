"""Model-free native wire regression. Exercise both end conditions and a nonterminal close."""
import io,os,sys,socket,threading,json,struct,tempfile
from pathlib import Path
import numpy as np
from types import SimpleNamespace
src=Path(__file__).resolve().parent
sys.path.insert(0,str(src))
from motor import Rig
from checkpoints import read
testdir=tempfile.TemporaryDirectory()
home=Path(testdir.name)
os.environ.update(XR_HOME=str(home),XR_WORK=str(home),XR_P=str(home),XR_BASE=str(home),
                  XR_NATIVE=str(home),XR_TASKS=str(home/'config.json'))
(home/'config.json').write_text(json.dumps(dict(study='program',model='qwen')))
import program_sim as sim
class Fake:
    def __init__(self,limit,event):
        self.eval_success=False
        self.take_action_cnt=0
        self.step_lim=limit
        self.event=event
        self.log=[]
        self.closed=False
    def setup_demo(self,**kwargs):pass
    def set_instruction(self,**kwargs):pass
    def take_action(self,a,action_type=None):
        assert self.take_action_cnt<self.step_lim and not self.eval_success
        assert action_type=='qpos'
        self.log.append(a.tolist())
        self.take_action_cnt+=1
        self.eval_success=self.event==self.take_action_cnt
    def close_env(self):self.closed=True
def init(self,env):
    self.env=env
    self.commands=[]
Rig.__init__=init
sample=np.asarray([42],dtype=np.uint8)
sim.reference=lambda s:('synthetic',sim.sha(sample.tobytes()))
sim.observation=lambda *args:{'cam_head_color':sample}
def fake_case(limit,event,requests):
    env=Fake(limit,event)
    api=SimpleNamespace(load_task_args=lambda _:({'data_type':{}},'aloha-agilex'),class_decorator=lambda _:env)
    k='sandbox-%d-%d-%d'%(limit,event,requests)
    spec=dict(row=dict(id=k,ep=0,seed=0,split='unit',task='unit'))
    errors=[]
    target=home/'paired/program/qwen'/k/'show'
    target.mkdir(parents=True)
    sent=[]
    a,b=socket.socketpair()
    a.settimeout(4);b.settimeout(4)
    def child():
        with a:
            try:sim.run(api,spec,'show',a,SimpleNamespace(sendall=sent.append))
            except Exception as e:errors.append(e)
    t=threading.Thread(target=child)
    t.start()
    acts=[]
    n=min(limit,event if event>0 else limit)
    try:
        with b,b.makefile('rb') as f:
            for i in range(requests):
                q=[(1+i)/100]*14
                acts.append(q)
                b.sendall(b'GO '+json.dumps(q).encode()+b'\n')
                size=struct.unpack('!I',f.read(4))[0]
                reply=json.loads(f.read(size))
                assert reply==dict(step=min(n,i+1),step_limit=limit,over=(i+1>=n))
    finally:
        t.join(4)
        assert not t.is_alive()
        if errors:raise errors[0]
    assert env.closed and sent==[b'READY\n']
    assert env.log==acts[:n]
    expected=min(requests,n)
    ref=read(target/'native.json')
    assert ref['requests']==requests and ref['ticks']==expected and ref['native']==(0<event<=expected)
    with np.load(target/'actions.npz',allow_pickle=False) as z:
        assert np.array_equal(z['commands'],np.asarray(acts[:n],dtype=float).reshape(-1,14))
for case in [(8,0,0),(8,0,6),(8,0,8),(8,0,12),(9,3,2),(9,3,3),(9,3,12),(4,4,12)]:
    fake_case(*case)
testdir.cleanup()
print('Eight recorder tests passed. Terminal status persisted, no extra command, budget, cause or evidence changed.')
