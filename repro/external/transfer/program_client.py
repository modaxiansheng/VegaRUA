"""A read-only camera view, public encoders and one native joint action at a time."""
import io,json,os,socket,struct,threading
import numpy as np
CAMERAS=('cam_head','cam_left_wrist','cam_right_wrist')
class Client:
    def __init__(self,fd):
        self.channel=socket.socket(fileno=fd)
        self.channel.settimeout(400)
        self.source=self.channel.makefile('rb')
        self.last=None
        self.lock=threading.RLock()
        self.get_obs()
    def exchange(self,line):
        self.channel.sendall(line+b'\n')
        size=struct.unpack('!I',self.source.read(4))[0]
        assert 1<=size<=20000000
        buf=self.source.read(size)
        assert len(buf)==size
        return buf
    def get_obs(self):
        with self.lock:
            if self.last is None:
                with np.load(io.BytesIO(self.exchange(b'OBS')),allow_pickle=False) as f:
                    obs=json.loads(f['meta'].tobytes())
                    obs['vision']={c:{k:f[c+'_'+k] for k in ('color','depth','intrinsic_matrix','extrinsics_matrix')} for c in CAMERAS}
                st=obs['additional_info']['pyrualean']
                self.status={k:st[k] for k in ('step','step_limit','over')}
                self.last=obs
            return self.last
    def get_status(self):
        with self.lock:return dict(self.status)
    def episode_over(self):return self.get_status()['over']
    def step(self,a):
        with self.lock:
            q=[v for arm in ('left','right') for part in ('arm','ee') for v in a[arm+'_'+part+'_joint_state']]
            ans=self.exchange(b'GO '+json.dumps(q,allow_nan=False).encode())
            self.status=json.loads(ans)
            self.last=None
            return None,0.,self.status['over'],{}
