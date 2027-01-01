"""Deterministic adapter test. Artificial cameras and encoders. Does not use any task or inference."""
import os,sys,json,math,tempfile,hashlib,subprocess
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from stage_native import build

class Probe:
    def __init__(self,table=.74,limit=500):
        self.count=0;self.table=table;self.limit=limit
        self.q={a:[0.]*6 for a in ('left','right')}
        self.grip=dict(left=1.,right=1.)
        self.obstruction=.42
        self.events=[];self.obs=None
        self.cam=dict(color=np.zeros((60,80,3),np.uint8),depth=np.full((60,80),1000.,np.float64),
                     intrinsic_matrix=np.array([[84.,0.,39.5],[0.,84.,29.5],[0.,0.,1.]]),
                     extrinsics_matrix=np.array([[1.,0.,0.,0.],[0.,-1.,0.,0.],[0.,0.,-1.,1.+self.table]]))
    def get_status(self):return dict(step=self.count,step_limit=self.limit,over=self.episode_over())
    def episode_over(self):return self.count>=self.limit
    def get_obs(self):
        if self.obs is not None:return self.obs
        basic={};measured={}
        for arm in self.q:
            basic[arm+'_arm_joint_state']=list(self.q[arm])
            basic[arm+'_ee_joint_state']=[self.grip[arm]]
            measured[arm+'_arm']=list(self.q[arm])
            measured[arm+'_fingers']=[.0442*max(self.obstruction,self.grip[arm])]*2
        self.obs=dict(state=basic,additional_info=dict(pyrualean=dict(**self.get_status(),measured=measured)),
                      vision={k:self.cam for k in ('cam_head','cam_left_wrist','cam_right_wrist')},
                      instruction='Move without a task label.')
        return self.obs
    def step(self,action):
        assert not self.episode_over()
        for arm in self.q:
            self.q[arm]=list(map(float,action[arm+'_arm_joint_state']))
            self.grip[arm]=float(action[arm+'_ee_joint_state'][0])
            assert len(self.q[arm])==6 and 0<=self.grip[arm]<=1.
        self.count+=1
        self.obs=None
        self.events.append(tuple(x for arm in self.q for x in [*self.q[arm],self.grip[arm]]))
        return None,0.,self.episode_over(),{}

def check(mode,src,old):
    sys.path[:0]=[str(src),str(old)]
    from pyrualean.hosts import robotwin_native as rw, robotwin_kinematics as kin
    from pyrualean.hosts import robotwin_dojo_tools as tools
    from pyrualean.robotwin_xpl import RobotwinXplRobot
    from pyrualean.skydive.hooks import attach_skydive_hooks
    from pyrualean.skydive.reflex import DuplexController
    from pyrualean.skydive.config import DuplexConfig
    import program_tools as bridge
    counts=[]
    assert Path(rw.__file__).resolve().is_relative_to(src)
    def trial(arm,bias,table,yaw,limit=500):
        with tempfile.TemporaryDirectory() as out:
            env=Probe(table,limit)
            tk=rw.RobotwinToolkit(env,None,Path(out),canonical=True)
            bridge.setup(tk,None)
            backend=rw.RobotwinBackend(tk)
            robot=RobotwinXplRobot(backend)
            bridge.install(robot,'Move without a task label.')
            if mode=='fixed':
                assert not hasattr(env.step,'__wrapped__')
            control=DuplexController()
            orig=tk._tools.copy()
            cfg=DuplexConfig.from_profile('static_eval')
            hooks=None
            if mode!='native':hooks=attach_skydive_hooks(robot,control,cfg)
            try:
                xyz=[bias,-.071,.857]
                mv=tk._tools['move_pose'](arm=arm,xyz=xyz,pitch=90.,yaw=yaw,roll=0.,path='auto')
                assert env.count>0 and not mv['ik_error'], (arm,bias,yaw,mv)
                tip=kin.tcp(kin.fk(arm,env.q[arm]))
                radial=float(np.linalg.norm(tip-np.asarray(mv['final_xyz']))*1000)
                target=float(np.linalg.norm(tip-xyz)*1000)
                if limit<500:
                    assert env.count==limit
                    assert tk._tools['grip'](arm=arm,gripper=1)['steps_used']==0 and env.count==limit
                    return None
                val=tk._tools['grip'](arm=arm,gripper=1)
                assert env.grip[arm]==0.
                if mode=='old':
                    assert not val['holding'] and abs(val['opening'])<1e-6
                    assert radial>20. and target>20.
                else:
                    assert radial<.5 and target<3.,(arm,radial,target,mv)
                    assert val['holding'] and abs(val['opening']-.42)<1e-6
                    assert abs(val['width_m']-.42*tools.GRIP_SPAN_M-tools.GRIP_ZERO_M)<.000051
                # A short lift and release. The other arm must remain at its starting posture.
                lift=tk._tools['move_pose'](arm=arm,xyz=[bias,-.071,.903],pitch=90.,yaw=yaw,roll=0.,path='line')
                assert not lift['ik_error']
                op=tk._tools['grip'](arm=arm,gripper=-1)
                assert op['opening']==1. and not op['holding']
                env.obstruction=0.
                empty=tk._tools['grip'](arm=arm,gripper=1)
                assert not empty['holding'] and empty['opening']==0.
                tk._tools['grip'](arm=arm,gripper=-1)
                tk._tools['home'](arm=arm,lift=False)
                if mode=='fixed':assert control._step_counter==env.count
                other='right' if arm=='left' else 'left'
                assert np.max(np.abs(env.q[other]))<1.e-10 and env.grip[other]==1.
                return dict(arm=arm,z=table,command_mm=round(radial,4),target_mm=round(target,4),
                            opening=val['opening'],ticks=env.count,digest=hashlib.sha256(np.asarray(env.events,dtype='<f8').tobytes()).hexdigest())
            finally:
                if hooks is not None:hooks.close()
                assert 'step' not in vars(env)
                for key,x in orig.items():assert tk._tools[key] is x
    for arm,sign in [('left',-1),('right',1)]:
        for bias,z,yaw in [(.19,.74,7.),(.24,.72,22.),(.142,.733,-18.)]:
            counts.append(trial(arm,bias*sign,z,yaw))
        if mode in ('native','fixed'):
            assert trial(arm,.19*sign,.74,7.,3) is None
    print(json.dumps(counts,sort_keys=True))

def suite():
    assert __debug__ and sys.argv[1:]==['--synthetic']
    out={}
    with tempfile.TemporaryDirectory() as root:
        for mode,patched in [('old',False),('native',False),('fixed',True)]:
            stage=Path(root)/mode
            key=build(Path(os.environ.get('BASESRC', HERE.parent/'runtime/pyrualean')),stage/'pyrualean',patched)
            buf=subprocess.check_output([sys.executable,'-IB',str(Path(__file__).resolve()),'--probe',mode,
                                         str(stage),str(HERE.parent.parent/'external'/'transfer')])
            stats=json.loads(buf)
            out[mode]=stats
            print(mode,key,len(stats),'reported point error range mm',min(z['command_mm'] for z in stats),
                  max(z['command_mm'] for z in stats),'gripper',sorted(set(z['opening'] for z in stats)),flush=True)
    assert out['native']==out['fixed']
    print('Identical native and corrected commands in all synthetic probes including two step ceilings.')
    print('Digest',hashlib.sha256(json.dumps(out,sort_keys=True).encode()).hexdigest())
if __name__=='__main__':
    if sys.argv[1]=='--probe':
        assert sys.argv[2] in ('old','native','fixed')
        check(sys.argv[2],Path(sys.argv[3]),Path(sys.argv[4]))
    else:suite()

