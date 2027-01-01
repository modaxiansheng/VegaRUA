"""Trusted RoboTwin process. Its wire accepts only observations and finite native joint targets."""
import io,os,sys,json,socket,traceback,hashlib,struct,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from checkpoints import read,persist,sha,arrayfile,put
X=Path(os.environ['XR_HOME'])
D=Path(os.environ['XR_P'])
CONFIG=read(Path(os.environ['XR_TASKS']))
OUT=Path(os.environ['XR_NATIVE'])
CAMERAS=('cam_head','cam_left_wrist','cam_right_wrist')
def send(sock,data):
    sock.sendall(struct.pack('!I',len(data))+data)
def status(rig):
    return dict(**rig.status(),over=bool(rig.over()))
def observation(api,env,rig):
    import numpy as np
    raw=env.get_obs()
    views=api.convert_vision(raw)
    state=rig.state()
    basic={};measured={}
    for i,a in enumerate(('left','right')):
        basic[a+'_arm_joint_state']=state['qpos_target14'][7*i:7*i+6]
        basic[a+'_ee_joint_state']=[state[a+'_gripper']]
        measured[a+'_arm']=state['arm_qpos_real12'][6*i:6*i+6]
        measured[a+'_fingers']=state[a+'_finger_qpos']
    meta=dict(state=basic,additional_info=dict(pyrualean=dict(**status(rig),measured=measured)),instruction=env.get_instruction())
    arrays={}
    for name in CAMERAS:
        for k in ('color','depth','extrinsics_matrix','intrinsic_matrix'):
            a=views[name][k]
            assert a.dtype.kind in 'fiub'
            arrays[name+'_'+k]=np.ascontiguousarray(a)
    arrays['meta']=np.frombuffer(json.dumps(meta,sort_keys=True,allow_nan=False).encode(),np.uint8)
    return arrays
def payload(data):
    import numpy as np
    buf=io.BytesIO()
    np.savez(buf,**data)
    return buf.getvalue()
def reference(spec):
    r=spec['row']
    if spec['source']=='bcheck' or spec['source']=='blocks':
        file=X/'paired'/spec['source']/'screens'/(r['id']+'.json')
        rec=read(file)
        assert rec['status']=='accepted' and rec['row']==r
        assert sha(file.read_bytes())==spec['meta']
        return rec['instruction'],rec['initial'][0]
    assert spec['source']=='catalog'
    file=X/'work'/spec['from_job']/r['id']/'frame.json'
    assert sha(file.read_bytes())==spec['meta']
    rec=read(file)
    assert rec['id']==r['id'] and rec['sha']['rgb']==spec['rgb']
    return rec['instruction'],spec['rgb']
def run(api,spec,arm,actor,control):
    import numpy as np
    from motor import Rig
    row=spec['row']
    instruction,digest=reference(spec)
    cfg,robot=api.load_task_args(dict(task_name=row['task'],task_config=row['split'],policy_name='VegaRUA'))
    assert robot=='aloha-agilex'
    cfg.update(eval_mode=True,eval_video_log=False,render_freq=0,save_data=False)
    cfg['data_type'].update(depth=True,mesh_segmentation=False,actor_segmentation=False)
    env=api.class_decorator(row['task'])
    mode=CONFIG['study']
    loc=X/'paired'/mode/CONFIG['model']/row['id']/arm
    try:
        env.setup_demo(now_ep_num=row['ep'],seed=row['seed'],is_test=True,**cfg)
        env.set_instruction(instruction=instruction)
        rig=Rig(env)
        first=observation(api,env,rig)
        assert sha(first['cam_head_color'].tobytes())==digest,'initial head camera mismatch'
        signature={k:sha(v.tobytes()) for k,v in first.items()}
        start=dict(id=row['id'],sensors=signature,horizon=int(env.step_lim),instruction=sha(instruction.encode()))
        shared=X/'paired'/mode/'screens'/(row['id']+'.json')
        from checkpoints import lock
        with lock(shared.with_suffix('.lock'),True):persist(shared,start)
        assert not rig.over() and not env.take_action_cnt
        p=actor.makefile('rb',buffering=0)
        control.sendall(b'READY\n')
        calls=0
        while True:
            msg=p.readline(2048)
            if not msg:break
            assert msg.endswith(b'\n') and calls<20000
            calls+=1
            if msg==b'OBS\n':
                send(actor,payload(observation(api,env,rig) if env.take_action_cnt else first))
            else:
                assert msg.startswith(b'GO ')
                q=json.loads(msg[3:])
                assert type(q)==list and len(q)==14 and all(type(v) in (int,float) and np.isfinite(v) and abs(v)<=12 for v in q)
                assert -1e-4<=q[6]<=1.0001 and -1e-4<=q[13]<=1.0001
                # Duplicate requests after a native terminal event are no-ops.
                # Reply with the same public status and never step past termination.
                if not rig.over():
                    assert rig.run([q],lambda:None)==1
                send(actor,json.dumps(status(rig)).encode())
        assert int(env.take_action_cnt)==len(rig.commands)
        out=dict(id=row['id'],arm=arm,model=CONFIG['model'],start_sha=sha(shared.read_bytes()),ticks=int(env.take_action_cnt),
                 command_sha=arrayfile(loc/'actions.npz',commands=np.asarray(rig.commands,dtype=float).reshape(-1,14)),
                 native=bool(env.eval_success),requests=calls)
        persist(loc/'native.json',out)
    finally:env.close_env()
