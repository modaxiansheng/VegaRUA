"""RoboTwin trial core. The caller owns reset, recording and success evaluation."""
import numpy as np
import io,base64,hashlib,reset
def sha(blob):return hashlib.sha256(blob).hexdigest()

def digest(a):return sha(a.tobytes())

def seed(row,turn):
    return int(sha(f"x3-live-v1/{row['id']}/{turn}".encode())[:8],16)&0x7fffffff

def pack_image(img):
    from PIL import Image
    b=io.BytesIO();Image.fromarray(img).save(b,format='PNG')
    return base64.b64encode(b.getvalue()).decode()

def slots(pieces,n,mode):
    import numpy as np
    if mode=='stack':xs=np.array([0.])
    elif mode=='row':xs=(np.arange(n)-(n-1)/2)*.11
    else:raise ValueError('layout')
    def available(y):
        return min(np.hypot(g['center_xyz'][0]-x,g['center_xyz'][1]-y) for x in xs for g,_ in pieces)
    options=[-.118,-.18,-.065,-.218,-.03,.02,.065]
    y=next((y for y in options if available(y)>.092),max(options,key=available))
    if available(y)<.078:return None
    return [(float(x),y) for x in xs]

def near(g,xy,r=.044):
    return sum((a-b)**2 for a,b in zip(g['center_xyz'][:2],xy))<=r*r

def trace_observation(obs):
    return [digest(a) for a in obs[:4]]+[sha(obs[4].encode())]

def trial(env,obs,heading,arm,row,ask,detail,actions):
    from motor import extract,graspable,Rig,kin
    import numpy as np
    rig=Rig(env)
    rig.commands=actions
    detail['q_initial']=rig.state()
    table,pieces=extract(obs)
    kin.configure(table_z=table)
    start=[(g,m) for g,m in pieces if graspable(g)]
    n=len(start)
    detail.update(initial=trace_observation(obs),count=n,steps=[],first_ids=[digest(m) for _,m in start])
    if heading not in ('stack','row'):return 'invalid layout'
    if n<2 or n>4:return 'outside action interface'
    arrangement=slots(start,n,heading)
    if arrangement is None:return 'blocked layout'
    detail['slots']=arrangement
    note=''
    accepted=0
    placed=0
    bump=table
    for turn in range(n+2):
        if rig.over():break
        if turn:
            obs=reset.twin_obs(env)
            _,pieces=extract(obs,table)
        # Cell feedback is a new measurement. A release is not enough to count a placement.
        if heading=='stack':
            existing=[g for g,_ in pieces if near(g,arrangement[0]) and g['height_m']>.012]
            if existing:
                base=max(existing,key=lambda g:g['top_z'])
                dest=base['center_xyz'][:2]
                if base['top_z']>bump+.012:placed+=1
                bump=base['top_z']
            else:
                dest=arrangement[0];placed=0;bump=table
            z=bump
        else:
            free=[xy for xy in arrangement if not any(near(g,xy) and graspable(g) for g,_ in pieces)]
            if not free:break
            dest=free[0];placed=n-len(free);z=table
        pool=[(g,m) for g,m in pieces if graspable(g) and all(not near(g,u) for u in arrangement)]
        if not pool:return 'no visible source'
        if len(pool)>5:return 'too many sources'
        options=[]
        for g,_ in pool:
            # Copy only ordinary pose fields and support, no task identity or host annotations.
            opt={k:g[k] for k in ('center_xyz','top_z','height_m','length_m','width_m','centroid_rc','long_axis_deg','grasp_yaw')}
            opt.update(score=g['support_pixels'])
            options.append(opt)
        step=dict(observation=trace_observation(obs),placed=placed,options=options,mask_sha=[digest(m) for g,m in pool],
                  destination=[*dest,z],turn=turn)
        detail['steps'].append(step)
        if len(pool)==1:original=0
        else:
            reply=ask(dict(kind='move',rng=seed(row,turn),turn=turn,arm=arm,mode=heading,instruction=obs[4],
                           placed=placed,note=note,options=options,masks=[pack_image(m.astype(np.uint8)*255) for g,m in pool],
                           rgb=pack_image(obs[0])))
            step['receipt']=reply['receipt']
            step['displayed']=reply['index']
            if reply['index'] is None:return 'malformed selection'
            original=1-reply['index'] if arm.endswith('1') and reply['index'] in (0,1) else reply['index']
        assert original in range(len(pool))
        step['selected']=original
        j=len(rig.trace)
        motor=rig.transfer(pool[original][0],dest,z)
        step.update(motor=motor,motion=rig.trace[j:])
        note=motor['event']
        accepted+=1
    return 'terminal' if rig.over() else 'action budget' if accepted>=n+2 else 'layout filled'
