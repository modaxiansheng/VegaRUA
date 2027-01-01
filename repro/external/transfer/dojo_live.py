"""RoboDojo trial core. Pass a calibrated initial reference, sensor report and simulator adapter."""
from dojo_motor import *
from embodied import pack_image,digest,trace_observation,near,sha
def seed(name,turn):
    return int(sha(f'dtower-v1/{name}/{turn}'.encode())[:8],16)&0x7fffffff

def read_state(raw):
    return np.concatenate([np.r_[raw.arms[side].xyz,raw.arms[side].opening] for side in ['left','right']])

def discrepancy(rec,ref,raw):
    obs=observation(raw)
    assert raw.instruction==rec['instruction'] and np.array_equal(obs[2],ref[2])
    a,b=ref[1],obs[1]
    valid=np.isfinite(a)&np.isfinite(b)
    assert valid.sum()>1000
    diff=np.abs(a[valid]-b[valid])
    return dict(T=float(np.max(np.abs(ref[3]-obs[3]))),ee=float(np.max(np.abs(read_state(raw)-rec['pose']))),
                table=float(abs(raw.table_z-rec['table'])),rgb_equal=bool(np.array_equal(obs[0],ref[0])),
                depth_equal=bool(np.array_equal(a,b,equal_nan=True)),depth_missing=int((np.isfinite(a)^np.isfinite(b)).sum()),
                pixels=int(a.size),depth_limit=float(np.max(diff)),depth_p999=float(np.quantile(diff,.999)),
                depth_area=float(np.mean(diff>.001)))

def loose(g):
    h,l,w=g['height_m'],g['length_m'],g['width_m']
    return .02<h<.060 and w>.016 and l<.08 and max(l,h)<=2.4*min(h,w)

def trial(env,ref,rec,row,arm,exchange,item):
    first=segments(ref,rec['table'])
    visible=[(g,m) for g,m in first if loose(g)]
    item.update(initial=trace_observation(ref),count=len(visible),first_ids=[digest(m) for g,m in visible])
    if not 2<=len(visible)<=5:return 'outside action interface'
    choices=[(0.,y) for y in (-.115,-.155,-.075,-.18,-.03)]
    dest=next((xy for xy in choices if all(not near(g,xy,.072) for g,m in visible)),None)
    if dest is None:return 'no safe destination'
    item['target']=dest
    obs=ref
    table=rec['table']
    side=float(np.median([g['height_m'] for g,m in visible]))
    driver=Driver(env,table)
    feedback=''
    for turn in range(5):
        if driver.over():return 'terminal'
        if turn:obs=observation(env.observe())
        pieces=segments(obs,table) if turn else first
        center=[g for g,m in pieces if near(g,dest,.038)]
        if center:
            top=max(center,key=lambda g:g['top_z'])
            level=min(3,max(1,round(top['height_m']/side)))
            xy=top['center_xyz'][:2]
            z=top['top_z']
        else:
            level=0;xy=dest;z=table
        if level>=3:return 'three levels observed'
        candidates=[(g,m) for g,m in pieces if loose(g) and not near(g,dest,.038)]
        if not 1<=len(candidates)<=5:return 'no legal candidate list'
        options=[]
        for g,m in candidates:
            a={key:g[key] for key in ('center_xyz','top_z','height_m','length_m','width_m','centroid_rc','long_axis_deg','grasp_yaw')}
            a['score']=g['support_pixels']
            options.append(a)
        step=dict(turn=turn,mask_sha=[digest(m) for g,m in candidates],options=options,
                  observation=trace_observation(obs),placed=level,destination=[*xy,z])
        item['steps'].append(step)
        if len(options)==1:original=0
        else:
            msg=dict(kind='move',rng=seed(row['id'],turn),turn=turn,arm=arm,mode='stack',instruction=obs[4],
                     camera='cam_head',placed=level,note=feedback,options=options,
                     masks=[pack_image(m.astype(np.uint8)*255) for g,m in candidates],rgb=pack_image(obs[0]))
            reply=exchange(msg)
            step['receipt']=reply['receipt']
            step['displayed']=idx=reply['index']
            if idx is None:return 'malformed selection'
            original=1-idx if arm.endswith('1') and idx in (0,1) else idx
        assert 0<=original<len(options)
        step['selected']=original
        j,l=len(driver.records),len(driver.actions)
        servo=driver.transfer(candidates[original][0],xy,z)
        if not driver.over():
            env._home_steps=0
            driver.ended=env.home()
        step.update(motor=servo,motion=driver.records[j:],commands=driver.actions[l:],tick=env.steps)
        feedback=servo['event']
    return 'action budget'
