"""Private benchmark checks. Export only to the held-out evaluator directory."""
import numpy as np
from drawer_sensor import rotation
def handles(env,obs):
    native=env.unwrapped.env
    model=native.sim.model
    data=native.sim.data
    key=native.drawer.handle_name
    out=[]
    def pose(x):return rotation(obs).T@(x-obs['state.base_position'])
    drawers=sorted([f for f in native.fixtures.values() if f.__class__.__name__=='Drawer'],key=lambda f:f.name)
    for f in drawers:
        options=[]
        for i in range(model.ngeom):
            name=model.geom_id2name(i) or ''
            if name.startswith(f.name+'_') and 'handle' in name:
                options.append(dict(name=name,xyz=pose(data.geom_xpos[i]),size=model.geom_size[i]))
        for i in range(model.nbody):
            name=model.body_id2name(i) or ''
            if name.startswith(f.name+'_') and 'handle' in name:
                options.append(dict(name=name,xyz=pose(data.body_xpos[i])))
        out.append(dict(handle=f.handle_name,target=f.handle_name==key,parts=options))
    assert len(out)>0 and sum(x['target'] for x in out)==1
    return out

def resolve(records,options):
    """Match only measured initial proposals. Motion and planner have no access to these references."""
    anchors=[]
    for item in records:
        centers=[part['xyz'] for part in item['parts'] if part['name'].endswith('_handle_g0')]
        if len(centers)==1:anchors.append((item['target'],item['handle'],centers[0]))
    anchors=sorted(anchors,key=lambda x:(not x[0],x[1]))
    if not anchors:return [None]*len(options)
    xyz=np.array([v[-1] for v in anchors])
    out=[]
    for point in options:
        dist=np.linalg.norm(xyz-point['xyz'],axis=1)
        j=int(np.argmin(dist))
        if dist[j]<=.045 and (len(dist)<2 or np.delete(dist,j).min()>.075):
            out.append(j if anchors[0][0] else j+1)
        else:out.append(None)
    return [i if i is not None and out.count(i)==1 else None for i in out]
