"""Translation of ordinary spatial phrases into RGB-D relations among visible dishware.
No task name, demonstration, object id or evaluator result is available inside resolve().
"""
import os,re,json,hashlib
import numpy as np
from rgbd import components
from rims import rings

def family(p):
    # Flat dishes and open vessels are separable by their measured aspect.
    return 'flat' if p.depth < .36*p.radius else 'deep'
def same(a,b):
    return abs(a.radius-b.radius)<.11*max(a.radius,b.radius) and abs(a.depth-b.depth)<.016
def gap(p,xy):
    return float(np.linalg.norm(p.center-xy))
def edge(a,b):
    return max(0.,gap(a,b.center)-a.radius-b.radius)
def anchor(text,rounds,items,chosen):
    if re.search(r'plate|saucer',text):
        q=[k for k in rounds if family(k)=='flat']
        return max(q,key=lambda k:k.radius) if q else None
    if re.search(r'ramekin|cup|small bowl',text):
        q=[k for k in rounds if family(k)=='deep' and not same(k,chosen)]
        return min(q,key=lambda k:k.radius) if q else None
    if 'box' in text:
        q=[u for u in items if .012<u.height<.09 and .015<u.width<u.length*.95 and u.length<.180
           and all(np.linalg.norm(u.xy-v.center)>v.radius for v in rounds)]
        if not q:return None
        return min(q,key=lambda u:u.height/max(u.length,.001))
    return None
def grounding(text,views):
    instruction=' '.join(text.lower().strip(' .').split())
    m=re.fullmatch(r'(?:pick(?: up)? |put |move |place )(?:the |an? )?(.*?)\bbowl\b\s*(.*?)(?: and (?:place|put|move|drop) it)? (?:onto|on) (?:the |a )?(plate|saucer)',instruction)
    if not m:return None
    modifier,relation,destination=m.groups()
    if ' and ' in modifier:return None
    cam=views['cam_head']
    rs=rings(cam)
    objects=components(cam,.765,max_h=.40)
    cups=[r for r in rs if family(r)=='deep']
    if not cups:return None
    def importance(u):
        return sum(same(u,v) for v in cups),u.radius, -u.luminance if 'black' in modifier else 0.
    typ=max(cups,key=importance)
    options=[u for u in cups if same(typ,u)]
    dest=anchor(destination,rs,objects,typ)
    if not dest:return None
    def pick(u):
        a=anchor(relation,rs,objects,typ)
        def offset(b):
            return edge(u,b) if hasattr(b,'center') else max(0.,gap(u,b.xy)-u.radius-.5*b.width)
        if not relation:return 0.
        if 'between ' in relation:
            vals=relation.split('between ',1)[1].split(' and ')
            if len(vals)!=2:return None
            pair=[anchor(a,rs,objects,typ) for a in vals]
            if not all(p is not None and hasattr(p,'center') for p in pair):return None
            l,h=[p.center for p in pair]
            delta=h-l
            f=(u.center-l)@delta/max(1.e-8,delta@delta)
            return float(np.linalg.norm(u.center-l-f*delta)+.2*abs(f-.5))
        if 'table center' in relation or 'middle of the table' in relation:return gap(u,np.zeros(2))
        if re.search(r'next to|adjacent|close to|near ',relation) and a is not None:return offset(a)
        # For a supported vessel compare visible support geometry. A tall side
        # wall whose top is above the rim indicates containment, not a tabletop.
        if not re.search(r'^(?:on|in|inside) ',relation):return None
        near=[d for d in objects if gap(u,d.xy)<max(d.length*.68,u.radius)]
        base=max(near,key=lambda d:d.height*d.width*d.length) if near else None
        elev=u.support-.765
        if base is None:return .9
        depth=base.top-u.top
        side=max(base.width,base.length)
        if re.search(r'cabinet|drawer|shelf',relation):
            inside=relation.startswith(('in ','inside '))
            return .4*float((depth>0.005)!=inside)-elev-.20*side
        if re.search(r'stove|cooktop|burner',relation):
            # Elevated, broad low platform under a container.
            return max(0.,base.height-.145)+max(0.,.16-side)+abs(elev-.04)
        if 'box' in relation:
            return abs(elev-.025)+max(0.,side-.15)+.08*float(elev<.007)
        if re.search(r'ramekin|cup|bowl',relation):
            # Stacked rims can hide the smaller support. Look for a curved
            # profile underneath rather than requiring a second exposed rim.
            return abs(elev-.055)+max(0.,side-.14)+.08*float(elev<.01)
        return None
    values=[pick(u) for u in options]
    if any(x is None for x in values):return None
    i=int(np.argmin(values))
    return options[i],dest,dict(relation=relation,options=[u.short() for u in options],plate=dest.short(),dist=values,pick=i)
