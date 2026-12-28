"""Optional reconstruction from a separately held run. No model execution."""
import argparse
import hashlib
from functools import lru_cache
import json
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "interface"))
import events as dr
import paired as p


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def oldhash(thing):
    return hashlib.sha256(json.dumps(thing, sort_keys=True).encode()).hexdigest()


def feedback(msg):
    parts=msg["content"]
    if msg["role"]!="user" or not isinstance(parts,list):return {},[]
    body=''.join(p.get('text','') for p in parts)
    data=re.search(r'<tool_response>\s*(\{.*?\})\s*</tool_response>',body,re.S)
    names=[Path(p['image_ref']).name for p in parts if 'image_ref' in p]
    if not data:return {},names
    try:return json.loads(data[1]),names
    except json.JSONDecodeError:return {'unparsed':True},names
def timing(p,sc,arm,version):
    first=sc['doubts'][0]
    pick=next((q for q in sc['picks'] if not q['refused'] and q['doubts_before']),None)
    v=dict(doubt_step=first['step'],pick_step=pick['step'] if pick else None,
           direct=bool(pick and pick.get('doubt')==0),pictures=first['pictures'],
           geometry=None,gap_mm=None,object_fit=None,half_radius=None,
           reply_step=None,marked=False,source=None,empty=None,
           skipped=None,unresolved=None)
    measured=[]
    if first.get('two'):
        for name,dist in first['two']:
            candidates=[m for (_,a,b),m in zip(first['shown'],first.get('measured') or []) if a==name and b==dist]
            if not candidates:break
            measured.append(candidates[0])
        if len(measured)==2:
            v['geometry']=oldhash([first['query'],first['camera'],first['step'],first['two'],measured])
            if pick:
                fixtures=set(sc['fixtures'])
                entries=first['two']+[[pick['object'],pick['distance_m']]]
                shapes=measured+[pick.get('measured')]
                v['object_fit']=all(name in fixtures or dr.fits(shape) is True for (name,_),shape in zip(entries,shapes))
                v['half_radius']=all(dist<=(.085 if name in fixtures else .06) for name,dist in entries)
    if pick is not None and len(pick.get('near') or [])>=2 and pick['near'][0][0]==pick['object']:
        v['gap_mm']=round((pick['near'][1][1]-pick['near'][0][1])*1000,3)
    original=version=='original'
    if original and (not arm.startswith('show') or first['pictures']!='attached'):
        v['unresolved']='no_marked_reply'
        return v
    turns=read(p/'tool_turns.json')
    indices=[i for i,t in enumerate(turns) if t['tool']=='python']
    unparsed=False
    for msg in read(p/'messages.json'):
        b,refs=feedback(msg)
        unparsed|=bool(b.get('unparsed'))
        if original:
            if not b.get('candidate_pictures'):continue
        else:
            groups=b.get('decision_required',{}).get('groups',[])
            if not groups:continue
            if groups[0]['query']!=first['query']:
                v['unresolved']='query_mismatch'
                return v
        cell=b.get('cell',0)
        if not (type(cell)==int and 0<cell<=len(indices)):
            v['unresolved']='cell'
            return v
        idx=indices[cell-1]
        start=sum(t['env_steps'] for t in turns[:idx])
        end=start+turns[idx]['env_steps']
        if not start<=first['step']<=end:
            v['unresolved']='step_mismatch'
            return v
        marked=all(any('candidates_1_'+kind+'.' in name for name in refs) for kind in ('marked','crops'))
        if original and not marked:
            v['unresolved']='image_mismatch'
            return v
        v.update(reply_step=end,marked=marked,empty=b.get('stdout')=='',
                  skipped=None if original else bool(b['decision_required'].get('not_executed')))
        paths=[p/'workspace'/f'cell_{j:03d}.py' for j in range(1,cell+1)]
        if all(f.is_file() for f in paths):v['source']=oldhash([sha(f) for f in paths])
        return v
    v['unresolved']='unparseable' if unparsed else 'no_reply'
    return v

@lru_cache(maxsize=3)
def index(filename):
    entries = {}
    for r in p.lines(HERE / (filename + ".jsonl.gz")):
        group = entries.setdefault((r["version"], r["cell"]), {})
        p.check(r["tag"] not in group, "duplicate record")
        group[r["tag"]] = r
    return entries


def verify_group(root, version, cell):
    """Check a separately held full group of forty episodes against its issued records."""
    raw = [json.loads(line) for line in (root / "rows.jsonl").read_bytes().splitlines()]
    p.check(len(raw) == len({r["tag"] for r in raw}) == 40 and len({r["seed"] for r in raw}) == 1,
            "expected one group of 40 starts")
    def keys(filename):
        return index(filename)[version, cell]
    facts, events, finishes = (keys(k) for k in ("inputs", "exposure", "finishes"))
    guides = read(HERE / "guides.json")
    for r in raw:
        tag = r["tag"]
        d = root / "duplex" / tag
        fact = facts[tag]
        p.check(sha(d / "result.json") == fact["result"], "result changed")
        sc = read(d / "result.json")["scoring"]
        ep = dr.episode(sc)
        row = {x:r[x] for x in ("suite","task","seed","steps","requests","input_tokens","output_tokens","policy_wall_s")}
        row.update({x:ep[x] for x in ("doubt","picked","linked","object","two","two_right","right","skipped")})
        row.update(cell=cell, solved=bool(r["finish_success"]), solved_ever=bool(r["solved_within_budget"]))
        p.check(fact["record"] == p.digest(row), "scored row changed")
        if row["doubt"]:
            event = dict(version=version, cell=cell, tag=tag, **timing(d, sc, cell, version))
            p.check(events[tag] == event, "trace changed")
        stop = dict(version=version, cell=cell, tag=tag, result=fact["result"],
                    accepted=sum(not z["refused"] for z in sc["picks"]),
                    claimed_success=r["finish_status"]=="success", solved=row["solved"])
        p.check(stop == finishes[tag], "finish changed")
        p.check(sha(d / "prompt.txt") == fact["prompt"] and
                (d / "prompt.txt").read_bytes().count(guides[version].encode()) == 1, "prompt changed")
        other = "revised" if version == "original" else "original"
        swapped = (d / "prompt.txt").read_bytes().replace(guides[version].encode(), guides[other].encode())
        p.check(p.raw_digest(swapped) == index("inputs")[other, cell][tag]["prompt"], "guide swap")
        for i, name in enumerate(("cam_head.png","cam_right_wrist.png"), 1):
            p.check(sha(d / "images" / f"{i:03d}_{name}") == r["images"][name], "frame changed")
        p.check(p.digest(r["images"]) == fact["cameras"], "recorded frame hashes changed")
    return len(raw)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", type=Path)
    parser.add_argument("version", choices=p.VERSIONS)
    parser.add_argument("cell", choices=p.CELLS)
    args = parser.parse_args()
    print(verify_group(args.group, args.version, args.cell), "archived episodes verified")
