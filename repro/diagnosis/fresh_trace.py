"""Read only timing and public feedback flags for the complete four-way matched subset."""
from pathlib import Path
from collections import Counter
import json,sys,hashlib,gzip,re,concurrent.futures
def check(b):
    if not b:raise ValueError('missing or misaligned record')
def response(m):
    if m['role']!='user' or not isinstance(m['content'],list):return {},[]
    body="".join(p.get('text','') for p in m['content'])
    refs=[Path(p['image_ref']).name for p in m['content'] if 'image_ref' in p]
    q=re.search(r'<tool_response>\s*(\{.*?\})\s*</tool_response>',body,re.S)
    return json.loads(q[1]) if q else {},refs
def extract(keys):
    run=Path('gemma_fresh_1228')
    meta=(run/'final_audit.json').read_bytes()
    check(hashlib.sha256(meta).hexdigest()=='91c0f4f43cc5a90a5ea95166bb6e91f20e3694a041668ab82cb7a505bc51922f')
    wanted=set(keys)
    def batch(g):
        arm=g['start']['group']['condition']
        if arm=='text_warn':return []
        d=Path('runs')/g['pilot_name']
        raw=(d/'rows.jsonl').read_bytes()
        check(hashlib.sha256(raw).hexdigest()==g['record']['rows'])
        values=[]
        for r in map(json.loads,raw.splitlines()):
            k=(r['suite'],r['task'],r['seed'])
            if k not in wanted:continue
            p=d/'duplex'/r['tag']
            sc=json.loads((p/'result.json').read_bytes())['scoring']
            first=sc['doubts'][0]
            pick=next(q for q in sc['picks'] if not q['refused'] and q['doubts_before'])
            turns=json.loads((p/'tool_turns.json').read_bytes())
            messages=json.loads((p/'messages.json').read_bytes())
            indices=[i for i,t in enumerate(turns) if t['tool']=='python']
            out=dict(key=k,arm=arm,doubt=first['step'],pick=pick['step'],direct=pick.get('doubt')==0,
                     reply=None,marked=False,empty=None,skipped=None)
            for msg in messages:
                body,refs=response(msg)
                if 'decision_required' not in body:continue
                groups=body['decision_required'].get('groups',[])
                if not groups:continue
                idx=indices[body['cell']-1]
                start=sum(t['env_steps'] for t in turns[:idx])
                end=start+turns[idx]['env_steps']
                check(start<=first['step']<=end)
                check(groups[0]['query']==first['query'])
                out.update(reply=end,marked=all(any('candidates_1_'+kind+'.' in name for name in refs) for kind in ('marked','crops')),
                           empty=body['stdout']=='',skipped=bool(body['decision_required'].get('not_executed')))
                source=[(p/'workspace'/f'cell_{j:03d}.py').read_bytes() for j in range(1,body['cell']+1)]
                def digest(thing):
                    return hashlib.sha256(json.dumps(thing,sort_keys=True).encode()).hexdigest()
                check(len(pick['near'])>=2 and pick['object']==pick['near'][0][0])
                out['nearest_margins']=[v for _,v in pick['near'][:2]]
                measured=[]
                for obj,dist in first['two']:
                    candidates=[m for (_,a,b),m in zip(first['shown'],first['measured']) if a==obj and b==dist]
                    check(bool(candidates))
                    measured.append(candidates[0])
                out.update(pre_call=digest([hashlib.sha256(code).hexdigest() for code in source]),
                    input_pin=digest([r['images'],r['prompt'],r['sample_seed'],r['cap']]),
                    before=digest([first['query'],first['camera'],first['step'],first['two'],measured]),
                    measurements=measured+[pick.get('measured')],
                    identities=[dict(name=a,distance=b,fixture=a in sc['fixtures']) for a,b in first['two']+[[pick['object'],pick['distance_m']]]])
                break
            values.append(out)
        return values
    with concurrent.futures.ThreadPoolExecutor(4) as ex:
        rows=[r for b in ex.map(batch,json.loads(meta)['groups']) for r in b]
    check(len(rows)==904)
    with gzip.GzipFile(fileobj=sys.stdout.buffer,mode='wb',mtime=0) as f:
        for r in rows:f.write((json.dumps(r,separators=(',',':'))+'\n').encode())
def main():
    d=Path(__file__).resolve().parent
    sys.path.insert(0,str(d.parent/'closed'))
    import audit as a
    t=a.load(d.parent/'closed/fresh.jsonl.gz','fresh')
    keys=a.matched(t,sorted(t['text']))
    check(len(keys)==226)
    if sys.argv[1:]==['--prepare']:
        print(Path(__file__).read_text().rsplit('if __name__',1)[0])
        print('extract('+repr(keys)+')')
        return
    with gzip.open(d/'fresh_trace.jsonl.gz') as f:ev=list(map(json.loads,f))
    check(len(ev)==len(set((tuple(v['key']),v['arm']) for v in ev))==904)
    summary={}
    for c in a.MAIN:
        obs=[r for r in ev if r['arm']==c]
        check(set(tuple(v['key']) for v in obs)==set(keys))
        got=[r for r in obs if r['reply'] is not None]
        summary[c]=dict(n=len(obs),feedback=len(got),marked=sum(r['marked'] for r in got),
               motion_before=sum(r['reply']>r['doubt'] for r in got),
               accepted_before=sum(r['pick']<r['reply'] for r in got),
               empty=sum(r['empty'] for r in got),skipped=sum(r['skipped'] for r in got),direct=sum(r['direct'] for r in obs))
    for label,omit in [('first_report_link',{tuple(r['key']) for r in ev if not r['direct']}),
                       ('pictures_present',{tuple(r['key']) for r in ev if r['arm'].startswith('show') and not r['marked']})]:
        summary[label]=a.effects(t,[k for k in keys if k not in omit])[0]
    sys.path.insert(0,str(d.parent/'interface'))
    from events import fits
    bykey={k:[r for r in ev if tuple(r['key'])==k] for k in keys}
    def common(rows,fields):
        return all(len({r[field] for r in rows})==1 for field in fields)
    def geometry(rows):
        return all(identity['fixture'] or fits(shape) is True for r in rows for identity,shape in zip(r['identities'],r['measurements']))
    def half_radius(rows):
        return all(z['distance']<=(.085 if z['fixture'] else .06) for r in rows for z in r['identities'])
    for r in ev:
        episode=t[r['arm']][tuple(r['key'])]
        ids=[z['name'] if z['distance']<=(.17 if z['fixture'] else .12) else None for z in r['identities']]
        check(ids==episode['two']+[episode['object']])
    check(all(common(rows,['input_pin']) for rows in bykey.values()))
    tests={'common_geometry':lambda rows: common(rows,['before']),
           'common_code':lambda rows: common(rows,['pre_call']),
           'common_both':lambda rows: common(rows,['before','pre_call']),
           'shape_filter':geometry,'half_radius':half_radius,
           'combined':lambda rows: geometry(rows) and half_radius(rows) and common(rows,['before','pre_call'])}
    def margin(rows):
        return min(round(r['nearest_margins'][1]-r['nearest_margins'][0],5) for r in rows)
    for mm in [0,10,20,30,40,50]:
        tests['minimum_gap_mm_'+str(mm)]=lambda rows,mm=mm: margin(rows)>=mm/1000
    tests['combined_20mm']=lambda rows: tests['combined'](rows) and margin(rows)>=.02
    for label,test in tests.items():
        kk=[k for k,rows in bykey.items() if test(rows)]
        summary[label]=a.effects(t,kk)[0]
    print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
