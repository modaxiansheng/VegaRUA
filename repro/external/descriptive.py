"""Descriptive interpretation checks, recorded after launch and before formal readout."""
from pathlib import Path
import json,sys
from collections import Counter
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from independent import load,DOMAINS,POLICIES,ORDERED

def pairs(items):
    table={'both':0,'V_only':0,'baseline_only':0,'neither':0}
    for v,b in items:
        table['both' if v and b else 'V_only' if v else 'baseline_only' if b else 'neither']+=1
    return dict(n=sum(table.values()),net=table['V_only']-table['baseline_only'],**table)

def fixed(data,models,ref):
    field='ref' if ref=='icon_target' else 'native'
    bundle=[(r[ref],t) for r in data if r[ref] in (0,1) for m in models for t in r[field][m]]
    results={}
    for scope,pick in [('all',(0,1)),('rank_correct',(0,)),('rank_wrong',(1,))]:
        focused=[(key,t) for key,t in bundle if key in pick]
        b=results[scope]=dict(n=len(focused),rank=sum(key==0 for key,t in focused))
        for arm in ('V0','T0','W0','P0','X0'):
            b[arm]=sum(t[arm]==key for key,t in focused)
            if arm!='V0':
                c=pairs((t['V0']==key,t[arm]==key) for key,t in focused)
                assert c['net']==b['V0']-b[arm]
                b['V0-'+arm]=c
    return results

def class_of(row,new,old):
    if not row['goal']:return 'no_reference'
    if new is None and old is None:return 'neither_selected'
    target=row['mapping'].index(0)
    if new==target and old!=target:return 'corrected'
    if new!=target and old==target:return 'new_error'
    return 'other_ties'

def live(data,models,shared):
    output=dict(starts=len(data),paired=len(data)*len(models))
    for arm in ('V0','T0','P0','W0','X0'):
        sample=[r['decisions'][m][arm] for m in models for r in data]
        output[arm]={k:sum(int(v[k]) for v in sample) for k in ('native','ticks','calls','transfers')}
        if shared:output[arm]['ever']=sum(int(v['ever']) for v in sample)
        if arm=='V0':continue
        contrast=[]
        for m in models:
            for r in data:
                a=r['decisions'][m]
                delta=class_of(r,a['V0']['selected'],a[arm]['selected'])
                contrast.append((delta,a['V0']['native'],a[arm]['native']))
        y=output['V0-'+arm]=pairs((v,b) for _,v,b in contrast)
        y['partition']={g:pairs((v,b) for k,v,b in contrast if k==g)
            for g in ('no_reference','neither_selected','other_ties','new_error','corrected')}
        for k in ('n','net','both','V_only','baseline_only','neither'):
            assert y[k]==sum(x[k] for x in y['partition'].values())
        assert y['net']==output['V0']['native']-output[arm]['native']
    if shared:
        for name in ('rank','direction','ceiling'):
            output[name]={k:sum(r['baselines'][name][k] for r in data) for k in ('native','ever')}
    return output

def analyze(records):
    outcomes={}
    for name,scope in [('pooled',POLICIES)]+[(m,[m]) for m in POLICIES]:
        v=outcomes[name]={}
        for d in DOMAINS:v['icon-'+d]=fixed(records['x3'][d],scope,'icon_target')
        v['expert']=fixed(records['x3']['twin'],scope,'expert')
        for study,rows in [('blocks',records['blocks']),
                           ('ordered',[r for r in records['dtower'] if not r['gaps'] and r['task']==ORDERED]),
                           ('free',[r for r in records['dtower'] if not r['gaps'] and r['task']!=ORDERED]),
                           ('rcg',[r for r in records['rcg'] if r['first']])]:
            v[study]=live(rows,scope,study=='rcg')
    return outcomes
if __name__=='__main__':
    assert __debug__
    data={s:load(ROOT/'records'/(s+'.json.gz')) for s in ('x3','blocks','dtower','rcg')}
    print(json.dumps(analyze(data),sort_keys=True,indent=2))
