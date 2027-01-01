"""Typeset the additional comparisons from audited records only."""
import json,sys,itertools,collections
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from tables import tab,tex,interval,raw,rate,GAMES,DOMAINS
from independent import load,ROOT,compare
from replay import same
import joint,neutral_verify,program_verify
def strict(data):
    rows=[]
    for s,label in GAMES.items():
        z=data[s]['pooled']['check']
        n=z['all']['A']['n']
        v=z['complete']
        valid=v['A']['n']
        assert valid<=n
        rows.append([label,str(valid)+'/'+str(n),*[tex(z['all'][k]['delta']) for k in ('D-T','D-V','D-P')],
            *[tex(v[k]['delta']) for k in ('A','B','P-gap')]])
    return tab('x-strict',r'Switch effects and complete choices, in percentage points. The fraction counts complete policy draws over eligible draws. The first three effects use all draws. The last three effects use only draws with six parsed responses. In the action studies we require complete choices from both policies on the same start. The analysis archive provides the marginal intervals and individual parse rates.',
               'llrrrrrr',['Study','Complete','$D_T$','$D_V$','$D_P$','$A$','$B$','$B_P$'],rows)
def first(data):
    rows=[]
    for key in ('blocks','dtower','rcg'):
        line=data[key]['pooled']['first']
        if rows:rows.append(None)
        for cohort,tag in [('all','All'),('correct','Target first'),('wrong','Other first')]:
            z=line[cohort];k=z['starts']
            g=lambda a:rate(z['arms'][a].get('target',0),2*k)
            c=lambda a:rate(z['arms'][a].get('native',0),2*k)
            rows.append([GAMES[key] if cohort=='all' else '',tag,k,rate(z['rank_first'],k),
                         *[g(v+'0') for v in 'TVPW'],c('T0'),c('V0')])
    return tab('x-first',r'What if the controller always chose the first proposal? Rank gives the fraction of starts in which this would select the target. Columns $T$ through $W$ show the percentage of correct first choices across the two policies. The last two give native completion on the same starts. We use the ordinary recommendation and limit this table to starts where one proposal matches the target. The completion tests use a wider population.',
        'llrrrrrrrr',['Study','Top rank','$n$','Rank','$T$','$V$','$P$','$W$','$T$ end','$V$ end'],rows,gap='4.1')
def outlines(data,full,wide):
    family=[('color','Twin, color'),('ordered','Dojo, ordered')]
    rows=[]
    for s,label in family:
        if rows:rows.append(None)
        for name,title in [('BN','$B_N$'),('CN','$C_N$'),('UN','$U_N$'),('BN-B','$B_N-B$'),('CN-C','$C_N-C$'),('UN-U','$U_N-U$')]:
            row=data[s+'/'+name]
            g=full['results'][s]['models']
            parts=[g[m]['contrasts'][name]['delta'] for m in ('qwen','gemma')]
            if row['n']:compare(sum(parts)/2,row['delta'])
            rows.append([label if name=='BN' else '',title,row['n'],*map(tex,parts),tex(row.get('delta')),
                  interval(row.get('ci')),raw(row['p']),raw(row['holm']),raw(wide['outline/'+s+'/'+name]['holm40'])])
    return tab('x-outlines',r'Neutral outlines. Each of the first three rows per study uses $N$ in place of $V$. The next three give the paired difference from the original marks. Effects are in percentage points. The interval and test use the mean across the two fixed policies. The final columns use Holm correction over the twelve tests here and the forty pooled tests in the sensitivity analysis.',
          'llrrrrlrrr',['Study','Effect','$n$','Qwen','Gemma','Mean','95\\% interval','$p$','$p_{12}$','$p_{40}$'],rows,gap='3.2')
def qprob(row):
    return raw(row['holm']) if row['holm'] is not None else '---'
def programs(source,report,wide):
    roles=['both','qwen','gemma']
    if not source['n']:return ''
    names={'both':'Mean','gemma':'Gemma','qwen':'Qwen'}
    allrows=[];costs=[];reports=[];arms=[]
    tests=source['contrasts']
    for role in roles:
        if allrows:allrows.append(None)
        base=source['arms'][role];n=base['n']
        arms.append([names[role],n,*[base[k] for k in ('text','show','view')],
                    *[rate(base[k],n) for k in ('text','show','view')]])
        for x,y,a,b in [('show','text','V','T'),('show','view','V','P'),('view','text','P','T')]:
            key='-'.join((role,x,y))
            r=tests[key];e=r['estimate']
            assert base[x]-base[y]==r['gains']-r['losses']
            assert r['n']==n
            compare(e,(base[x]-base[y])/n)
            allrows.append([names[role] if a+b=='VT' else '','$'+a+'-'+b+'$',r['gains'],r['losses'],
                  tex(e),interval(r['ci']),interval(r['bounds']),tex(r['equal_task']),raw(r['p']),qprob(r)])
            if role!='both':
                t=report['opportunities'][key]
                parts=[t.get(k,0) for k in ('both','first_only','second_only','neither')]
                assert sum(parts)==n
                reports.append([names[role] if a+b=='VT' else '',a+' vs. '+b,*parts,t.get('same_first_tick',0),
                     t.get('same_first_report',0),t.get('same_first_report_and_tick',0)])
        if role!='both':
            if costs:costs.append(None)
            for key,name in [('text','T'),('show','V'),('view','P')]:
                r=report['diagnostics'][role+'-'+key];uf=r['per_episode']
                assert r['n']==n
                costs.append([names[role] if key=='text' else '',name,
                     uf['reports'],uf['refusals'],uf['selectors'],uf['plain']+uf['marked'],
                     f"{r['calls']/n:.1f}",f"{r['ticks']/n:.1f}",
                     f"{r['input_tokens']/n/1000:.1f}",f"{r['output_tokens']/n/1000:.1f}"])
    first=tab('program-rates',r'Full Python agent on RoboTwin. The three displays use the same complete starts. $n$ counts policy--start pairs per display. Counts for both policies together occupy the first row. The last three columns give percentages.',
            'lrrrrrrr',['Policy','$n$','$T$','$V$','$P$','$T$ (\\%)','$V$ (\\%)','$P$ (\\%)'],[["Both",*arms[0][1:]],*arms[1:]],gap='5')
    second=tab('program-tests',r'Differences in native completion for the program-writing agent, in percentage points. Gains and losses are discordant policy--start counts. The interval resamples tasks. Bounds keep the recorded outcomes and assign all missing outcomes to favor one side or the other. Task weights the named tasks equally. The first row is primary. The eight other tests share one Holm correction.',
            'llrrrrrrrr',['Policy','Effect','$+$','$-$','Mean','95\\% interval','Bounds','Task','$p$','$p_{8}$'],allrows,gap='3.1')
    third=tab('program-usage',r'Report delivery and cost on complete RoboTwin starts. The first four columns after the display count episodes with at least one report, refusal, selection and pair of extra images. The last four give means per episode for tool calls, simulator steps and input and output tokens in thousands. A reported choice need not trigger an image.',
        'llrrrrrrrr',['Policy','Arm','Report','Refusal','Select','Images','Calls','Steps','In (k)','Out (k)'],costs,gap='4')
    fourth=tab('program-opportunities',r'Opportunity for comparison in the full program study. The first four counts partition complete starts by which rollout returned a report. Among those with reports on both sides, the last three columns count pairs that agree on the first report time in simulator steps, the report digest or both. These are post-treatment descriptions.',
        'llrrrrrrr',['Policy','Displays','Both','Left only','Right only','Neither','Time','Report','Both match'],reports,gap='3.4')
    return '\n'.join([first,second,third,fourth])
def main():
    assert __debug__
    ref=ROOT/'reference'
    read=lambda k:load(ref/(k+'.json'))
    a=read('extra');o=neutral_verify.run();p=program_verify.run();z=joint.run()
    for k,t in [('neutral_verify',o),('program_verify',p),('joint',z)]:same(t,read(k))
    print(strict(a),first(a),outlines(o,read('neutral'),z['family']),programs(p,read('program'),z['family']),sep='\n')
if __name__=='__main__':main()
