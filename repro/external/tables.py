"""Generate appendix tables from the independently verified, blinded-study exports."""
from pathlib import Path
import sys,math,json,collections,os
from decimal import Decimal,ROUND_HALF_UP
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from independent import all_checks,load,DOMAINS,ORDERED,SETTINGS
from replay import same
from descriptive import analyze

GAMES={'twin':'Twin, fixed','dojo':'Dojo, fixed','casa':'Casa, fixed',
       'blocks':'Twin, blocks','dtower':'Dojo, ordered','rcg':'Casa, drawer'}
mathlabel={'A':'$A$','B':'$B$','P-gap':'$B_P$','C':'$C$','U':'$U$','U-P':'$U_P$'}
def tex(x,n=2,pct=True):
    if x is None:return '---'
    v=Decimal(str(x))*(100 if pct else 1)
    q=v.quantize(Decimal(1).scaleb(-n),rounding=ROUND_HALF_UP)
    return ('$-$' if q<0 else '')+f'{abs(q):.{n}f}'
def raw(x):
    if x<.0001:return '$<.0001$'
    return ('1' if x>=.99995 else f'{x:.4f}'.lstrip('0'))
def interval(ci):
    if ci is None:return '---'
    return '['+', '.join(tex(v) for v in ci)+']'
def rate(a,b):
    if not b:return '---'
    return tex(Decimal(a)/Decimal(b),1)
def tab(name,caption,align,heads,rows,font='small',gap='4.6'):
    body=[]
    for row in [heads,*rows]:
        if row is None:body.append(r'\midrule');continue
        assert len(row)==len(heads)
        body.append(' & '.join(map(str,row))+r'\\')
    body.insert(1,r'\midrule')
    return '\n'.join([r'\begin{table}[htbp]',r'\centering',r'\caption{'+caption+'}',
          r'\label{tab:'+name+'}','\\'+font,r'\setlength{\tabcolsep}{'+gap+'pt}',
          r'\begin{tabular}{@{}'+align+'@{}}',r'\toprule',*body,r'\bottomrule',r'\end{tabular}',r'\end{table}',''])
def column(reports,s,m):
    if s in DOMAINS:return reports['x3'][s]['secondary'][m]
    if s=='blocks':return reports[s]['results'][m]
    if s=='dtower':return reports[s]['tasks'][ORDERED]['estimators'][m]
    return reports[s]['estimators'][m]
def core(reports,rates):
    rows=[]
    for s,n in GAMES.items():
        if rows:rows.append(None)
        for tag,label in mathlabel.items():
            if s in DOMAINS and tag in ('C','U','U-P'):continue
            c=rates[s+'/'+tag]
            q,g=[column(reports,s,m)['contrasts'][tag] for m in ('qwen','gemma')]
            assert c['n']==q['n']==g['n']
            if c['n']:assert abs((q['delta']+g['delta'])/2-c['delta'])<1e-12
            rows.append([n if tag=='A' else '',label,c['n'],tex(q['delta']),tex(g['delta']),tex(c['delta']),
                        interval(c['ci']),raw(c['p']),raw(c['holm']),raw(c['all27_sensitivity'])])
    assert len([x for x in rows if x])==27
    return tab('external-tests',r'All 27 external comparisons, in percentage points. $n$ counts eligible starts before averaging across Qwen and Gemma. Each policy contributes equally. Intervals are marginal 95\% bootstrap intervals for the mean. The last three columns report the unadjusted two-sided probability, the prespecified Holm adjustment and the additional adjustment over all 27 tests. The last column is a sensitivity check. For the fixed questions the units of inference are families (Table~\ref{tab:census}). For actions they are starts within the indicated tasks. $B_P$ compares switch effects for repeats and linked images. $U_P$ compares completion with images and repeats.',
        'llrrrrlrrr',['Study','Test','$n$','Qwen','Gemma','Mean','Interval','Raw','Holm','All 27'],rows,gap='3.5')
def robust(reports):
    rows=[]
    for s,n in GAMES.items():
        t=column(reports,s,'pooled')
        c=t['contrasts']['B']
        part=t['complete_pairs' if s in DOMAINS else 'strict' if s=='blocks' else 'complete']['B']
        v=[] if not c['n'] else c['invalid_bounds']
        aux=reports['x3'][s]['secondary'] if s in DOMAINS else None
        typ=[tex(aux[side]['B']['delta']) for side in ('typed','generic')] if aux else ['---']*2
        a=[c.get('n_pairs',c.get('n_model_pairs',0)),part.get('n_pairs',part.get('n_model_pairs',0))]
        rows.append([n,tex(c['delta']),str(a[1])+'/'+str(a[0]),tex(part['delta']),interval(v) if v else '---',
                    tex(c.get('task_balanced',c.get('balanced'))),*typ])
    return tab('external-choices',r'How sensitive is $B$ to missing choices? Complete uses all six basic replies under $T,V,P$. Retained counts policy-draw pairs for fixed questions and policy-start pairs for actions. The extreme bounds assign each missing indicator the value most favorable to one condition. These bounds measure uncertainty from missing choices alone. Balanced gives equal weight to each family or to each RoboTwin action task. Specific and generic use the proposal categories in Table~\ref{tab:census}.',
        'lrrrrrrr',['Study','Main','Retained','Complete','Extreme bounds','Balanced','Specific','Generic'],rows,gap='4.2')
def reference(diag):
    rows=[]
    for kind,label in [('expert','Twin expert'),('icon-twin','Twin cutout'),('icon-dojo','Dojo cutout'),('icon-casa','Casa cutout')]:
        if rows:rows.append(None)
        for k,condition in [('all','All'),('rank_correct','First correct'),('rank_wrong','First wrong')]:
            d=diag['pooled'][kind][k]
            rows.append([label if k=='all' else '',condition,d['n']]+[rate(d[a],d['n']) for a in ('rank','T0','P0','W0','V0','X0')]+
                        [str(d['V0-T0']['V_only'])+'/'+str(d['V0-T0']['baseline_only'])])
    return tab('external-agreement',r'Ordinary recommendation and reference agreement (\%). $N$ counts paired decisions across both policies and all draws. The expert reference uses the original task. The cutout replaces that task and gives a known target. First picks the highest-ranked candidate. $X$ exchanges image labels only. The last column counts decisions correct only with $V$ and only with $T$, respectively. Missing replies count as incorrect.',
        'llrrrrrrrr',['Reference','Subset','$N$','First','$T$','$P$','$W$','$V$','$X$','$V$ only / $T$ only'],rows,gap='4.8')
def completion(diag):
    rows=[]
    labels=[('blocks','Twin blocks'),('ordered','Dojo ordered'),('free','Dojo free'),('rcg','Casa drawer')]
    for k,n in labels:
        if rows:rows.append(None)
        for m,model in [('qwen','Qwen'),('gemma','Gemma')]:
            d=diag[m][k]
            v=d['V0-T0']
            assert v['n']==d['starts']
            rows.append([n if m=='qwen' else '',model,v['n']]+[d[a]['native'] for a in ('T0','P0','W0','V0','X0')]+
                [v['V_only'],v['baseline_only'],tex(d['T0']['calls']/v['n'],1,False) if v['n'] else '---',tex(d['V0']['calls']/v['n'],1,False) if v['n'] else '---'])
    return tab('external-actions',r'Native completion under the ordinary recommendation. Every count uses all retained starts of the stated study. $+$ and $-$ count starts solved only under $V$ and only under $T$, respectively. The last two columns give mean choice requests per start and omit the shared RoboTwin layout query. The drawer rows look up real actions in a common table. They do not count fresh executions.',
         'llrrrrrrrrrr',['Study','Policy','$n$','$T$','$P$','$W$','$V$','$X$','$+$','$-$','Calls $T$','Calls $V$'],rows,gap='4.8')
def changes(diag):
    rows=[]
    for study,label in [('blocks','Twin blocks'),('ordered','Dojo ordered'),('rcg','Casa drawer')]:
        if rows:rows.append(None)
        p=diag['pooled'][study]['V0-T0']['partition']
        for k,name in [('corrected','Gains a correct choice'),('new_error','Loses a correct choice'),('neither_selected','Neither selects'),
                       ('other_ties','Other ties in correctness'),('no_reference','No unique reference')]:
            r=p[k]
            rows.append([label if k=='corrected' else '',name]+[r[i] for i in ('n','both','V_only','baseline_only','neither','net')])
    return tab('external-breakdown',r'First-choice changes from $T$ to $V$ and paired completions for the two policies together. Each entry counts a policy and start. The four central columns partition starts by success. Net is the difference in completions. These groups depend on the two observed choices. They cannot distinguish mediation from other differences in execution.',
            'llrrrrrr',['Study','First choice','$N$','Both','$V$ only','$T$ only','Neither','Net'],rows,gap='4.3')
def produce(ref,tests,aux):
    return dict(contrasts=core(ref,tests),missing=robust(ref),accuracy=reference(aux),tasks=completion(aux),gains=changes(aux))
if __name__=='__main__':
    assert __debug__
    keys=['x3','blocks','dtower','rcg']
    rec={s:load(ROOT/'records'/(s+'.json.gz')) for s in keys}
    ref={s:load(ROOT/'reference'/(s+'.json')) for s in keys}
    tests=all_checks(rec,ref)
    same(tests,load(ROOT/'reference/independent.json'))
    diagnostics=analyze(rec)
    same(diagnostics,load(ROOT/'reference/descriptive.json'))
    for t in produce(ref,tests,diagnostics).values():print(t)
