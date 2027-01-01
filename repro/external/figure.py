"""Figure of pooled paired contrasts. Read the published records, verify all anchors, then draw."""
from pathlib import Path
import argparse,sys,json,hashlib,math
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from independent import load,all_checks
from replay import same

# Each entry refers to a prespecified endpoint. No selection on effect size.
ROWS=(('twin','dojo','casa'),('blocks','dtower','rcg'))
LABELS=(('RoboTwin 2.0','RoboDojo','RoboCasa365'),('Twin · blocks','Dojo · ordered','Casa · drawer'))
HEAD=(('Text switch, A','Switch gap, B','Repeat gap'),('Switch gap, B','Target vs. warning','Success vs. text'))
KEYS=(('A','B','P-gap'),('B','C','U'))
ink,teal,rust,grey,grid='#192c42','#006e71','#b74620','#45586a','#d3dde2'

def cells(data):
    for i,rows in enumerate(ROWS):
        for j,tag in enumerate(KEYS[i]):
            keys=[s+'/'+tag for s in rows]
            for key in keys:
                assert key in data
                r=data[key]
                assert r['n']>=0 and 0<=r['holm']<=1
                assert r['passed']==bool(r['delta'] is not None and r['delta']>0 and r['holm']<.05)
                if not r['n']:assert r['delta'] is None and r['ci'] is None
                else:assert len(r['ci'])==2 and r['ci'][0]<=r['ci'][1]
            yield i,j,keys

def ticks(data,keys):
    extent=[0.]
    for key in keys:
        r=data[key]
        if r['n']:extent.extend(100*x for x in [r['delta'],*r['ci']])
    lo,hi=min(extent),max(extent)
    step=next(z for z in [1,2,5,10,15,20,25,30,40,50,60,75,100,125,150,200] if math.ceil(hi/z)-math.floor(lo/z)<=4)
    a,b=math.floor(lo/step)*step,math.ceil(hi/step)*step
    if a==b:a,b=-1,1
    t=np.arange(a,b+step/2,step)
    return (a-(b-a)*.09,b+(b-a)*.09),t

def label(x):
    if x is None:return 'n/a'
    return ('{:+.1f}'.format(x*100) if abs(x)>.0005 else '0.0').replace('-','−')

def plot(data,dirpath):
    mpl.rcParams.update({'pdf.fonttype':42,'font.family':'DejaVu Sans','font.size':7.5,
        'axes.spines.top':False,'axes.spines.bottom':False,'axes.spines.left':False,
        'axes.spines.right':False,'xtick.major.size':0,'ytick.major.size':0,
        'xtick.color':grey,'text.color':ink,'axes.unicode_minus':True})
    fig=plt.figure(figsize=(6.75,2.35))
    info=[]
    heading=[]
    def text(x,y,t,size=7.5,bold=False,c=ink,align='left'):
        a=fig.text(x,y,t,size=size,weight='bold' if bold else 'normal',ha=align,va='center',color=c)
        heading.append(a)
    for i,j,keys in cells(data):
        origin=.594-.499*i
        height=.276
        left=.193+j*.269
        width=.185
        section=origin+height+.061
        if j==0:
            text(.003,section,('a   Fixed choices','b   Actions')[i],8,True)
        text(left+.126,section,HEAD[i][j],7.5,True,align='center')
        ax=fig.add_axes([left,origin,width,height])
        ax.set_ylim(-.5,2.5)
        ax.set_yticks([])
        compare=[s+'/B' for t in ROWS for s in t] if KEYS[i][j]=='B' else keys
        limits,marks=ticks(data,compare)
        ax.set_xticks(marks)
        ax.set_xlim(*limits)
        ax.tick_params(labelsize=6.9,pad=2.3)
        for tick in ax.get_xticklabels():tick.set_fontweight('bold')
        for x in marks:
            ax.axvline(x,color='#667c8b' if x==0 else grid,ls='-' if x==0 else (0,(2.5,2.5)),
                       lw=.82 if x==0 else .5,zorder=1)
        for t,key in enumerate(keys):
            r=data[key];y=2-t
            mid=origin+height*(y+.5)/3
            col=teal if r['passed'] else ink
            if not j:text(.003,mid,LABELS[i][t],7.45)
            if r['n']:
                value=100*r['delta']
                lo,hi=(100*x for x in r['ci'])
                ax.plot([lo,hi],[y,y],c=col,lw=1.25,solid_capstyle='round',zorder=2)
                ax.scatter([value],[y],s=20,marker='o' if r['passed'] else 's',
                           facecolors=col if r['passed'] else 'white',edgecolors=col,linewidths=1,zorder=3)
                assert limits[0]<=min(value,lo) and max(value,hi)<=limits[1]
            text(left+.252,mid,label(r['delta']),7.35,r['passed'],col,'right')
            info.append(dict(panel=i,column=j,row=t,endpoint=key,n=r['n'],estimate=r['delta'],
                             bounds=r['ci'],annotation=label(r['delta']),passed=r['passed']))
    fig.add_artist(plt.Line2D([0,1],[.505,.505],transform=fig.transFigure,lw=.55,c=grid))
    fig.canvas.draw()
    renderer=fig.canvas.get_renderer()
    boxes=[q.get_window_extent(renderer) for q in heading]
    for a,p in enumerate(boxes):
        assert p.xmin>=-.5 and p.ymin>=0 and p.xmax<=fig.bbox.width+.3 and p.ymax<=fig.bbox.height
        assert not any(p.overlaps(other) for other in boxes[a+1:])
    dirpath.mkdir(exist_ok=True,parents=True)
    fig.savefig(dirpath/'external.pdf',metadata={'CreationDate':None,'ModDate':None})
    plt.close(fig)
    (dirpath/'external.json').write_text(json.dumps(info,indent=2,sort_keys=True)+'\n')

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('folder',type=Path)
    opt=ap.parse_args()
    names=('x3','blocks','dtower','rcg')
    inputs={s:load(ROOT/'records'/(s+'.json.gz')) for s in names}
    reports={s:load(ROOT/'reference'/(s+'.json')) for s in names}
    data=all_checks(inputs,reports)
    same(data,load(ROOT/'reference/independent.json'))
    plot(data,opt.folder)
if __name__=='__main__':
    assert __debug__
    main()
