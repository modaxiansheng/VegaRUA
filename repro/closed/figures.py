"""Make the two earlier four-study plots from audit.json. Usage: python figures.py DEST_DIR"""
from pathlib import Path
import sys,json
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
mpl.rcParams.update({'pdf.fonttype':42,'font.size':8.2,'font.family':'DejaVu Sans','axes.spines.right':False,'axes.spines.top':False,'axes.spines.left':False,'axes.spines.bottom':False,'axes.labelcolor':'#22354a','text.color':'#162639','xtick.color':'#2c4253','ytick.color':'#2c4253','axes.axisbelow':True,'xtick.major.size':0,'ytick.major.size':0})
r=json.loads(Path(__file__).with_name("audit.json").read_text())
out=Path(sys.argv[1])
out.mkdir(exist_ok=True,parents=True)
ink,coral,teal,gray='#192c42','#b74620','#006e71','#dbe1e5'
def save(fig,key):
    fig.savefig(out/(key+'.pdf'),metadata={'CreationDate':None,'ModDate':None})
    plt.close(fig)
fig,axs=plt.subplots(1,3,figsize=(6.74,2.08))
fig.subplots_adjust(left=.065,right=.98,bottom=.165,top=.726,wspace=.22)
for j,(m,ax,t) in enumerate(zip(['qwen','gemma','fresh'],axs,['Qwen3.8  ·  original','Gemma 4  ·  original','Gemma 4  ·  revised'])):
    f=r[m]['primary'];n=f['n']
    ax.set_ylim(0,85);ax.set_xlim(-.63,1.7)
    ax.set_xticks([0,1],['Ordinary','Switched']);ax.set_yticks([0,20,40,60,80]);ax.yaxis.set_major_formatter(PercentFormatter(100,0))
    if j:ax.tick_params(labelleft=False)
    ax.grid(axis='y',color=gray,lw=.65)
    ax.set_title(t,fontsize=9,fontweight='bold',pad=6)
    for c,color,mark in [('text',coral,'o'),('show',teal,'s')]:
        y=[100*f['picks'][c+s]['second']/n for s in ('','_moved')]
        ax.plot([0,1],y,color=color,marker=mark,lw=2,ms=5,mec='white',mew=.65,zorder=4)
        for i,v in enumerate(y):
            delta=(3.6 if c=='show' else -3.6) if j==1 and i==1 else 0
            ax.text(i+(.085 if i else -.085),v+delta,f'{v:.1f}',ha='left' if i else 'right',va='center',fontsize=8.3,color=color,weight='bold',bbox=dict(fc='white',ec='none',pad=.2))
    ax.text(.5,6.5,f"{n} matches",ha='center',fontsize=7.6,color='#45586a')
fig.text(.0,.94,'Picks of the original second object',size=9.3,weight='bold',ha='left',va='center')
for x,label,c,m in [(.574,'Text',coral,'o'),(.745,'Marked images',teal,'s')]:
    fig.add_artist(plt.Line2D([x,x+.035],[.94,.94],transform=fig.transFigure,lw=1.6,color=c))
    fig.add_artist(plt.Line2D([x+.0175],[.94],transform=fig.transFigure,ls='',marker=m,ms=5,color=c))
    fig.text(x+.046,.94,label,va='center',weight='bold',color=c,size=8.6)
save(fig,'switch_prior')
fig,axs=plt.subplots(1,2,figsize=(6.74,2.02),sharey=True)
fig.subplots_adjust(left=.223,right=.992,top=.78,bottom=.18,wspace=.16)
order=['qwen','gemma','fresh','pro']
for c,ax in enumerate(axs):
    ax.set_ylim(-.55,3.7);ax.set_yticks([3,2,1,0],['Qwen  ·  original','Gemma  ·  original','Gemma  ·  revised','Gemma  ·  PRO'])
    ax.set_xlim((-20,72) if c==0 else (-8,29))
    ax.set_xticks([-20,0,20,40,60] if c==0 else [-5,0,5,10,15,20,25])
    ax.grid(axis='x',color=gray,linewidth=.55)
    ax.axvline(0,color='#526678',lw=.9)
    ax.set_title(['Recommendation interaction (pp)','Task success difference (pp)'][c],fontsize=8.9,pad=7,weight='bold')
    for i,k in enumerate(order):
        y=3-i
        if not c and k=='pro':
            ax.text(1.8,y,'No switch in PRO',ha='left',va='center',fontsize=7.5,color='#47586b')
            continue
        d=r[k]['normal']['solved'] if c else r[k]['primary']['text_minus_show']
        v=100*d.get('mean',d.get('diff'))
        lo,hi=[x*100 for x in d['ci95']]
        col=teal if i>1 else ink
        ax.plot([lo,hi],[y,y],color=col,lw=1.45,marker='|',ms=5)
        ax.plot(v,y,marker='s' if i>1 else 'o',color=col,ms=5.2)
        value=100*(d['a']-d['b'])/d['n'] if c else v
        ax.text(hi+(1 if not c else .5),y,f'{value:+.1f}',va='center',ha='left',fontsize=7.9,color=col,weight='bold')
save(fig,'intervals')
