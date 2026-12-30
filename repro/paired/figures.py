"""Rebuild the three main quantitative figures from the accepted episode aggregates."""
import argparse
import json
from pathlib import Path
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.colors import to_rgb

here = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("out", type=Path)
ap.add_argument("--root", type=Path, default=here.parent)
args = ap.parse_args()
args.out.mkdir(parents=True, exist_ok=True)
audit = json.loads((args.root / "closed/audit.json").read_bytes())
paired = json.loads((here / "paired.json").read_bytes())
tasks = json.loads((here / "tasks.json").read_bytes())
mpl.rcParams.update({"pdf.fonttype": 42, "font.family": "DejaVu Sans", "font.size": 8.0,
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.bottom": False,
    "axes.spines.left": False, "text.color": "#192c42", "ytick.color": "#45586A",
    "xtick.color": "#45586A", "axes.axisbelow": True, "xtick.major.size": 0,
    "ytick.major.size": 0, "axes.unicode_minus": True})
ink, grey, grid, teal, rust = "#192c42", "#45586a", "#dbe1e5", "#006e71", "#b74620"


def save(fig, f):
    fig.savefig(args.out / (f + ".pdf"), metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def line(fig, p, q, y, color, lw, mark=None):
    fig.add_artist(plt.Line2D([p, q], [y, y], transform=fig.transFigure, lw=lw, color=color))
    if mark:
        fig.add_artist(plt.Line2D([(p+q)/2], [y], transform=fig.transFigure, marker=mark,
                      ms=4.5, color=color, ls=""))


def slope():
    f, axes = plt.subplots(1, 4, figsize=(6.74, 2.24))
    f.subplots_adjust(left=.059, right=.994, bottom=.256, top=.67, wspace=.13)
    f.text(.002, .938, "Picks of the original second object", size=9.0, weight="bold", va="center")
    for x, lab, c, mark in [(.586,"Text",rust,"o"),(.74,"Marked images",teal,"s")]:
        line(f, x, x+.036, .938, c, 1.6, mark)
        f.text(x+.047, .938, lab, color=c, weight="bold", size=8.1, va="center")
    for left, right, title in [(.047, .512, "Distributed starts  ·  original interface"),
                               (.536, .998, "Same 170 starts  ·  Gemma 4")]:
        f.text((left+right)/2, .807, title, ha="center", size=8.2, weight="bold", color=ink)
        line(f, left, right, .78, grid, .8)
    panels = []
    for k, lab in (("qwen","Qwen3.8"), ("gemma","Gemma 4")):
        r = audit[k]["primary"]
        panels.append((f"{lab}  ({r['n']})", r["n"], {c: u.get("second",0) for c,u in r["picks"].items()}))
    for k, lab in (("original","Original"), ("revised","Revised")):
        r = paired["mechanism"][k]
        panels.append((lab, r["n"], r["selected"]))
    for j,(ax,(title,n,select)) in enumerate(zip(axes,panels)):
        ax.set_title(title, pad=3.4, size=8.5, weight="bold")
        ax.set(xlim=(-.86, 1.86), ylim=(0, 84))
        ax.set_xticks([0,1], ["Base","Switch"])
        ax.set_yticks(range(0,81,20), [str(i)+"%" for i in range(0,81,20)])
        ax.tick_params(axis="both", pad=2.0, labelsize=7.4)
        if j:
            ax.tick_params(labelleft=False)
        ax.grid(axis="y", color=grid, lw=.65)
        for c,color,marker in [("text",rust,"o"), ("show",teal,"s")]:
            other = "show" if c=="text" else "text"
            vs = [100*select[c+s]/n for s in ("","_moved")]
            ax.plot([0,1],vs,color=color,marker=marker,lw=1.7,ms=4.9,mec="white",mew=.6,zorder=3)
            for i,y in enumerate(vs):
                diff = y - 100*select[other+("_moved" if i else "")]/n
                off = max(0, (13.3-abs(diff))/2)*(1 if diff>0 else -1)
                ax.text(i+(.115 if i else -.115),y+off,f"{y:.1f}",size=7.1,weight="bold",va="center",
                        ha="left" if i else "right",color=color,bbox=dict(fc="white",ec="none",pad=.14))
        b = 100*(select["text_moved"]-select["text"]-select["show_moved"]+select["show"])/n
        ax.text(.5,7.8,f"$B$ = {b:.1f} pp",va="center",ha="center",size=7.5,color=grey)
    study = json.loads((here / "conditions.json").read_bytes())["Gemma_revised_minus_original"]
    change = study["matched"]["difference"]
    all_rows = study["all_starts_event"]["difference"]
    line(f, .012, .99, .114, grid, .75)
    f.text(.015, .036, "Gemma 4   ·   Suggestive", weight="bold", size=7.2, color=ink)
    f.text(.245, .036, fr"Matched $\Delta B$  {100*change['mean']:.2f} pp  ($p={change['p']:.3f}$)",
           size=7.2, color=ink)
    f.text(.620, .036, fr"All {all_rows['starts']} starts  {100*all_rows['mean']:.2f} pp  ($p={all_rows['p']:.3f}$)",
           size=7.2, color=grey)
    save(f,"switch")


def utility():
    f = plt.figure(figsize=(6.74,2.05))
    f.text(.006,.932,"a   Success over 960 starts",size=8.9,weight="bold")
    f.text(.416,.932,"b   Change in the image gain by task",size=8.9,weight="bold")
    ax = f.add_axes([.062,.218,.304,.583])
    ax.set(xlim=(-.55,1.77),ylim=(35.65,54.4))
    ax.set_xticks([0,1], ["Text","Show"])
    ax.set_yticks([36,40,44,48,52], [str(i)+"%" for i in (36,40,44,48,52)])
    ax.tick_params(axis="both", labelsize=7.6, pad=2.1)
    ax.grid(axis="y",color=grid, lw=.63)
    for version,mark,col in [("original","o",ink),("revised","s",teal)]:
        rec = paired["success"][version]
        yy = [100*rec[key]/rec["n"] for key in ("right","left")]
        ax.plot([0,1],yy,color=col,marker=mark,ms=5.7,mew=.6,mec="white",lw=1.9,zorder=3)
        for i,y in enumerate(yy):
            ax.text(i+(.107 if i else -.09),y,f"{y:.1f}",size=7.6,ha="left" if i else "right",
                    va="center",color=col,weight="bold",bbox=dict(fc="white",ec="none",pad=.1))
    for x,label,c,mark in [(.022,"Original",ink,"o"),(.194,"Revised",teal,"s")]:
        line(f,x,x+.035,.047,c,1.6,mark)
        f.text(x+.048,.047,label,color=c,va="center",size=7.6,weight="bold")
    h = f.add_axes([.412,.178,.584,.664])
    h.set(xlim=(-2.43,10.03),ylim=(-.01,4.77))
    h.axis("off")
    suites=[("Spatial","libero_spatial"),("Object","libero_object"),("Goal","libero_goal"),("Long","libero_10")]
    for j in range(10):
        h.text(j+.49,4.40,str(j),ha="center",va="center",size=7.4,color=grey)
    for i,(label,suite) in enumerate(suites):
        h.text(-.18,3.5-i,label,ha="right",va="center",size=7.7)
        for j in range(10):
            v=tasks[f"{suite}/{j}"]["net_completion"]
            strength=min(1,abs(v)/24)**.68
            rgb=to_rgb(teal if v>0 else rust)
            base=to_rgb("#F1F4F6")
            fill=tuple(b+(c-b)*strength for b,c in zip(base,rgb))
            h.add_patch(Rectangle((j+.023,3-i+.028),.954,.944,facecolor=fill,edgecolor="none"))
            h.text(j+.50,3.5-i,f"{v:+d}".replace("-","−") if v else "0",size=7.1,
                   ha="center",va="center",color="white" if strength>=.65 else ink,weight="bold" if abs(v)>=6 else "normal")
    f.text(.42,.048,"Net successes per 24 starts",size=7.3,va="center",color=grey)
    f.text(.742,.048,"Larger",size=7.5,va="center",weight="bold",color=teal)
    f.text(.867,.048,"Smaller",size=7.5,va="center",weight="bold",color=rust)
    save(f,"matched_gain")


def paired_wins():
    """Show the discordant pairs behind each net contribution, on a common count scale."""
    data = json.loads((here/"conditions.json").read_bytes())["ambiguity"]
    fig = plt.figure(figsize=(6.74, 1.26))
    fig.text(.001, .925, "Which condition alone completed the task?", weight="bold",
             size=8.7, va="center", color=ink)
    for x, color, name in ((.61, rust, "Text only"), (.77, teal, "Images only")):
        fig.add_artist(Rectangle((x,.89), .022, .065, transform=fig.transFigure, fc=color, ec="none"))
        fig.text(x+.03, .925, name, va="center", size=7.7, color=color, weight="bold")
    labels = (("old","Gemma original"), ("new","Gemma revised"), ("qwen","Qwen revised"))
    for group, x, title in (("neither",.205,"Neither run reports ambiguity"),
                            ("either",.617,"At least one run reports ambiguity")):
        width = .378
        fig.text(x+width/2, .705, title, size=7.85, color=ink, weight="bold", ha="center", va="center")
        line(fig,x,x+width,.62,grid,.8)
        origin = x + .158
        unit = .00119
        fig.add_artist(plt.Line2D([origin, origin], [.018,.586], transform=fig.transFigure, lw=.65, color=grey))
        for (version, label), y in zip(labels, (.50,.305,.11)):
            row = data[version][group]
            if group == "neither":
                fig.text(.001,y,label,va="center",color=ink,weight="bold",size=7.65)
            fig.text(x+.004,y,f"n={row['n']}", size=7.15, va="center", color=grey)
            for direction, field, color in ((-1,"text_only",rust), (1,"show_only",teal)):
                count=row[field]
                span=unit*count
                end=origin + direction*span
                fig.add_artist(Rectangle((min(origin,end),y-.052),span,.104,transform=fig.transFigure,
                                          fc=color,ec="none"))
                fig.text(end+direction*.009,y,str(count),color=color,weight="bold",
                         ha="right" if direction==-1 else "left", va="center",size=7.6)
    save(fig,"paired_wins")


slope()
utility()
paired_wins()
