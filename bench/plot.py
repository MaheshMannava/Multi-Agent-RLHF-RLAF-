"""Generate the study figures from the public CSV and summary."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

INK, MUTED, TEAL, BLUE = "#102f46","#476075","#027965","#236ba2"
LABELS = dict(uniform="Uniform random", frozen="Frozen", supervised="Supervised",
              reward_model="Reward model", human="Human PPO", ai="AI PPO", combined="Combined PPO")


def figures(out):
    d = json.loads((out/"summary.json").read_text())
    with (out/"issues.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    plt.rcParams.update({"font.family":"DejaVu Sans","text.color":INK,"font.size":11})
    fig = plt.figure(figsize=(12,9))
    fig.text(.05,.93,"Which issues did each workflow fix?",weight="bold",size=21)
    fig.text(.05,.879,"SWE-bench Lite development issues   /   Three samples per workflow   /   Targeted regression checks",color=MUTED)
    ax = fig.add_axes([.05,.133,.9,.695])
    ax.set(xlim=(0,12),ylim=(-.6,len(rows)+.75))
    ax.axis("off")
    for x,title in [(0,"Issue"),(3.8,"Single request"),(6.8,"Four roles"),(9.8,"Passing / distinct")]:
        ax.text(x,len(rows)+.15,title,weight="bold",va="center")
    for j,row in enumerate(rows):
        y = len(rows)-1-j
        valid = int(row["usable"])
        if j%2==0:
            ax.add_patch(Rectangle((0,y-.48),12,.96,color="#f2f6f8"))
        repo,n = row["issue"].rsplit("-",1)
        name = repo.split("__")[-1].replace("pvlib-python","pvlib")
        ax.text(.08,y,f"{name}  #{n}",va="center")
        for x,key,c in [(3.8,"single",BLUE),(6.8,"multi",TEAL)]:
            if valid:
                hits = int(row[key+"_pass"])
                for i in range(3):
                    ax.add_patch(Rectangle((x+.43*i,y-.24),.37,.48,fc=c if i<hits else "#d8e1e8"))
                ax.text(x+1.42,y,f"{hits}/3",va="center",weight="bold",color=c)
            else:
                ax.text(x,y,"Excluded",va="center",color=MUTED)
        ax.text(10.35,y,f"{row['distinct_pass']} / {row['distinct']}" if valid else "—",va="center")
    fig.text(.05,.071,"Each colored block represents one passing attempt. The final column counts identical diffs only once per issue.",color=MUTED)
    fig.text(.05,.035,"The model received a manually selected code excerpt. Results cover the selected tests only.",color=MUTED)
    fig.savefig(out/"repairs.png",dpi=155)
    plt.close(fig)
    fig,axes = plt.subplots(1,2,figsize=(13,6),sharey=True)
    fig.subplots_adjust(left=.18,right=.94,wspace=.22,bottom=.26,top=.7)
    fig.text(.055,.9,"Can the reviewer select a passing patch?",size=21,weight="bold")
    fig.text(.055,.82,"One vote per issue after averaging seeds   /   Shared candidate pool   /   Issue text and diffs only",color=MUTED)
    same = d["eligible"]["n"] == d["mixed"]["n"] > 0
    for ax,key,title in zip(axes,["eligible","mixed"],["At least one pass","Both passes and failures"]):
        if same and key == "mixed":
            subset = [r for r in rows if int(r["mixed"])]
            ax.set_title("Selection rate by issue",size=13,weight="bold",pad=15,color=INK)
            ax.set_xlim(0,len(subset))
            ax.set_xticks([j+.5 for j in range(len(subset))],
                          [r["issue"].split("__")[0] + " #" + r["issue"].rsplit("-",1)[1]
                           for r in subset],fontsize=9)
            ax.spines[:].set_visible(False)
            ax.tick_params(length=0,pad=8,labelcolor=INK)
            for j,r in enumerate(subset):
                for i,k in enumerate(LABELS):
                    rate = float(r[k])
                    ax.add_patch(Rectangle((j+.01,i-.47),.98,.94,fc=TEAL,alpha=.06+.9*rate))
                    ax.text(j+.5,i,f"{100*rate:.1f}%",ha="center",va="center",
                            color="white" if rate>.6 else INK)
            continue
        section=d[key]
        ax.set_title(f"{title}  ·  n = {section['n']}",size=13,weight="bold",pad=15,color=INK)
        ax.set_xlim(0,118)
        ax.set_xticks([0,25,50,75,100],["0","25","50","75","100%"])
        ax.set_yticks(range(len(LABELS)),list(LABELS.values()))
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,pad=8,labelcolor=INK)
        if not section["n"]:
            ax.text(.5,.5,"No eligible cases",transform=ax.transAxes,ha="center")
            continue
        for i,k in enumerate(LABELS):
            pct=section[k]*100
            ax.barh(i,pct,height=.57,color=MUTED if i<2 else BLUE if i<4 else TEAL)
            ax.text(pct+1.8,i,f"{pct:.1f}%",va="center",weight="bold")
    axes[0].invert_yaxis()
    fig.text(.055,.116,"All eligible issues had both passing and failing options. Each issue contributes equally to the mean." if same else "Left includes issues with only passing options. Right excludes those cases. Both require at least two distinct patches.",color=MUTED)
    fig.text(.055,.065,"Uniform random is the mean fraction of passing options per issue. Small development samples limit comparisons.",color=MUTED)
    fig.savefig(out/"selection.png",dpi=155)
    plt.close(fig)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("out",type=Path)
    figures(cli.parse_args().out)
