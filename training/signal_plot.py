"""Render issue-level frozen pilot counts using the public aggregate only."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def plot(report, output):
    items = sorted(report["issues"].items(), key=lambda x: (-x[1]["mixed_pairs"], -x[1]["pairs"], x[0]))
    labels = [u.split("__")[1].rsplit("-",1)[0].replace("pvlib-python","pvlib").title()+
              "  #"+u.split("-")[-1] for u,_ in items]
    y = np.arange(len(items))
    fig, axes = plt.subplots(1,2, figsize=(12,7))
    fig.subplots_adjust(left=.21, right=.96, top=.77, bottom=.14, wspace=.22)
    ink = "#172e47"
    fig.text(.04,.91,"Which training issues offered a passing and a failing patch?",
             fontsize=20, weight="bold", color=ink)
    fig.text(.04,.85,"Frozen Qwen Coder 1.5B   /   8 attempts per issue   /   7 of 109 pairs differed on the targeted tests",
             fontsize=12,color="#40586b")
    for ax, total, subset, title, color in [
            (axes[0],"distinct","distinct_passes","Distinct edits  /  passing","#007466"),
            (axes[1],"pairs","mixed_pairs","Pairs  /  pass–fail","#215d9c")]:
        full = np.array([row[total] for _,row in items])
        part = np.array([row[subset] for _,row in items])
        ax.barh(y, full, color="#dbe4eb",height=.64)
        ax.barh(y, part, color=color,height=.64)
        for i,(n,k) in enumerate(zip(full,part)):
            ax.text(n+max(full)*.025,i,f"{n}  /  {k}",va="center",fontsize=10,
                    color=color if k else ink,weight="bold" if k else "normal")
        ax.set_title(title,loc="left",color=color,weight="bold",pad=12)
        ax.set_yticks(y,labels if ax is axes[0] else [""]*len(y))
        ax.set_xlim(0,max(full)*1.24)
        ax.set_ylim(len(y)-.5,-.5)
        ax.set_xticks([])
        ax.tick_params(length=0,pad=10,labelcolor=ink)
        ax.spines[:].set_visible(False)
    fig.text(.04,.055,"Colored segments show passing edits or pass–fail pairs. Pairs can share a patch. Both passing edits contained repeated code.",
             fontsize=10.5,color="#40586b")
    fig.savefig(output,dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("summary",type=Path)
    cli.add_argument("output",type=Path)
    args = cli.parse_args()
    plot(json.loads(args.summary.read_text()),args.output)
