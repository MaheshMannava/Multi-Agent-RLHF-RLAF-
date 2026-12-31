"""Render optimizer diagnostics and paired outcomes from aggregate JSON only."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def draw(data, destination):
    seeds = data["seeds"]
    policies = ["Frozen"] + [f"Seed {s}" for s in seeds]
    train = data["training"]
    ev = data["evaluation"]
    colors = ["#536679", "#007768", "#265da9", "#ae5018"]
    ink = "#162e46"
    fig, ax = plt.subplots(2,2, figsize=(13,8))
    fig.subplots_adjust(left=.09,right=.95,bottom=.14,top=.79,wspace=.29,hspace=.56)
    fig.text(.06,.92,"Does execution-reward PPO transfer to new issues?",size=22,weight="bold",color=ink)
    count = len(data["evaluation_ids"])
    fig.text(.06,.86,f"Qwen Coder 1.5B    /    {sum(map(len,data['train']))} training issues    /    "
             f"{count} separate development issues    /    {data['samples']} attempts per issue and policy",
             size=12,color="#45576b")
    for axis, series, key, title in [
            (ax[0,0],"batches","mean_reward","Mean training reward by batch"),
            (ax[0,1],"history","kl","KL from the frozen coder by update (nats/token)")]:
        for seed,c in zip(seeds,colors[1:],strict=True):
            y = [row[key] for row in train[str(seed)][series]]
            axis.plot(range(1,len(y)+1),y,label=f"Seed {seed}",color=c,lw=2,
                      marker="o" if series=="batches" else None,ms=4)
        axis.set_title(title,loc="left",color=ink,pad=10,weight="bold")
        axis.set_xticks(range(1,len(y)+1,1 if series=="batches" else 3))
        axis.grid(axis="y",alpha=.18)
    ax[0,0].legend(frameon=False,ncol=3,fontsize=9,loc="lower center",bbox_to_anchor=(.5,-.33))
    for axis,key,title,limit in [(ax[1,0],"valid","Valid evaluation edits",count*data["samples"]),
                                  (ax[1,1],"solved","Issues with at least one passing edit",count)]:
        vals = [ev[str(k)][key] for k in [0,*seeds]]
        pos = np.arange(len(vals))
        axis.barh(pos,vals,color=colors,height=.52)
        axis.set_yticks(pos,policies)
        axis.invert_yaxis()
        axis.set_xlim(0,limit*1.22)
        axis.set_xticks([])
        for y,v in enumerate(vals):
            axis.text(v+.025*limit,y,f"{v}/{limit}",va="center",color=ink,weight="bold")
        axis.set_title(title,loc="left",color=ink,weight="bold",pad=10)
    for axis in ax.flat:
        axis.spines[:].set_visible(False)
        axis.tick_params(length=0,pad=6,labelcolor="#46596d")
    fig.text(.06,.045,"Batches contain different issues. All four policies share evaluation prompts. Passing covers selected tests only.",
             size=11,color="#46596d")
    fig.savefig(destination,dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("summary",type=Path)
    cli.add_argument("destination",type=Path)
    args=cli.parse_args()
    draw(json.loads(args.summary.read_text()),args.destination)
