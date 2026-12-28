"""Plot the public, aggregate tables from training.repair_report."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np

INK, GREY = "#152f45", "#526879"
LABELS = {"frozen":"Frozen", "test":"Test PPO", "human":"Human proxy PPO",
          "ai":"AI PPO", "combined":"Combined PPO"}
COLORS = ["#2266ad","#ae4d14","#7851a9","#097768"]
MODES = {"coder":"Coder alone","team":"Four roles"}
PALETTE = ["#2366a4","#078373"]


def setup(fig,title,subtitle):
    fig.text(.045,.923,title,fontsize=21,weight="bold")
    fig.text(.045,.864,subtitle,fontsize=12,color=GREY)


def finish(fig, out, note):
    fig.text(.045,.046,note,color=GREY,fontsize=10)
    fig.savefig(out,dpi=160,facecolor="white")
    plt.close(fig)


def figures(out):
    results = json.loads((out/"summary.json").read_text())["results"]
    def load(name):
        with (out/(name+".csv")).open() as f:
            return list(csv.DictReader(f))
    training, val = load("training"), load("validation")
    plt.rcParams.update({"font.family":"DejaVu Sans","text.color":INK,"font.size":11,
                         "axes.titlecolor":INK,"axes.titleweight":"bold","axes.labelcolor":GREY,
                         "xtick.color":GREY,"ytick.color":INK,"axes.spines.top":False,
                         "axes.spines.left":False,"axes.spines.bottom":False,"axes.spines.right":False})
    fig, axes = plt.subplots(2,2,figsize=(13.5,9))
    fig.subplots_adjust(top=.72,left=.09,right=.965,bottom=.15,hspace=.62,wspace=.23)
    setup(fig,"How did the coder change during PPO?",
          "12 development issues   /   Four batches of nine edits   /   Three optimizer steps per batch   /   One seed")
    for ax,(field,title) in zip(axes.flat,[("reward","Mean rollout reward"),("policy_loss","Clipped policy loss"),
                                           ("kl","KL from frozen coder (nats per token)"),
                                           ("clip_fraction","Tokens outside ratio bounds")]):
        ax.set_title(title,loc="left",pad=11)
        ax.grid(axis="y",color="#dfe6ec")
        ax.set_axisbelow(True)
        ax.tick_params(length=0,pad=7)
        by_batch = field=="reward"
        ax.set_xticks(range(1,5 if by_batch else 13))
        ax.set_xlabel("Rollout batch" if by_batch else "Optimizer step",labelpad=7)
        if not by_batch:
            for i in [3.5,6.5,9.5]:
                ax.axvline(i,color="#c7d4da",ls="--",lw=1)
        if field=="clip_fraction":
            ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=1))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
        for arm,color,marker in zip(list(LABELS)[1:],COLORS,"os^D"):
            data = [float(r[field]) for r in training if r["arm"]==arm]
            if by_batch:
                data = data[::3]
            ax.plot(range(1,len(data)+1),data,label=LABELS[arm],color=color,linewidth=1.8,
                    marker=marker,markersize=5,markeredgecolor="white",markeredgewidth=.5)
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc="upper left",ncol=4,
               bbox_to_anchor=(.036,.83),frameon=False)
    finish(fig,out/"training.png","Batches contain different issues. Reward definitions vary across policies. Loss, KL and clipping are measured before each step.")

    fig,axes = plt.subplots(1,2,figsize=(14,6.2),sharey=True,gridspec_kw={"width_ratios":[1.6,1]})
    fig.subplots_adjust(top=.665,left=.17,right=.965,bottom=.19,wspace=.13)
    setup(fig,"Which training edits supplied feedback?",
          "36 sampled edits per policy   /   Comparisons require two different valid edits for the same issue")
    arms = list(LABELS)[1:]
    data = [results[arm]["training"] for arm in arms]
    y = np.arange(len(arms))
    left = np.zeros(len(arms))
    for key, color, text in [("compared","#087d70","Compared"),("alone","#9ec1dd","Valid without alternative"),
                             ("invalid","#dce3e8","Invalid")]:
        counts = [dict(compared=r["compared"],alone=r["valid"]-r["compared"],
                       invalid=r["attempts"]-r["valid"])[key] for r in data]
        axes[0].barh(y,counts,.53,left=left,label=text,color=color)
        for i,v in enumerate(counts):
            if v:
                axes[0].text(left[i]+v/2,i,str(v),ha="center",va="center",weight="bold",
                             color="white" if key=="compared" else INK)
        left += counts
    axes[0].set_yticks(y,[LABELS[arm] for arm in arms])
    axes[0].set_title("Eligibility for a preference score",loc="left",pad=12)
    axes[0].set_xlim(0,36)
    axes[0].set_xticks(range(0,37,6))
    axes[0].invert_yaxis()
    axes[0].tick_params(length=0,pad=9)
    fig.legend(*axes[0].get_legend_handles_labels(),loc="upper left",ncol=3,
               bbox_to_anchor=(.036,.82),frameon=False)
    axes[1].set_title("Observed test outcomes",loc="left",pad=12)
    axes[1].set_xlim(0,3)
    axes[1].set_xticks([.5,1.5,2.5],["Passed","Failed","Invalid"])
    axes[1].tick_params(length=0,pad=9)
    for i,r in enumerate(data):
        for j,n in enumerate([r["passed"],r["valid"]-r["passed"],r["attempts"]-r["valid"]]):
            axes[1].add_patch(plt.Rectangle((j+.01,i-.37),.98,.74,fc="#f0f4f8"))
            axes[1].text(j+.5,i,str(n),ha="center",va="center",weight="bold")
    finish(fig,out/"feedback.png","A failed edit reached the test runner. Invalid edits receive −1. A valid edit without an alternative gets zero from the preference judges.")

    fig,axes = plt.subplots(1,3,figsize=(14,6.6),sharey=True)
    fig.subplots_adjust(top=.69,left=.17,right=.969,bottom=.165,wspace=.17)
    setup(fig,"Did PPO improve repository repairs?",
          "Five reserved development issues   /   Three edits per issue and workflow   /   Manually localized source blocks")
    y = np.arange(len(LABELS))
    for ax,(field,title,limit) in zip(axes,[("valid","Valid edits",15),("passed","Passing edits",15),
                                           ("solved","Issues with a pass",5)]):
        ax.set_title(title,loc="left",pad=12)
        ax.set_xlim(0,limit*1.23)
        ax.set_xticks(np.arange(0,limit+1,limit//5))
        ax.tick_params(length=0,pad=8)
        ax.set_axisbelow(True)
        ax.grid(axis="x",color="#e2e9ee")
        ax.set_yticks(y,list(LABELS.values()))
        for j,mode in enumerate(MODES):
            vals = [results[k][mode][field] for k in LABELS]
            pos = y+(j-.5)*.34
            ax.barh(pos,vals,.28,color=PALETTE[j],label=MODES[mode])
            for row,v in zip(pos,vals):
                ax.text(v+.03*limit,row,f"{v}/{limit}",va="center",size=10,weight="bold")
    axes[0].invert_yaxis()
    fig.legend(*axes[0].get_legend_handles_labels(),loc="upper left",ncol=2,
               bbox_to_anchor=(.036,.832),frameon=False)
    finish(fig,out/"outcomes.png","All attempts count, including invalid edits. A pass requires fixing the targeted failures and preserving previously passing tests in the selected files.")

    fig,axes = plt.subplots(1,2,figsize=(14,6.5),sharey=True)
    fig.subplots_adjust(top=.72,left=.17,right=.96,bottom=.21,wspace=.08)
    setup(fig,"Where did the passing edits come from?",
          "Numbers show passing attempts out of three. A dash means none of the three edits passed the format and syntax checks.")
    ids = list(dict.fromkeys(r["issue"] for r in val))
    for ax,mode in zip(axes,MODES):
        ax.set_title(MODES[mode],pad=14)
        ax.set(xlim=(0,5),ylim=(5,0))
        ax.set_xticks(np.arange(5)+.5,[u.split("__")[0].replace("marshmallow-code","Marshmallow").replace("pylint-dev","Astroid")+"\n#"+u.split("-")[-1] for u in ids],fontsize=10)
        ax.set_yticks(np.arange(5)+.5,list(LABELS.values()))
        ax.tick_params(length=0,pad=9)
        for r in val:
            if r["workflow"]!=mode:
                continue
            i,j = list(LABELS).index(r["arm"]),ids.index(r["issue"])
            count=int(r["passed"])
            color=["#eef2f6","#a6dfd3","#298b7a","#075b51"][count]
            ax.add_patch(plt.Rectangle((j,i),.985,.975,fc=color))
            ax.text(j+.49,i+.49,str(count) if int(r["valid"]) else "—",
                    ha="center",va="center",weight="bold",color="white" if count>1 else INK)
    finish(fig,out/"issues.png","Same evaluation prompts within each workflow. All issues appeared in an earlier study and were excluded from these PPO updates.")


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("out",type=Path)
    figures(cli.parse_args().out)
