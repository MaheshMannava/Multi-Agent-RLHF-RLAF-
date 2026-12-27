"""Publish aggregate results and verify operator predictions independently."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def check(data):
    actual = [row[-1] for row in data["evaluation"]]
    if len(actual) != 24 or any(actual.count(k) != 4 for k in range(6)):
        raise ValueError("Unbalanced operator sample")
    result = {k:data[k] for k in ("model","revision","gpu","seconds","seed","train","trainable","actions","history")}
    result["columns"] = ["batch_reward", "kl", "loss"]
    for phase in ("before","after"):
        result[phase] = {}
        for mode, group in zip(("alone","team"),data[phase],strict=True):
            choices = group["choices"]
            hits = [a==b for a,b in zip(choices,actual,strict=True)]
            if hits != group["correct"]:
                raise ValueError("Inconsistent saved test results")
            matrix = np.zeros((6,6),dtype=int)
            for expected, choice in zip(actual,choices):
                matrix[expected,choice] += 1
            result[phase][mode] = {"correct":sum(hits), "total":len(hits), "confusion":matrix.tolist()}
    return result


def figure(data, coder, dest):
    ink, muted, teal, blue = "#142f46", "#455f71", "#007968", "#266ba5"
    fig, axes = plt.subplots(1,2,figsize=(13,6))
    fig.subplots_adjust(left=.18,right=.97,top=.74,bottom=.25,wspace=.52)
    fig.text(.045,.89,"Reviewer preferences and controlled code repair",size=22,weight="bold",color=ink)
    fig.text(.045,.815,"Separate experiments   /   Human agreement uses five seeds. Operator accuracy uses one seed.",size=12,color=muted)
    a,b=axes
    vals=[data["baseline"],data["supervised"]["accuracy"],*[data["conditions"][key]["accuracy"] for key in ("human","ai","combined")]]
    a.barh(range(5),np.array(vals)*100,color=[muted,blue,teal,teal,teal],height=.57)
    a.set_yticks(range(5),["Frozen","Supervised","PPO · human","PPO · AI","PPO · combined"])
    a.invert_yaxis()
    a.set_xlim(0,105)
    for i,v in enumerate(vals):
        a.text(100*v+1,i,f"{v:.1%}",va="center",weight="bold",color=ink)
    a.set_xlabel(f"Human agreement (%) on {data['validation']} validation prompts",labelpad=10)
    for offset,phase,color in [(-.17,"before",muted),(.17,"after",blue)]:
        counts=[coder[phase][key]["correct"] for key in ("alone","team")]
        bars=b.bar(np.arange(2)+offset, counts, width=.31,color=color,label=phase.title())
        b.bar_label(bars,labels=[f"{n}/24" for n in counts],padding=4,weight="bold")
    b.set_xticks([0,1],["Coder alone","Four roles"])
    b.set_yticks([0,6,12,18,24])
    b.set_ylim(0,28)
    b.set_xlabel("Correct operator choices on synthetic examples",labelpad=10)
    b.legend(frameon=False,ncol=2,loc="lower center",bbox_to_anchor=(.5,1.0))
    for ax in axes:
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,pad=7,labelcolor=ink)
    fig.text(.045,.07,"The reviewer selected Python answers. The coder learned from correctness checks on six operators. Neither score measures SWE-bench resolution.",color=muted,fontsize=10.5)
    fig.savefig(dest,dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("comparison",type=Path)
    cli.add_argument("coder",type=Path)
    cli.add_argument("out",type=Path)
    args=cli.parse_args()
    result=check(json.loads(args.coder.read_text()))
    args.out.mkdir(exist_ok=False)
    (args.out/"coder.json").write_text(json.dumps(result,indent=2)+"\n")
    data=json.loads(args.comparison.read_text())
    data["patch_1343"] = {name: int((np.asarray(values) < 0).sum())
                          for name, values in data["patch_1343"].items()}
    (args.out/"reviewer.json").write_text(json.dumps(data,indent=2)+"\n")
    figure(data,result,args.out/"comparison.png")
