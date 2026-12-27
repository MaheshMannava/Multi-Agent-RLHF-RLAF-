"""Plot reviewer validation estimates and paired changes from the frozen policy."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter, MaxNLocator


def plot(source, destination):
    report = json.loads(source.read_text())
    conditions = [report["conditions"][key] for key in ("human", "ai", "combined")]
    names = ["Human", "AI", "Human + AI"]
    colors = ["#126692", "#AE5417", "#08765F"]
    ink, grey, line = "#122F45", "#445D70", "#DCE4E8"
    plt.rcParams.update({"font.size": 11, "text.color": ink, "axes.labelcolor": grey,
                         "xtick.color": grey, "ytick.color": ink, "font.family": "DejaVu Sans"})
    fig = plt.figure(figsize=(12.4, 6.6), facecolor="white")
    fig.text(.05, .92, "Does PPO change which Python answer the reviewer picks?",
             weight="bold", fontsize=19)
    fig.text(.05, .857, f"HelpSteer3    /    {report['training']} training pairs    /    "
             f"{report['validation']} held-out prompts    /    {len(report['settings']['seeds'])} training seeds per condition",
             color=grey, fontsize=12)
    fig.text(.05, .752, "Agreement with human choices", weight="bold", fontsize=13)
    fig.text(.55, .752, "Change from the frozen reviewer", weight="bold", fontsize=13)
    a = fig.add_axes([.16, .31, .30, .395])
    b = fig.add_axes([.55, .31, .395, .395])
    for ax in (a, b):
        ax.set_ylim(-.65, 3.5)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color=line, lw=.8)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=8)
        ax.xaxis.set_major_locator(MaxNLocator(5, integer=True))
    a.set_yticks([3, 2, 1, 0], ["Frozen"] + names)
    b.set_yticks([])
    baseline = 100 * report["baseline"]
    vals = [baseline] + [100 * r["accuracy"] for r in conditions]
    a.set_xlim(min(vals) - 3, max(vals) + 4)
    a.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}%"))
    a.axvline(baseline, ls="--", lw=1, color=grey)
    ci = np.array([r["paired_prompt_ci95"] for r in conditions]) * 100
    low, high = min(0, ci.min()), max(0, ci.max())
    b.set_xlim(low - 1, high + max(2.4, .24 * (high - low)))
    b.axvline(0, lw=1.3, color=grey)
    b.text(.08, .87, "0 = no change", fontsize=10, transform=b.transAxes, color=grey)
    for y, score, color in zip([3, 2, 1, 0], vals, [grey] + colors):
        a.scatter([score], [y], color=color, s=82, zorder=4)
        a.annotate(f"{score:.1f}%", (score, y), xytext=(10, -4), textcoords="offset points",
                   weight="bold", color=color)
    for y, row, interval, color in zip([2, 1, 0], conditions, ci, colors):
        delta = row["delta"] * 100
        b.plot(interval, [y, y], color=color, lw=2.5, marker="|", ms=10)
        b.scatter([delta], [y], color=color, s=82, zorder=3)
        b.annotate(f"{delta:+.1f}", (interval[1], y), xytext=(8, -4),
                   textcoords="offset points", weight="bold", color=color)
    a.set_xlabel("Mean agreement", labelpad=11)
    b.set_xlabel("Percentage points", labelpad=11)
    fig.add_artist(plt.Line2D([.05, .95], [.163, .163], transform=fig.transFigure, color=line))
    fig.text(.05, .105, "Dots show seed averages. Lines show 95% paired bootstrap intervals across validation prompts.", color=grey)
    fig.text(.05, .056, "Only the reviewer’s decision layer was trained. The task was to select one of two Python responses.", color=grey)
    fig.savefig(destination, dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    plot(args.source, args.destination)
