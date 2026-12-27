"""Display training-time diagnostics with across-seed ranges."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot(source, destination):
    report = json.loads(source.read_text())
    ink, grey = "#122F45", "#445D70"
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 6.1))
    fig.subplots_adjust(left=.08, right=.96, top=.70, bottom=.23, wspace=.27)
    fig.text(.05, .91, "How the reviewer policy changed during PPO", weight="bold", fontsize=20, color=ink)
    fig.text(.05, .845, "Each line averages five seeds. Shading spans the minimum and maximum at each pass.", fontsize=12, color=grey)
    for ax, metric, title in zip(axes, ["reward", "kl"], ["Mean sampled reward", "KL divergence from frozen policy (nats)"]):
        for name, label, color in zip(["human", "ai", "combined"], ["Human", "AI", "Human + AI"], ["#126692", "#AE5417", "#08765F"]):
            runs = report["conditions"][name]["runs"]
            vals = np.array([[entry[metric] for entry in r["history"]] for r in runs])
            t = np.arange(1, vals.shape[1] + 1)
            ax.fill_between(t, vals.min(axis=0), vals.max(axis=0), alpha=.1, color=color)
            ax.plot(t, vals.mean(axis=0), marker="o", ms=4, lw=2, color=color, label=label)
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.set_title(title, fontsize=13, weight="bold", color=ink, loc="left", pad=12)
        ax.tick_params(length=0, colors=grey, pad=8)
        ax.set_xticks([1, 3, 6, 9, 12])
        ax.grid(axis="y", color="#DCE4E8")
        ax.set_xlabel("Training pass", color=grey, labelpad=8)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper right", bbox_to_anchor=(.98, .965), ncol=3, frameon=False)
    fig.text(.05, .05, "Rewards differ by condition. A human–AI disagreement gives zero combined reward. Compare validation scores separately.", fontsize=10.5, color=grey)
    fig.savefig(destination, dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    plot(args.source, args.destination)
