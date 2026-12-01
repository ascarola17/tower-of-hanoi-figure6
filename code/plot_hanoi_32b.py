"""Plot the matched 32B rerun against Apple's published result."""
import json
import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter, StrMethodFormatter

run = Path(sys.argv[1])
output = Path(sys.argv[2])
output.mkdir(parents=True, exist_ok=True)
observed = json.loads((run / "results/observed.json").read_text(encoding="utf-8"))
settings = json.loads((run / "run_settings.json").read_text(encoding="utf-8"))
groups = observed["groups"]
precision = "FP8" if settings["quantization"] else "BF16"

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#88959d"})
teal, rust = "#13746c", "#a65a29"
positions = [0, 1, 2]


def setup(ax):
    ax.set(xlim=(-.43, 2.43), xlabel="Number of disks")
    ax.set_xticks(positions, ["3*", "5", "6"])
    ax.grid(axis="y", color="#e1e7ea")
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def draw_accuracy(ax):
    setup(ax)
    z, n = 1.959964, 3
    p = [g["solves"] / n for g in groups.values()]
    denominator = 1 + z ** 2 / n
    centers = [(v + z ** 2 / (2*n)) / denominator for v in p]
    widths = [z * math.sqrt(v*(1-v)/n + z**2/(4*n*n)) / denominator for v in p]
    low = [max(0, v - max(0, c-w)) for v, c, w in zip(p, centers, widths)]
    high = [max(0, min(1, c+w) - v) for v, c, w in zip(p, centers, widths)]
    our = ax.errorbar([x-.065 for x in positions], p, yerr=[low,high], fmt="s-", color=teal,
                      capsize=3, label=f"Our DeepSeek 32B ({precision})", zorder=4)
    apple = ax.scatter([x+.065 for x in positions], [.95,.20,0], color=rust, marker="D",
                       label="Apple 32B (published, approx.)", s=23, zorder=5)
    ax.legend(handles=[our,apple], loc="lower left", bbox_to_anchor=(-.03, 1.0),
              frameon=False, fontsize=8, borderaxespad=0)
    ax.set(ylim=(-.05,1.08), yticks=[0,.25,.50,.75,1], ylabel="Full-solution accuracy")
    ax.yaxis.set_major_formatter(PercentFormatter(1))


def draw_tokens(ax):
    setup(ax)
    ymax = max(max(group["tokens"]) for group in groups.values())
    ax.set(ylim=(0, ymax*1.17), ylabel="Generated tokens")
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.set_title(f"Our DeepSeek 32B ({precision})", loc="left", fontsize=9, pad=8)
    for x, group in zip(positions,groups.values()):
        for offset, (tokens, finish) in zip((-.10,0,.10), sorted(zip(group["tokens"],group["finish"]))):
            ax.scatter(x+offset, tokens, s=25, c=teal if finish != "length" else rust,
                       marker="s" if finish != "length" else "X")
    if any("length" in group["finish"] for group in groups.values()):
        ax.axhline(64000, color=rust, linestyle="--", linewidth=.8)


fig, axes = plt.subplots(1, 2, figsize=(7.05,2.55))
draw_accuracy(axes[0])
draw_tokens(axes[1])
fig.subplots_adjust(left=.105,right=.978,bottom=.21,top=.74,wspace=.43)
fig.savefig(output / "hanoi32b_report.png", dpi=300)
plt.close(fig)
for draw, name in [(draw_accuracy,"accuracy"),(draw_tokens,"tokens")]:
    fig, ax = plt.subplots(figsize=(3.6,2.6))
    draw(ax)
    fig.subplots_adjust(left=.22,right=.976,bottom=.19,top=.77)
    fig.savefig(output / f"hanoi32b_{name}.png", dpi=300)
    plt.close(fig)
