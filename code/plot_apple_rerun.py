"""Plot solve rates and token counts from the verified Apple-prompt run."""
import csv
import json
import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

run = Path(sys.argv[1])
out = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(__file__).resolve().parent / "research-poster-figures"
out.mkdir(parents=True, exist_ok=True)
with (run / "results" / "trial_scores.csv").open(encoding="utf-8", newline="") as handle:
    rows = list(csv.DictReader(handle))
sizes = [3, 5, 6]
by_size = {n: {"solves": 0, "tokens": [], "finish": [], "status": []} for n in sizes}
ids = set()
for row in rows:
    response = run / row["response_file"]
    raw = json.loads(response.with_suffix(".json").read_text(encoding="utf-8"))
    choice = raw["choices"][0]
    assert raw["id"] not in ids
    ids.add(raw["id"])
    assert response.read_text(encoding="utf-8") == (choice["message"].get("content") or "").replace("\r\n", "\n")
    group = by_size[int(row["disks"])]
    group["solves"] += row["status"] == "solved"
    group["tokens"].append(raw["usage"]["completion_tokens"])
    group["finish"].append(choice["finish_reason"])
    group["status"].append(row["status"])
assert [len(group["tokens"]) for group in by_size.values()] == [3, 3, 3]
summary = {"groups": by_size, "solves": sum(g["solves"] for g in by_size.values()),
           "tokens": sum(sum(g["tokens"]) for g in by_size.values())}
(run / "results" / "observed.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
print(json.dumps(summary))

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#88959d"})
teal, rust = "#13746c", "#a65a29"


def setup(ax):
    ax.set(xlim=(-.43, 2.43), xlabel="Number of disks")
    ax.set_xticks(range(3), ["3*", "5", "6"])
    ax.grid(axis="y", color="#e1e7ea")
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def accuracy(ax):
    setup(ax)
    z = 1.959964
    n = 3
    proportions = [group["solves"] / n for group in by_size.values()]
    denom = 1 + z**2 / n
    centers = [(p + z**2 / (2*n)) / denom for p in proportions]
    widths = [z * math.sqrt(p*(1-p)/n + z**2/(4*n*n)) / denom for p in proportions]
    low = [max(0, p - max(0, c-w)) for p, c, w in zip(proportions, centers, widths)]
    high = [max(0, min(1, c+w) - p) for p, c, w in zip(proportions, centers, widths)]
    hosted = ax.errorbar([-.06,.94,1.94], proportions, yerr=[low, high],
                         fmt="s-", color=teal, capsize=3, label="Hosted DeepSeek Flash")
    apple = ax.scatter([.06,1.06,2.06], [.95,.20,0], marker="D", color=rust,
                       label="Apple 32B (published, approx.)", s=24, zorder=5)
    ax.legend(handles=[hosted, apple], loc="lower left", bbox_to_anchor=(-.02, 1.0),
              frameon=False, fontsize=8, borderaxespad=0)
    ax.set(ylim=(-.05, 1.08), yticks=[0,.25,.5,.75,1], ylabel="Full-solution accuracy")
    ax.yaxis.set_major_formatter(PercentFormatter(1))


def tokens(ax):
    setup(ax)
    for x, group in enumerate(by_size.values()):
        ax.scatter([x-.09,x,x+.09], sorted(group["tokens"]), marker="s", color=teal, s=24)
    ax.set(ylim=(0, max(max(g["tokens"]) for g in by_size.values())*1.17), ylabel="Completion tokens")
    ax.set_title("Hosted trials", loc="left", fontsize=9, pad=8)


fig, axes = plt.subplots(1, 2, figsize=(7.05, 2.55))
accuracy(axes[0])
tokens(axes[1])
fig.subplots_adjust(left=.105, right=.978, bottom=.21, top=.74, wspace=.38)
fig.savefig(out / "apple-rerun-report.png", dpi=300)
plt.close(fig)
for chart, name in [(accuracy, "accuracy"), (tokens, "tokens")]:
    fig, ax = plt.subplots(figsize=(3.6, 2.6))
    chart(ax)
    fig.subplots_adjust(left=.20, right=.976, bottom=.19, top=.77)
    fig.savefig(out / f"apple-rerun-{name}.png", dpi=300)
    plt.close(fig)
