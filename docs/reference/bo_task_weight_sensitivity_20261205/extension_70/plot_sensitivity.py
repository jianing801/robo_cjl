"""Plot the current full ranking, independent of continuation boundaries."""
import csv
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
GROUPS = ("equal", "stairs_priority", "backpack_priority", "run_priority",
          "stairs_backpack", "stairs_run", "backpack_run")
LABELS = ("均衡型", "上楼优先", "负重优先", "跑步优先",
          "上楼与负重优先", "上楼与跑步优先", "负重与跑步优先")


def plot(root=HERE):
    datasets = []
    for group in GROUPS:
        with (root / f"{group}_ranking.csv").open(encoding="utf-8-sig", newline="") as f:
            data = sorted(csv.DictReader(f), key=lambda x: int(x["number"]))
        assert [int(x["number"]) for x in data] == list(range(1, len(data) + 1))
        datasets.append(data)
    max_budget = max(map(len, datasets))
    plt.rcParams.update({"font.sans-serif": ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "DejaVu Sans"],
                         "axes.unicode_minus": False, "svg.fonttype": "none", "font.size": 11,
                         "xtick.direction": "in", "ytick.direction": "in"})
    fig, axes = plt.subplots(4, 2, figsize=(14, 15), constrained_layout=True)
    for ax, data, label in zip(axes.flat, datasets, LABELS):
        good = [x for x in data if x["success"] == "True"]
        fail = [x for x in data if x["success"] != "True"]
        lo, hi = min(float(x["objective"]) for x in good), max(float(x["objective"]) for x in good)
        top, bottom = max(1.15, hi + .07), min(.73, lo - .035)
        for initial, marker in ((True, "o"), (False, "^")):
            r = [x for x in good if (int(x["number"]) <= 50) == initial]
            ax.scatter([int(x["number"]) for x in r], [float(x["objective"]) for x in r],
                       marker=marker, facecolors="none", edgecolors="black", s=20, linewidth=.75)
        ax.scatter([int(x["number"]) for x in fail], [top-.025]*len(fail), marker="x", c="black", s=25)
        y, current = [], math.inf
        for x in data:
            if x["success"] == "True":
                current = min(current, float(x["objective"]))
            y.append(current if math.isfinite(current) else math.nan)
        ax.step(range(1, len(data)+1), y, where="post", color="black", lw=1.4)
        ax.axvline(50.5, c=".65", ls="--", lw=.8)
        ax.axhline(1, c=".7", ls=":", lw=.8)
        winner = min(good, key=lambda x: float(x["objective"]))
        wi, val = int(winner["number"]), float(winner["objective"])
        ax.annotate(f"{wi}号\nJ = {val:.5f}", xy=(wi, val), xytext=(wi, val+.14),
                    ha="center", va="bottom", fontsize=9,
                    bbox={"facecolor":"white","edgecolor":"none","pad":1},
                    arrowprops={"arrowstyle":"->","lw":.7,"color":"black"})
        ax.set(xlim=(0, max_budget + 6), ylim=(bottom, top), title=label,
               xlabel="已评估候选结构编号", ylabel="综合代价 J（无量纲）")
        ax.xaxis.set_major_locator(MultipleLocator(10))
        ax.xaxis.set_minor_locator(MultipleLocator(5))
        ax.tick_params(which="both", direction="in")
    axes.flat[-1].axis("off")
    axes.flat[-1].legend(handles=[
        Line2D([], [], marker="o", ls="", mfc="none", mec="black", label="初始样本"),
        Line2D([], [], marker="^", ls="", mfc="none", mec="black", label="BO搜索样本"),
        Line2D([], [], color="black", label="当前最优目标值"),
        Line2D([], [], c=".7", ls=":", label="原机基准"),
        Line2D([], [], marker="x", ls="", color="black", label="任务失败")],
        loc="center", frameon=True)
    fig.savefig(root / "sensitivity_search.png", dpi=200)
    fig.savefig(root / "七组搜索曲线.svg")
    plt.close(fig)


if __name__ == "__main__":
    plot()
