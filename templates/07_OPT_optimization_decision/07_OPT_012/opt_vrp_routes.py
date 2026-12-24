"""车辆路径规划图

展示多车辆配送路线、装载率与各线路里程。

数据列（data/data.csv，示例为模拟数据）：node, x, y, demand, capacity
替换数据时保持列名，或在 draw() 开头重命名。
"""
from itertools import combinations
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from scipy.spatial.distance import pdist, squareform

matplotlib.use("Agg")

HERE = Path(__file__).resolve().parent
DATA_FILE = HERE / "data" / "data.csv"
OUTPUT_FILE = HERE / "output" / "preview.png"

PALETTE = ["#23609E", "#E39A2D", "#138D7D", "#CF5440", "#7C62B8", "#5C9E31", "#C95F93", "#3AA0C9"]
INK, MUTED, HAIR = "#1E2A36", "#6B7785", "#E3E8ED"
_fonts = {f.name for f in font_manager.fontManager.ttflist}
_wanted = ["Arial", "Liberation Sans", "Microsoft YaHei", "PingFang SC", "SimHei",
           "WenQuanYi Zen Hei", "DejaVu Sans"]
plt.rcParams.update({
    "font.family": [name for name in _wanted if name in _fonts],
    "font.size": 9, "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": "#9AA5B1",
    "axes.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
    "axes.axisbelow": True, "axes.unicode_minus": False, "grid.color": HAIR, "grid.linewidth": 0.8,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.major.size": 3, "ytick.major.size": 3,
    "legend.frameon": False, "legend.fontsize": 8, "lines.linewidth": 1.8,
    "axes.prop_cycle": plt.cycler(color=PALETTE), "pdf.fonttype": 42, "svg.fonttype": "none",
})


def canvas(title, subtitle="", size=(6.6, 4.6), mosaic=None, **grid):
    """Figure with a left-aligned headline; axes come from ``mosaic`` or ``subplots`` kwargs."""
    fig = plt.figure(figsize=size, layout="constrained")
    head = 0.66 / size[1]
    fig.get_layout_engine().set(rect=(0.012, 0.012, 0.976, 0.985 - head), w_pad=0.07, h_pad=0.07)
    fig.text(0.16 / size[0], 1 - 0.14 / size[1], title, size=13, weight="bold", va="top")
    fig.text(0.16 / size[0], 1 - 0.41 / size[1], subtitle, size=8.8, color=MUTED, va="top")
    return fig, fig.subplot_mosaic(mosaic, **grid) if mosaic else fig.subplots(**grid)


def bare(ax):
    """Hide the frame and tick marks but keep tick labels."""
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)


def demo_data():
    rng = np.random.default_rng(12)
    xy = rng.uniform(0, 100, (31, 2))
    xy[0] = 50, 50
    return pd.DataFrame({"node": range(31), "x": xy[:, 0], "y": xy[:, 1], "demand": np.r_[0, rng.integers(4, 18, 30)], "capacity": 75}).round(1)


def draw(data):
    xy, need, cap = data[["x", "y"]].to_numpy(), data["demand"].to_numpy(), data["capacity"].iloc[0]
    gap = squareform(pdist(xy))
    routes = [[i] for i in range(1, len(xy))]  # Clarke-Wright savings
    saving = sorted(((gap[0, i] + gap[0, j] - gap[i, j], i, j) for i, j in combinations(range(1, len(xy)), 2)), reverse=True)
    for _, i, j in saving:
        a, b = next(r for r in routes if i in r), next(r for r in routes if j in r)
        if a is not b and need[a].sum() + need[b].sum() <= cap and i in (a[0], a[-1]) and j in (b[0], b[-1]):
            joined = (a if a[-1] == i else a[::-1]) + (b if b[0] == j else b[::-1])
            routes = [r for r in routes if r is not a and r is not b] + [joined]
    length = [gap[[0, *r], [*r, 0]].sum() for r in routes]
    load = [need[r].sum() / cap for r in routes]
    fig, (ax, bar) = canvas(f"{len(routes)} vehicles serve {len(xy) - 1} customers over {sum(length):.0f} km", f"Clarke-Wright savings routes; capacity {cap} units; marker size = demand", (8.8, 5.2), ncols=2, width_ratios=[2.2, 1])
    for k, r in enumerate(routes):
        path = xy[[0, *r, 0]]
        ax.plot(*path.T, color=PALETTE[k % 8], lw=2, alpha=.85)
        ax.scatter(*xy[r].T, s=need[r] * 9, color=PALETTE[k % 8], edgecolor="white", zorder=3)
    ax.scatter(*xy[0], marker="s", s=170, color=INK, edgecolor="white", zorder=4)
    ax.annotate("Depot", xy[0], (9, 9), textcoords="offset points", weight="bold")
    ax.set(aspect="equal", xlabel="km", ylabel="km")
    y = np.arange(len(routes))
    bar.barh(y, 1, height=.5, color="#EDF1F4")
    bar.barh(y, load, height=.5, color=PALETTE[:len(routes)])
    for i, (v, d) in enumerate(zip(load, length)):
        bar.text(0, i - .34, f"Vehicle {i + 1}: {v:.0%} full, {d:.0f} km", size=8.5, va="bottom")
    bar.set(xlim=(0, 1), ylim=(len(routes) - .5, -.8), yticks=[], xticks=[])
    bare(bar)
    return fig


def main():
    DATA_FILE.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    if not DATA_FILE.exists():
        demo_data().to_csv(DATA_FILE, index=False)
    figure = draw(pd.read_csv(DATA_FILE))
    figure.savefig(OUTPUT_FILE, dpi=180, facecolor="white")
    plt.close(figure)


if __name__ == "__main__":
    main()
