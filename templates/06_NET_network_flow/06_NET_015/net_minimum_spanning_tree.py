"""最小生成树图

展示连接全部节点的最小总长网络及被舍弃的备选边。

数据列（data/data.csv，示例为模拟数据）：site, x, y, demand
替换数据时保持列名，或在 draw() 开头重命名。
"""
from itertools import combinations
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.lines import Line2D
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


def demo_data():
    rng = np.random.default_rng(15)
    return pd.DataFrame({"site": [f"W{i + 1}" for i in range(26)], "x": rng.uniform(0, 100, 26), "y": rng.uniform(0, 70, 26), "demand": rng.gamma(3, 10, 26)}).round(1)


def draw(data):
    xy = data[["x", "y"]].to_numpy()
    gap = squareform(pdist(xy))
    near = {tuple(sorted((i, int(j)))) for i in range(len(xy)) for j in gap[i].argsort()[1:5]}
    G = nx.Graph()
    G.add_weighted_edges_from((a, b, gap[a, b]) for a, b in combinations(range(len(xy)), 2))
    tree = nx.minimum_spanning_tree(G)
    length, option = tree.size(weight="weight"), sum(gap[e] for e in near)
    degree = dict(tree.degree)
    fig, ax = canvas(f"{length:.0f} km of pipe connects all {len(xy)} sites", f"Minimum spanning tree over straight-line distances; grey = nearest-neighbour options ({option:.0f} km in total)", (7.4, 5.3))
    for a, b in near:
        ax.plot(*xy[[a, b]].T, color="#D5DCE2", lw=1, zorder=1)
    for a, b in tree.edges:
        ax.plot(*xy[[a, b]].T, color=PALETTE[2], lw=3, zorder=2, solid_capstyle="round")
    hub = np.array([degree[i] >= 3 for i in range(len(xy))])
    ax.scatter(*xy.T, s=data["demand"] * 5 + 40, color=np.where(hub, PALETTE[1], PALETTE[0]), edgecolor="white", lw=1.5, zorder=3)
    for name, (x, y) in zip(data["site"], xy):
        ax.annotate(name, (x, y), (8, 7), textcoords="offset points", size=8)
    ax.set(aspect="equal", xlabel="Easting, km", ylabel="Northing, km")
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color=PALETTE[1], label="Junction (≥ 3 pipes)"), Line2D([], [], marker="o", ls="", color=PALETTE[0], label="Ordinary site")], loc="lower left", bbox_to_anchor=(0, 1), ncols=2)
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
