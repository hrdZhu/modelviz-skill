"""力导向社区网络图

用力导向布局展示节点关系，颜色为社区、大小为度中心性。

数据列（data/data.csv，示例为模拟数据）：source, target, weight
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.lines import Line2D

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
    G = nx.planted_partition_graph(4, 13, .38, .018, seed=5)
    rng = np.random.default_rng(5)
    return pd.DataFrame([[f"N{a + 1}", f"N{b + 1}", rng.integers(1, 6)] for a, b in G.edges], columns=["source", "target", "weight"])


def draw(data):
    G = nx.from_pandas_edgelist(data, edge_attr="weight")
    groups = sorted(nx.community.greedy_modularity_communities(G, weight="weight"), key=len, reverse=True)
    q = nx.community.modularity(G, groups, weight="weight")
    member = {n: i for i, g in enumerate(groups) for n in g}
    pos = nx.spring_layout(G, k=.42, weight="weight", iterations=200, seed=2)
    degree = dict(G.degree(weight="weight"))
    fig, ax = canvas(f"The network splits into {len(groups)} communities", f"{len(G)} nodes, {G.number_of_edges()} edges, modularity Q = {q:.2f}; size = weighted degree", (6.8, 5.8))
    for a, b, w in G.edges(data="weight"):
        same = member[a] == member[b]
        ax.plot(*np.array([pos[a], pos[b]]).T, color=PALETTE[member[a] % 8] if same else "#B4BEC8", lw=.35 * w + .3, alpha=.4 if same else .55, zorder=1)
    for n in G:
        ax.scatter(*pos[n], s=20 + degree[n] * 13, color=PALETTE[member[n] % 8], edgecolor="white", lw=1.2, zorder=2)
    for g in groups:
        hub = max(g, key=degree.get)
        ax.text(*pos[hub], hub, ha="center", va="center", size=8, weight="bold", color="white" if member[hub] != 1 else INK, zorder=3)
    ax.axis("off")
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color=PALETTE[i % 8], label=f"Community {i + 1} (n = {len(g)})") for i, g in enumerate(groups)], loc="center left", bbox_to_anchor=(1, .5))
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
