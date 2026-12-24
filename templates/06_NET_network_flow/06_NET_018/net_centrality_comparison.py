"""中心性指标比较图

比较度、介数、接近和特征向量中心性，识别关键节点。

数据列（data/data.csv，示例为模拟数据）：source, target
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap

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

SEQ = LinearSegmentedColormap.from_list(
    "mineral", ["#EFF5F9", "#A9C9DE", "#5690BA", "#23609E", "#0E2F55"])


def canvas(title, subtitle="", size=(6.6, 4.6), mosaic=None, **grid):
    """Figure with a left-aligned headline; axes come from ``mosaic`` or ``subplots`` kwargs."""
    fig = plt.figure(figsize=size, layout="constrained")
    head = 0.66 / size[1]
    fig.get_layout_engine().set(rect=(0.012, 0.012, 0.976, 0.985 - head), w_pad=0.07, h_pad=0.07)
    fig.text(0.16 / size[0], 1 - 0.14 / size[1], title, size=13, weight="bold", va="top")
    fig.text(0.16 / size[0], 1 - 0.41 / size[1], subtitle, size=8.8, color=MUTED, va="top")
    return fig, fig.subplot_mosaic(mosaic, **grid) if mosaic else fig.subplots(**grid)


def ink_on(rgba):
    """Readable text colour for a filled cell."""
    r, g, b = rgba[:3]
    return "white" if 0.299 * r + 0.587 * g + 0.114 * b < 0.56 else INK


def demo_data():
    G = nx.barbell_graph(6, 3)
    G.add_edges_from([(2, 15), (15, 16), (9, 17), (10, 18), (18, 17), (7, 19)])
    return pd.DataFrame([[f"n{a}", f"n{b}"] for a, b in G.edges], columns=["source", "target"])


def draw(data):
    G = nx.from_pandas_edgelist(data)
    table = pd.DataFrame({"Degree": nx.degree_centrality(G), "Betweenness": nx.betweenness_centrality(G), "Closeness": nx.closeness_centrality(G), "Eigenvector": nx.eigenvector_centrality_numpy(G)})
    unit = (table - table.min()) / (table.max() - table.min())
    show = unit.loc[unit.max(axis=1).sort_values(ascending=False).index[:12]].sort_values("Betweenness")
    key = table["Betweenness"].idxmax()
    pos = nx.kamada_kawai_layout(G)
    fig, (net, ax) = canvas(f"{key} bridges the network despite its low degree", "Node colour = betweenness; dots compare four centralities scaled to 0-1", (8.8, 4.8), ncols=2, width_ratios=[1.2, 1])
    for a, b in G.edges:
        net.plot(*zip(pos[a], pos[b]), color="#C6D0D9", lw=1.3, zorder=1)
    net.scatter(*zip(*(pos[n] for n in G)), s=[90 + 700 * table["Degree"][n] for n in G], c=[unit["Betweenness"][n] for n in G], cmap=SEQ, edgecolor=[PALETTE[3] if n == key else INK for n in G], lw=[2.6 if n == key else .7 for n in G], zorder=2)
    for n in G:
        net.text(*pos[n], n, ha="center", va="center", size=7.5, color=ink_on(SEQ(unit["Betweenness"][n])))
    net.axis("off")
    y = np.arange(len(show))
    ax.hlines(y, show.min(axis=1), show.max(axis=1), color=HAIR, lw=4)
    for i, name in enumerate(show):
        ax.scatter(show[name], y, s=50, color=PALETTE[i], marker="osD^"[i], edgecolor="white", lw=.7, label=name, zorder=3)
    ax.set(yticks=y, yticklabels=show.index, xlabel="Scaled centrality")
    ax.legend(ncols=2, loc="lower center", bbox_to_anchor=(.5, 1))
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0, labelcolor=INK)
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
