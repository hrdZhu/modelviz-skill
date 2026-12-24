"""邻接矩阵排序图

按社区排序的邻接矩阵展示稠密网络的块结构。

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
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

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


def scale_bar(fig, artist, ax, label, **options):
    bar = fig.colorbar(artist, ax=ax, **{"shrink": 0.7, "aspect": 24, "pad": 0.02, **options})
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=0, labelsize=8)
    bar.set_label(label, size=8.5, color=MUTED)
    return bar


def bare(ax):
    """Hide the frame and tick marks but keep tick labels."""
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)


def demo_data():
    rng = np.random.default_rng(7)
    size = (14, 11, 9, 8)
    block = np.repeat(range(4), size)[rng.permutation(sum(size))]
    P = np.array([[.7, .05, .12, .02], [.05, .65, .03, .1], [.12, .03, .8, .05], [.02, .1, .05, .6]])
    rows = [[f"v{i}", f"v{j}", int(rng.integers(1, 10))] for i in range(len(block)) for j in range(i) if rng.random() < P[block[i], block[j]]]
    return pd.DataFrame(rows, columns=["source", "target", "weight"])


def draw(data):
    G = nx.from_pandas_edgelist(data, edge_attr="weight")
    groups = sorted(nx.community.greedy_modularity_communities(G, weight="weight"), key=len, reverse=True)
    order = [n for g in groups for n in sorted(g, key=lambda v: -G.degree(v, weight="weight"))]
    A = nx.to_numpy_array(G, order, weight="weight")
    fig, ax = canvas(f"{len(groups)} dense blocks and sparse links between them", f"Adjacency matrix of {len(G)} nodes ordered by community and degree", (6.2, 6))
    mesh = ax.imshow(np.ma.masked_equal(A, 0), cmap=SEQ, vmin=0)
    ax.set_facecolor("#F7F9FB")
    start = 0
    for i, g in enumerate(groups):
        ax.add_patch(Rectangle((start - .5, start - .5), len(g), len(g), fill=False, ec=PALETTE[1], lw=2.2))
        inside = A[start:start + len(g), start:start + len(g)]
        ax.text(-1.2, start + len(g) / 2 - .5, f"C{i + 1}\n{np.count_nonzero(inside) / (len(g) * (len(g) - 1)):.0%}", ha="right", va="center", weight="bold", size=8.5)
        start += len(g)
    ax.set(xticks=[], yticks=[])
    ax.set_xlabel("Percentages give link density inside each block", size=8.5, color=MUTED)
    bare(ax)
    scale_bar(fig, mesh, ax, "Link weight", shrink=.5)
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
