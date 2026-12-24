"""最大流最小割图

展示容量网络的最大流分配、饱和边与最小割。

数据列（data/data.csv，示例为模拟数据）：source, target, capacity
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
    rows = [("S", "A", 16), ("S", "B", 13), ("S", "C", 10), ("A", "D", 12), ("A", "E", 6), ("B", "D", 5), ("B", "E", 9), ("C", "E", 4), ("C", "F", 8), ("D", "G", 11), ("E", "G", 7), ("E", "H", 8), ("F", "H", 9), ("G", "T", 17), ("H", "T", 14)]
    return pd.DataFrame(rows, columns=["source", "target", "capacity"])


def draw(data):
    G = nx.from_pandas_edgelist(data, edge_attr="capacity", create_using=nx.DiGraph)
    source, sink = data["source"].iloc[0], data["target"].iloc[-1]
    total, flow = nx.maximum_flow(G, source, sink)
    side = nx.minimum_cut(G, source, sink)[1][0]
    layers = list(nx.topological_generations(G))
    pos = {n: np.array([1.5 * d, (len(k) - 1) / 2 - i]) for d, k in enumerate(layers) for i, n in enumerate(k)}
    fig, ax = canvas(f"Throughput is capped at {total} units", "Labels show flow / capacity; red links form the minimum cut", (8.4, 4.5))
    for a, b, cap in G.edges(data="capacity"):
        cut, used = a in side and b not in side, flow[a][b]
        ax.plot(*zip(pos[a], pos[b]), color="#E3E8ED", lw=cap * .75, solid_capstyle="butt", zorder=1)
        ax.plot(*zip(pos[a], pos[b]), color=PALETTE[3] if cut else PALETTE[0], lw=used * .75, alpha=.75, solid_capstyle="butt", zorder=2)
        spot = pos[a] + (pos[b] - pos[a]) * .42
        ax.text(*spot, f"{used}/{cap}", ha="center", va="center", size=8.5, zorder=5, weight="bold" if cut else "normal", bbox={"boxstyle": "round,pad=.18", "fc": "white", "ec": "none"})
    for n, (x, y) in pos.items():
        ax.scatter(x, y, s=620, color=INK if n in (source, sink) else PALETTE[7] if n in side else PALETTE[2], edgecolor="white", lw=2, zorder=4)
        ax.text(x, y, n, ha="center", va="center", color="white", weight="bold", zorder=6)
    ax.margins(.06)
    ax.axis("off")
    ax.legend(handles=[Line2D([], [], color=PALETTE[0], lw=5, label="Flow"), Line2D([], [], color="#E3E8ED", lw=5, label="Spare capacity"), Line2D([], [], color=PALETTE[3], lw=5, label="Minimum cut")], ncols=3, loc="lower center", bbox_to_anchor=(.5, -.06))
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
