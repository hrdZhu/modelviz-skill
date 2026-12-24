"""最短路径高亮图

在加权网络上高亮最短路径并标注累计距离。

数据列（data/data.csv，示例为模拟数据）：source, target, x1, y1, x2, y2, cost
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


def scale_bar(fig, artist, ax, label, **options):
    bar = fig.colorbar(artist, ax=ax, **{"shrink": 0.7, "aspect": 24, "pad": 0.02, **options})
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=0, labelsize=8)
    bar.set_label(label, size=8.5, color=MUTED)
    return bar


def ink_on(rgba):
    """Readable text colour for a filled cell."""
    r, g, b = rgba[:3]
    return "white" if 0.299 * r + 0.587 * g + 0.114 * b < 0.56 else INK


def demo_data():
    rng = np.random.default_rng(14)
    xy = np.array([(c + rng.uniform(-.28, .28), r + rng.uniform(-.28, .28)) for r in range(5) for c in range(7)])
    rows = []
    for a, b in combinations(range(len(xy)), 2):
        gap = np.hypot(*(xy[a] - xy[b]))
        if gap < 1.45 and rng.random() < .8:
            rows.append([a + 1, b + 1, *xy[a], *xy[b], gap * rng.uniform(1, 2.2)])
    return pd.DataFrame(rows, columns=["source", "target", "x1", "y1", "x2", "y2", "cost"]).round(2)


def draw(data):
    G = nx.from_pandas_edgelist(data, edge_attr="cost")
    pos = {r.source: (r.x1, r.y1) for r in data.itertuples()} | {r.target: (r.x2, r.y2) for r in data.itertuples()}
    start, goal = min(pos, key=lambda n: sum(pos[n])), max(pos, key=lambda n: sum(pos[n]))
    path = nx.shortest_path(G, start, goal, weight="cost")
    reach = nx.single_source_dijkstra_path_length(G, start, weight="cost")
    fig, ax = canvas(f"Shortest route costs {reach[goal]:.1f} over {len(path) - 1} links", "Node colour = cumulative cost from the origin; edge labels on the route give link cost", (7.4, 5.2))
    for a, b in G.edges:
        ax.plot(*zip(pos[a], pos[b]), color="#CFD7DE", lw=1.4, zorder=1)
    for a, b in zip(path, path[1:]):
        ax.plot(*zip(pos[a], pos[b]), color=PALETTE[3], lw=5, zorder=2, solid_capstyle="round")
        mid = np.mean([pos[a], pos[b]], 0)
        ax.text(*mid, f"{G[a][b]['cost']:.1f}", size=7.5, ha="center", va="center", zorder=5, bbox={"boxstyle": "round,pad=.2", "fc": "white", "ec": PALETTE[3], "lw": .8})
    nodes = [n for n in pos if n in reach]
    dots = ax.scatter(*zip(*(pos[n] for n in nodes)), c=[reach[n] for n in nodes], cmap=SEQ, s=[300 if n in (start, goal) else 150 for n in nodes], edgecolor=[PALETTE[3] if n in path else "white" for n in nodes], lw=1.8, zorder=3)
    for n in nodes:
        ax.text(*pos[n], n, ha="center", va="center", size=7.5, zorder=4, color=ink_on(SEQ(reach[n] / max(reach.values()))))
    ax.annotate("Origin", pos[start], (0, -20), textcoords="offset points", ha="center", weight="bold")
    ax.annotate("Destination", pos[goal], (0, 15), textcoords="offset points", ha="center", weight="bold")
    ax.axis("off")
    ax.margins(.08)
    scale_bar(fig, dots, ax, "Cost from origin")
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
