"""组合式相关性网络热力图

用相关性热图和网络连线组合展示变量群之间的关联结构。

数据列（data/data.csv，示例为模拟数据）：PM2.5, NO2, SO2, CO, Temp, O3, UV, Wind, Asthma, COPD, Visits
替换数据时保持列名，或在 draw() 开头重命名。
"""
from itertools import combinations
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import Rectangle
from scipy.cluster import hierarchy
from scipy.spatial.distance import squareform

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

DIV = LinearSegmentedColormap.from_list(
    "polar", ["#9E3322", "#DE8D78", "#F3F2EF", "#7FABCB", "#1B4F86"])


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


def ink_on(rgba):
    """Readable text colour for a filled cell."""
    r, g, b = rgba[:3]
    return "white" if 0.299 * r + 0.587 * g + 0.114 * b < 0.56 else INK


def curve(ax, start, end, bend, **style):
    """Quadratic arc between two points, pulled towards ``bend``."""
    t = np.linspace(0, 1, 40)[:, None]
    path = (1 - t) ** 2 * np.array(start) + 2 * t * (1 - t) * np.array(bend) + t ** 2 * np.array(end)
    ax.plot(path[:, 0], path[:, 1], **style)


def demo_data():
    rng = np.random.default_rng(4)
    f = rng.normal(size=(110, 3))
    names = ["PM2.5", "NO2", "SO2", "CO", "Temp", "O3", "UV", "Wind", "Asthma", "COPD", "Visits"]
    k = np.array([0, 0, 0, 0, 1, 1, 1, 2, 0, 0, 2])
    return pd.DataFrame(f[:, k] + .35 * f[:, (k + 1) % 3] + rng.normal(0, .65, (110, 11)), columns=names).round(4)


def draw(data):
    cut, R = .45, data.corr().to_numpy()
    tree = hierarchy.linkage(squareform(1 - np.abs(R), checks=False), "average")
    order = hierarchy.leaves_list(tree)
    names, R = data.columns[order], R[np.ix_(order, order)]
    block, n = hierarchy.fcluster(tree, .7, "distance")[order], len(names)
    fig, (net, mat) = canvas(f"The variables fall into {len(set(block))} correlated blocks", f"Links join pairs with |r| ≥ {cut}; node area = number of links; matrix uses the same order and colours", (10, 5), ncols=2)
    angle = np.pi / 2 - 2 * np.pi * np.arange(n) / n
    pos = np.c_[np.cos(angle), np.sin(angle)]
    degree = (np.abs(R) >= cut).sum(0) - 1
    for i, j in combinations(range(n), 2):
        if abs(R[i, j]) >= cut:
            curve(net, pos[i], pos[j], .25 * (pos[i] + pos[j]), color=DIV((R[i, j] + 1) / 2), lw=1 + 6 * (abs(R[i, j]) - cut), zorder=1)
    for i in range(n):
        net.scatter(*pos[i], s=130 + 75 * degree[i], color=PALETTE[block[i] - 1], edgecolor="white", lw=1.5, zorder=2)
        net.text(*(pos[i] * 1.24), names[i], ha="center", va="center", weight="bold", size=9)
    net.set(xlim=(-1.45, 1.45), ylim=(-1.4, 1.4), aspect="equal")
    net.set_axis_off()
    mat.imshow(np.where(np.eye(n, dtype=bool), np.nan, R), cmap=DIV, vmin=-1, vmax=1)
    for (i, j), r in np.ndenumerate(R):
        if i != j and abs(r) >= cut:
            mat.text(j, i, f"{r:.2f}".replace("0.", "."), ha="center", va="center", size=7.5, color=ink_on(DIV((r + 1) / 2)))
    for b in np.unique(block):
        i = np.flatnonzero(block == b)
        mat.add_patch(Rectangle((i[0] - .5, i[0] - .5), len(i), len(i), fill=False, ec=PALETTE[b - 1], lw=2.8))
    mat.set(xticks=range(n), yticks=range(n), xticklabels=names, yticklabels=names)
    mat.tick_params(axis="x", rotation=90, labelcolor=INK)
    mat.tick_params(axis="y", labelcolor=INK)
    bare(mat)
    scale_bar(fig, plt.cm.ScalarMappable(Normalize(-1, 1), DIV), mat, "Pearson r")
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
