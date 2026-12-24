"""环形聚类树状图

用极坐标树状图紧凑展示大量样本的层次聚类与分组。

数据列（data/data.csv，示例为模拟数据）：sample, x1, x2, x3, x4, x5, x6
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from scipy.cluster import hierarchy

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


def wedge_text(ax, angle, radius, text, **style):
    """Label on a polar axis, rotated to stay readable (angle in radians, zero at the right)."""
    degree = np.degrees(angle) % 360
    flip = 90 < degree < 270
    ax.text(angle, radius, text, rotation=degree + 180 * flip, rotation_mode="anchor",
            ha="right" if flip else "left", va="center", **style)


def demo_data():
    rng = np.random.default_rng(8)
    X = np.vstack([rng.normal(rng.normal(0, 3, 6), .8, (n, 6)) for n in (14, 11, 13, 10)])
    frame = pd.DataFrame(X, columns=[f"x{i + 1}" for i in range(6)]).round(3)
    frame.insert(0, "sample", [f"G{i + 1:02d}" for i in range(len(X))])
    return frame


def draw(data):
    groups = 4
    tree = hierarchy.linkage(data.iloc[:, 1:], "ward")
    info = hierarchy.dendrogram(tree, no_plot=True)
    member = hierarchy.fcluster(tree, groups, "maxclust")
    cut = tree[-groups + 1, 2] * .999
    n, top = len(data), tree[-1, 2] ** .5
    fig, ax = canvas("Four gene families in one circular tree",
                     "Ward linkage; radius uses the square root of merge distance", (6, 6.2),
                     subplot_kw={"projection": "polar"})

    def angle(position):
        return (np.asarray(position) - 5) / (10 * n) * 1.92 * np.pi

    lookup = dict(zip(np.arange(n) * 10 + 5, member[info["leaves"]]))
    for xs, hs in zip(info["icoord"], info["dcoord"]):
        r = top - np.sqrt(hs)
        nearest = lookup[min(lookup, key=lambda leaf: abs(leaf - np.mean(xs)))]
        color = PALETTE[nearest - 1] if hs[1] < cut else MUTED
        ax.plot([angle(xs[0])] * 2, r[:2], color=color, lw=1.4)
        ax.plot(angle(np.linspace(xs[1], xs[2], 40)), [r[1]] * 40, color=color, lw=1.4)
        ax.plot([angle(xs[3])] * 2, r[2:], color=color, lw=1.4)
    for i, leaf in enumerate(info["leaves"]):
        a = angle(10 * i + 5)
        ax.scatter(a, top * 1.03, s=16, color=PALETTE[member[leaf] - 1])
        wedge_text(ax, a, top * 1.08, data["sample"][leaf], size=7.5)
    ax.set_ylim(0, top * 1.2)
    ax.axis("off")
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
