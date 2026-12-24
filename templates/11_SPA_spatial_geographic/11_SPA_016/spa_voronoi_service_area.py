"""泰森多边形服务区图

用泰森多边形划分设施服务范围并展示需求负荷。

数据列（data/data.csv，示例为模拟数据）：x, y, kind, weight
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.patches import Polygon
from scipy.spatial import Voronoi
from scipy.spatial.distance import cdist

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


def demo_data():
    rng = np.random.default_rng(15)
    site = pd.DataFrame(([[i % 4, i // 4] for i in range(12)] + rng.uniform(.2, .8, (12, 2))) * [3.75, 3.33], columns=["x", "y"]).assign(kind="station", weight=rng.choice([60, 90, 120], 12))
    P = np.vstack([rng.normal((5, 6), 2, (260, 2)), rng.normal((11, 3.5), 1.6, (180, 2)), rng.uniform(0, 1, (160, 2)) * [15, 10]])
    P = P[(P > 0).all(1) & (P < [15, 10]).all(1)]
    return pd.concat([site, pd.DataFrame(P, columns=["x", "y"]).assign(kind="demand", weight=rng.gamma(2, 1, len(P)))]).round(3)


def draw(data):
    S, D = (data[data["kind"] == k].reset_index(drop=True) for k in ("station", "demand"))
    P, n = S[["x", "y"]].to_numpy(), len(S)
    low, high = data[["x", "y"]].min().to_numpy() - .3, data[["x", "y"]].max().to_numpy() + .3
    vor = Voronoi(np.vstack([P, *(np.where(np.arange(2) == k, 2 * e[k] - P, P) for k in (0, 1) for e in (low, high))]))
    away = cdist(D[["x", "y"]], P)
    own = away.argmin(1)
    load = np.bincount(own, D["weight"], n) / S["weight"]
    limit = max(load.max(), 1.5)
    norm = TwoSlopeNorm(1, 0, limit)
    fig, ax = canvas(f"{(load > 1).sum()} of {n} stations are overloaded", f"Each demand point goes to its nearest station (mean distance {np.average(away.min(1), weights=D['weight']):.1f} km); colour and number = demand ÷ capacity", (8.6, 6))
    for i in range(n):
        poly = vor.vertices[vor.regions[vor.point_region[i]]]
        ax.add_patch(Polygon(poly, fc=DIV.reversed()(norm(load[i])), ec="white", lw=2.6, alpha=.72))
    ax.scatter(D["x"], D["y"], s=5 * D["weight"], color=INK, alpha=.35, lw=0)
    for i, (x, y) in enumerate(P):
        ax.scatter(x, y, s=330, color="white", edgecolor=INK, lw=1.6, zorder=3)
        ax.text(x, y, f"{load[i]:.1f}", ha="center", va="center", weight="bold", size=8.5, zorder=4)
    ax.set(xlim=(low[0], high[0]), ylim=(low[1], high[1]), aspect="equal")
    ax.set_axis_off()
    scale_bar(fig, plt.cm.ScalarMappable(norm, DIV.reversed()), ax, "Demand ÷ capacity")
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
