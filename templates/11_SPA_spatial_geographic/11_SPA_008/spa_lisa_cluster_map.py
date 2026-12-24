"""LISA 局部聚类地图

用局部 Moran 指数识别高高、低低聚集区和空间异常区。

数据列（data/data.csv，示例为模拟数据）：x, y, rate
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import Patch, Polygon
from scipy import stats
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


def panel(ax, text):
    ax.set_title(text, loc="left", size=9.5, weight="bold", pad=7)


def scale_bar(fig, artist, ax, label, **options):
    bar = fig.colorbar(artist, ax=ax, **{"shrink": 0.7, "aspect": 24, "pad": 0.02, **options})
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=0, labelsize=8)
    bar.set_label(label, size=8.5, color=MUTED)
    return bar


def demo_data():
    rng = np.random.default_rng(8)
    P = rng.uniform(0, 1, (170, 2)) * [12, 8]
    for _ in range(12):  # Lloyd relaxation for even districts
        Q = rng.uniform(0, 1, (6000, 2)) * [12, 8]
        own = cdist(Q, P).argmin(1)
        P = np.array([Q[own == k].mean(0) if (own == k).any() else P[k] for k in range(170)])
    v = 20 + 14 * np.exp(-((P - [3, 5.5]) ** 2).sum(1) / 3) - 9 * np.exp(-((P - [9, 2]) ** 2).sum(1) / 4) + rng.normal(0, 3, 170)
    return pd.DataFrame({"x": P[:, 0], "y": P[:, 1], "rate": v}).round(3)


def draw(data):
    P, n = data[["x", "y"]].to_numpy(), len(data)
    low, high = P.min(0) - .35, P.max(0) + .35
    mirror = np.vstack([P, *(np.where(np.arange(2) == k, 2 * e[k] - P, P) for k in (0, 1) for e in (low, high))])
    vor = Voronoi(mirror)
    shape = [vor.vertices[vor.regions[vor.point_region[i]]] for i in range(n)]
    near = [[] for _ in range(n)]
    for a, b in vor.ridge_points:
        if a < n and b < n:
            near[a].append(b)
            near[b].append(a)
    z, rng = stats.zscore(data["rate"].to_numpy()), np.random.default_rng(0)
    lag = np.array([z[k].mean() for k in near])
    p = np.empty(n)
    for i in range(n):
        others = np.delete(z, i)
        null = z[i] * others[rng.random((999, n - 1)).argpartition(len(near[i]), axis=1)[:, :len(near[i])]].mean(1)
        p[i] = (1 + min((null >= z[i] * lag[i]).sum(), (null <= z[i] * lag[i]).sum())) / 1000
    kind = np.where(p > .05, 4, np.where(z > 0, np.where(lag > 0, 0, 1), np.where(lag > 0, 2, 3)))
    names, colors = ["High–high", "High–low", "Low–high", "Low–low", "Not significant"], [PALETTE[3], "#EDB3A5", "#A9C9DE", PALETTE[0], "#EDF0F3"]
    fig, (left, right) = canvas(f"{(kind == 0).sum()} districts form hot spots and {(kind == 3).sum()} form cold spots", f"Left: observed rate; right: local Moran clusters, contiguity weights, 999 permutations, p < 0.05; global I = {(z * lag).mean():.2f}", (10, 4.4), ncols=2)
    norm = Normalize(data["rate"].min(), data["rate"].max())
    for poly, v, k in zip(shape, data["rate"], kind):
        left.add_patch(Polygon(poly, fc=SEQ(norm(v)), ec="white", lw=.9))
        right.add_patch(Polygon(poly, fc=colors[k], ec="white", lw=.9))
    for ax, text in ((left, "Rate"), (right, "Cluster type")):
        ax.set(xlim=(low[0], high[0]), ylim=(low[1], high[1]), aspect="equal")
        ax.set_axis_off()
        panel(ax, text)
    scale_bar(fig, plt.cm.ScalarMappable(norm, SEQ), left, "Cases per 10,000", location="bottom", shrink=.6)
    right.legend(handles=[Patch(color=c, label=f"{t} ({(kind == k).sum()})") for k, (t, c) in enumerate(zip(names, colors))], loc="upper center", bbox_to_anchor=(.5, 0), ncols=3)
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
