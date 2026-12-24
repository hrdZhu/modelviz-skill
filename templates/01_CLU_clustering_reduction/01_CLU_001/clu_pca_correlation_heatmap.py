"""主成分分析（PCA）与相关性热图的组合图

用相关性热图和 PCA 载荷网络同时展示变量间相关结构与主成分贡献。

数据列（data/data.csv，示例为模拟数据）：Temp, Rain, pH, SOC, TN, TP, Clay, NDVI
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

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


def curve(ax, start, end, bend, **style):
    """Quadratic arc between two points, pulled towards ``bend``."""
    t = np.linspace(0, 1, 40)[:, None]
    path = (1 - t) ** 2 * np.array(start) + 2 * t * (1 - t) * np.array(bend) + t ** 2 * np.array(end)
    ax.plot(path[:, 0], path[:, 1], **style)


def demo_data():
    rng = np.random.default_rng(1)
    core = rng.normal(size=(90, 3))
    names = ["Temp", "Rain", "pH", "SOC", "TN", "TP", "Clay", "NDVI"]
    mix = np.array([[.9, .1, 0], [-.7, .5, 0], [.1, .8, .2], [.2, .9, 0], [.1, .85, .1],
                    [0, .1, .9], [.2, -.1, .8], [-.6, .5, .3]])
    return pd.DataFrame(core @ mix.T + rng.normal(0, .45, (90, 8)), columns=names).round(3)


def draw(data):
    names, k = list(data.columns), 3
    Z = StandardScaler().fit_transform(data)
    model = PCA(k).fit(Z)
    loading = model.components_.T * np.sqrt(model.explained_variance_)
    corr = np.corrcoef(Z.T)
    fig, axes = canvas("Correlation structure and component loadings",
                       "Dot area = |r| below the diagonal; links = |loading| above 0.4",
                       (8.4, 5), ncols=2, width_ratios=[1.35, 1])
    left, right = axes
    n = len(names)
    row, col = np.tril_indices(n, -1)
    dots = left.scatter(col, row, s=np.abs(corr[row, col]) * 420, c=corr[row, col], cmap=DIV,
                        vmin=-1, vmax=1, edgecolor="white")
    for i, name in enumerate(names):
        left.text(i, i, name, ha="center", va="center", size=8.5, weight="bold")
    left.set(xlim=(-.6, n - .4), ylim=(n - .4, -.6), aspect="equal", xticks=[], yticks=[])
    bare(left)
    scale_bar(fig, dots, left, "Pearson r", location="bottom", shrink=.5)
    spots = np.linspace(1, n - 2, k)
    for j in range(k):
        for i in range(n):
            weight = loading[i, j]
            if abs(weight) > .4:
                shade = PALETTE[0] if weight > 0 else PALETTE[3]
                curve(right, (0, i), (1, spots[j]), (.6, i), color=shade, lw=abs(weight) * 4,
                      alpha=.55, solid_capstyle="round")
        share = model.explained_variance_ratio_[j]
        right.scatter(1, spots[j], s=240, color=INK, zorder=3)
        right.text(1.08, spots[j], f"PC{j + 1}\n{share:.0%}", va="center", size=9)
    right.scatter(np.zeros(n), range(n), s=36, color=MUTED, zorder=3)
    for i, name in enumerate(names):
        right.text(-.06, i, name, ha="right", va="center", size=8.5)
    right.set(xlim=(-.35, 1.35), ylim=(n - .4, -.6))
    right.axis("off")
    right.legend(handles=[Line2D([], [], color=PALETTE[0], lw=3, label="Positive"),
                          Line2D([], [], color=PALETTE[3], lw=3, label="Negative")],
                 loc="lower center", ncols=2, bbox_to_anchor=(.5, -.12))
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
