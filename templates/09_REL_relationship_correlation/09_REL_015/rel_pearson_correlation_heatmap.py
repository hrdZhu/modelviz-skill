"""Pearson相关性热图

用 Pearson 相关性热图展示多变量线性相关强度和方向。

数据列（data/data.csv，示例为模拟数据）：GDP, Income, Energy, CO2, Transit, Density, Green area, PM2.5, Education, Health
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import Ellipse, Rectangle
from scipy import stats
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


def demo_data():
    rng = np.random.default_rng(15)
    f = rng.normal(size=(120, 3))
    names = ["GDP", "Income", "Energy", "CO2", "Transit", "Density", "Green area", "PM2.5", "Education", "Health"]
    return pd.DataFrame(f @ np.array([[1, 1, .8, .7, .2, .2, -.1, .3, .7, .6], [0, -.2, .5, .7, -.6, 0, -.8, .9, -.2, -.5], [.1, 0, 0, .1, .8, 1, -.5, .2, .2, .1]]) + rng.normal(0, .5, (120, 10)), columns=names).round(4)


def draw(data):
    R = data.corr()
    order = hierarchy.leaves_list(hierarchy.linkage(squareform(1 - R.to_numpy(), checks=False), "average", optimal_ordering=True))
    R, n = R.iloc[order, order], len(R)
    off = np.tril(R.to_numpy(), -1)
    hi, lo = np.unravel_index(off.argmax(), off.shape), np.unravel_index(off.argmin(), off.shape)
    fig, ax = canvas(f"{R.index[hi[0]]} and {R.index[hi[1]]} move together; {R.index[lo[0]]} opposes {R.index[lo[1]]}", f"Pearson r ordered by similarity; ellipse shape and tilt show the relation (n = {len(data)}); * p < 0.05", (7.2, 6.2))
    for (i, j), r in np.ndenumerate(R.to_numpy()):
        shade = DIV((r + 1) / 2)
        if i < j:
            ax.add_patch(Ellipse((j, i), .92 * np.sqrt(1 + abs(r)) / np.sqrt(2), .92 * np.sqrt(max(1 - abs(r), .02)) / np.sqrt(2), angle=-45 if r > 0 else 45, fc=shade, lw=0))
        elif i > j:
            p = stats.pearsonr(data[R.index[i]], data[R.index[j]])[1]
            ax.add_patch(Rectangle((j - .5, i - .5), 1, 1, fc=shade, ec="white", lw=1.6))
            ax.text(j, i, f"{r:.2f}{'*' if p < .05 else ''}", ha="center", va="center", size=8.2, color=ink_on(shade))
        else:
            ax.text(i, i, R.index[i], ha="center", va="center", weight="bold", size=8)
    ax.set(xlim=(-.55, n - .45), ylim=(n - .45, -.55), xticks=[], yticks=[], aspect="equal")
    bare(ax)
    scale_bar(fig, plt.cm.ScalarMappable(Normalize(-1, 1), DIV), ax, "Pearson r")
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
