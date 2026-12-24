"""交互作用气泡图

用交互作用气泡矩阵展示成对因子组合的增强或抑制效应。

数据列（data/data.csv，示例为模拟数据）：Rain, Temp, Slope, Soil, Roads, GDP, Forest, target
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
from matplotlib.patches import FancyBboxPatch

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
    rng = np.random.default_rng(12)
    names = ["Rain", "Temp", "Slope", "Soil", "Roads", "GDP", "Forest"]
    X = rng.uniform(0, 1, (900, 7))
    y = 1.6 * X[:, 0] + np.sin(3 * X[:, 1]) + 2 * (X[:, 0] - .5) * (X[:, 5] - .5) * 3 + .8 * X[:, 6] - .5 * X[:, 2] + rng.normal(0, .5, 900)
    return pd.DataFrame(X, columns=names).assign(target=y).round(4)


def draw(data):
    y, names = data["target"], [c for c in data if c != "target"]
    zone = {c: pd.qcut(data[c], 5, labels=False) for c in names}
    # geodetector q: share of variance explained by a (crossed) stratification
    q = lambda keys: 1 - y.groupby(keys).transform(lambda v: v - v.mean()).pow(2).sum() / ((y - y.mean()) ** 2).sum()
    single = {c: q(zone[c]) for c in names}
    names.sort(key=single.get, reverse=True)
    pair = {(a, b): q([zone[a], zone[b]]) for a, b in combinations(names, 2)}
    gain = {k: v - single[k[0]] - single[k[1]] for k, v in pair.items()}
    top, n, peak = max(pair, key=pair.get), len(names), max(pair.values())
    fig, ax = canvas(f"{top[0]} with {top[1]} explains the most variance (q = {peak:.2f})", "Bubble = q of the crossed factors, colour = gain over the sum of single effects; diagonal = single factor q", (7.2, 5.9))
    limit = max(map(abs, gain.values()))
    for (a, b), v in pair.items():
        i, j, shade = names.index(b), names.index(a), DIV(gain[a, b] / limit / 2 + .5)
        ax.scatter(j, i, s=260 + 1300 * v / peak, color=shade, edgecolor=INK if gain[a, b] > 0 else "none", lw=1.1)
        ax.text(j, i, f"{v:.2f}", ha="center", va="center", size=8, color=ink_on(shade))
    for i, c in enumerate(names):
        ax.add_patch(FancyBboxPatch((i - .4, i - .3), .8, .6, boxstyle="round,pad=0,rounding_size=.1", fc="#EEF2F5", ec="none"))
        ax.text(i, i, f"{c}\n{single[c]:.2f}", ha="center", va="center", weight="bold", size=8.5)
    ax.set(xlim=(-.55, n - .45), ylim=(n - .45, -.55), xticks=[], yticks=[], aspect="equal")
    bare(ax)
    ax.text(n - .5, .2, "Black outline: non-linear enhancement\nq(A∩B) > q(A) + q(B)", ha="right", va="center", size=8.5, color=MUTED)
    scale_bar(fig, plt.cm.ScalarMappable(Normalize(-limit, limit), DIV), ax, "q(A∩B) − q(A) − q(B)")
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
