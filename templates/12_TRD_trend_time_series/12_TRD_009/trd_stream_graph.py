"""主题河流图

用中心对称的流动面积展示多类别构成随时间的消长。

数据列（data/data.csv，示例为模拟数据）：year, Remote sensing, Statistics, Machine learning, Deep learning, Optimisation, Networks, Policy
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from scipy import ndimage
from scipy.interpolate import PchipInterpolator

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
    rng = np.random.default_rng(8)
    t = np.arange(2000, 2025)
    topics = {"Remote sensing": (2006, 7, 60), "Statistics": (2003, 8, 70), "Machine learning": (2017, 5, 120), "Deep learning": (2022, 4, 190), "Optimisation": (2012, 8, 55), "Networks": (2014, 5, 48), "Policy": (2010, 12, 35)}
    return pd.DataFrame({"year": t} | {k: h * np.exp(-((t - c) / w) ** 2 / 1.6) + 6 + rng.uniform(0, 5, 25) for k, (c, w, h) in topics.items()}).round(2)


def draw(data):
    x, topics = data["year"].to_numpy(float), data.drop(columns="year")
    order = topics.apply(lambda v: np.average(x, weights=v)).sort_values().index
    inside = [*order[::2], *order[1::2][::-1]]  # early topics outside, late ones near the centre
    grid = np.linspace(x[0], x[-1], 400)
    Y = np.array([PchipInterpolator(x, ndimage.gaussian_filter1d(topics[c], .8))(grid) for c in inside])
    edge = np.vstack([np.zeros(400), Y.cumsum(0)]) - Y.sum(0) / 2
    last = topics.iloc[-1] / topics.iloc[-1].sum()
    fig, ax = canvas(f"{last.idxmax()} now accounts for {last.max():.0%} of papers", "Band thickness = papers per year; ribbons are centred, so compare thickness rather than height", (8.8, 4.8))
    for i, c in enumerate(inside):
        shade = PALETTE[list(topics.columns).index(c)]
        ax.fill_between(grid, edge[i], edge[i + 1], color=shade, alpha=.9, edgecolor="white", lw=1.2)
        window = np.convolve(Y[i], np.ones(60) / 60, "valid")
        k = window.argmax() + 30
        if Y[i, k] > .07 * Y.sum(0).max():
            ax.text(grid[k], edge[i:i + 2, k].mean(), c, ha="center", va="center", color="white", weight="bold", size=8 + 3 * Y[i, k] / Y.max())
        else:
            ax.text(grid[-1] + .3, edge[i:i + 2, -1].mean(), c, va="center", size=8.5)
    top = np.abs(edge).max()
    ax.plot([x[0] - .7] * 2, [-50, 50], color=INK, lw=2)
    ax.text(x[0] - .9, 0, "100 papers", rotation=90, ha="right", va="center", size=8.5)
    ax.set(xlim=(x[0] - 1.8, x[-1] + .3), ylim=(-top * 1.03, top * 1.03), yticks=[], xticks=np.arange(x[0], x[-1] + 1, 4))
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x")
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
