"""Moran 散点图

用 Moran 散点图与置换检验评价全局空间自相关。

数据列（data/data.csv，示例为模拟数据）：unit, x, y, value
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from scipy import ndimage, stats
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


def canvas(title, subtitle="", size=(6.6, 4.6), mosaic=None, **grid):
    """Figure with a left-aligned headline; axes come from ``mosaic`` or ``subplots`` kwargs."""
    fig = plt.figure(figsize=size, layout="constrained")
    head = 0.66 / size[1]
    fig.get_layout_engine().set(rect=(0.012, 0.012, 0.976, 0.985 - head), w_pad=0.07, h_pad=0.07)
    fig.text(0.16 / size[0], 1 - 0.14 / size[1], title, size=13, weight="bold", va="top")
    fig.text(0.16 / size[0], 1 - 0.41 / size[1], subtitle, size=8.8, color=MUTED, va="top")
    return fig, fig.subplot_mosaic(mosaic, **grid) if mosaic else fig.subplots(**grid)


def demo_data():
    rng = np.random.default_rng(7)
    gy, gx = np.mgrid[0:9, 0:12]
    z = ndimage.gaussian_filter(rng.normal(size=(9, 12)), 1.1) * 9 + rng.normal(0, .8, (9, 12))
    return pd.DataFrame({"unit": [f"R{i + 1}" for i in range(108)], "x": gx.ravel() + rng.uniform(-.2, .2, 108), "y": gy.ravel() + rng.uniform(-.2, .2, 108), "value": 50 + 6 * z.ravel()}).round(3)


def draw(data):
    neighbours, P = 6, data[["x", "y"]].to_numpy()
    near = cdist(P, P).argsort(1)[:, 1:neighbours + 1]
    z = stats.zscore(data["value"].to_numpy())
    lag = z[near].mean(1)
    moran, rng = (z * lag).mean(), np.random.default_rng(0)
    null = np.array([(q * q[near].mean(1)).mean() for q in (rng.permutation(z) for _ in range(999))])
    p = (1 + (null >= moran).sum()) / 1000
    kind = np.where(z > 0, np.where(lag > 0, 0, 1), np.where(lag > 0, 2, 3))
    labels, colors = ["High–high", "High–low", "Low–high", "Low–low"], [PALETTE[3], PALETTE[1], PALETTE[7], PALETTE[0]]
    fig, (ax, side) = canvas(f"Similar values cluster in space (Moran's I = {moran:.2f})", f"Each region against the mean of its {neighbours} nearest neighbours; right: 999 random permutations, p = {p:.3f}", (9, 4.7), ncols=2, width_ratios=[1.35, 1])
    ax.axhline(0, color=MUTED, lw=.9)
    ax.axvline(0, color=MUTED, lw=.9)
    grid = np.array([z.min(), z.max()])
    ax.plot(grid, moran * grid, color=INK, lw=2)
    for k in range(4):
        ax.scatter(z[kind == k], lag[kind == k], s=34, color=colors[k], alpha=.8, edgecolor="white", lw=.7)
        ax.text(*[(.98, .97), (.98, .03), (.02, .97), (.02, .03)][k], f"{labels[k]}  {np.mean(kind == k):.0%}", transform=ax.transAxes, ha="right" if k < 2 else "left", va="top" if k in (0, 2) else "bottom", color=colors[k], weight="bold")
    for i in np.argsort(-np.abs(z - moran * lag) - np.abs(lag - moran * z))[:4]:
        ax.annotate(data["unit"][i], (z[i], lag[i]), (5, 4), textcoords="offset points", size=7.5)
    ax.margins(.12)
    ax.set(xlabel="Standardised value", ylabel="Spatial lag")
    side.hist(null, 32, color="#CBD5DE", rwidth=.92)
    side.axvline(moran, color=PALETTE[3], lw=2.2)
    side.text(moran, side.get_ylim()[1] * .97, "observed ", ha="right", va="top", color=PALETTE[3], weight="bold")
    side.set(xlabel="Moran's I under random order", ylabel="Permutations")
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
