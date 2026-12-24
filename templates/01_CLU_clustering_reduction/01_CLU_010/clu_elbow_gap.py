"""肘部法则与 Gap 统计量图

用簇内平方和拐点与 Gap 统计量共同确定聚类数。

数据列（data/data.csv，示例为模拟数据）：x, y
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from sklearn.cluster import KMeans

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
    rng = np.random.default_rng(10)
    X = np.vstack([rng.normal(c, .75, (50, 2)) for c in ((0, 0), (4, 0), (2, 4), (6, 4))])
    return pd.DataFrame(X, columns=["x", "y"]).round(3)


def draw(data):
    X, ks = data.to_numpy(float), np.arange(1, 9)
    rng = np.random.default_rng(0)

    def inertia(points):
        return np.array([KMeans(k, n_init=4, random_state=0).fit(points).inertia_ for k in ks])

    wss = inertia(X)
    null = np.log([inertia(rng.uniform(X.min(0), X.max(0), X.shape)) for _ in range(8)])
    gap, err = null.mean(0) - np.log(wss), null.std(0) * np.sqrt(1 + 1 / len(null))
    fits = np.flatnonzero(gap[:-1] >= gap[1:] - err[1:])
    best = ks[fits[0]] if len(fits) else ks[gap.argmax()]
    fig, (top, low) = canvas(f"Both criteria point to k = {best}",
                             "Within-cluster sum of squares and gap statistic (± 1 s.e.)",
                             (6, 5.6), nrows=2, sharex=True)
    top.plot(ks, wss, marker="o", color=PALETTE[0], mec="white", ms=8)
    low.errorbar(ks, gap, err, marker="o", color=PALETTE[2], mec="white", ms=8, capsize=0, elinewidth=1.4)
    for ax, y, label in ((top, wss, "Within-cluster SS"), (low, gap, "Gap statistic")):
        ax.axvline(best, color=PALETTE[3], lw=1, ls="--")
        ax.scatter(best, y[best - 1], s=190, facecolor="none", edgecolor=PALETTE[3], lw=1.8, zorder=4)
        ax.set_ylabel(label)
        ax.grid(axis="y")
    low.set_xlabel("Number of clusters k")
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
