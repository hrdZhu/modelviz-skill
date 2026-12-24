"""K 距离拐点参数图

用排序后的 k 近邻距离曲线确定密度聚类的邻域半径。

数据列（data/data.csv，示例为模拟数据）：x, y
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from sklearn.neighbors import NearestNeighbors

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
    rng = np.random.default_rng(12)
    X = np.vstack([rng.normal((0, 0), .5, (120, 2)), rng.normal((4, 3), .6, (120, 2)),
                   rng.uniform(-3, 7, (24, 2))])
    return pd.DataFrame(X, columns=["x", "y"]).round(3)


def draw(data):
    k = 5
    distance = NearestNeighbors(n_neighbors=k + 1).fit(data).kneighbors(data)[0]
    curve_k = np.sort(distance[:, k])
    rank = np.arange(len(curve_k))
    chord = (rank / rank[-1]) - (curve_k - curve_k[0]) / (curve_k[-1] - curve_k[0])
    knee = chord.argmax()
    fig, ax = canvas(f"The knee suggests eps = {curve_k[knee]:.2f}",
                     f"Sorted distance to the {k}th nearest neighbour; grey lines show k = 2 to {k - 1}")
    for other in range(2, k):
        ax.plot(rank, np.sort(distance[:, other]), color="#C3CCD5", lw=1)
    ax.fill_between(rank[knee:], 0, curve_k[knee:], color=PALETTE[3], alpha=.14, lw=0)
    ax.plot(rank, curve_k, color=PALETTE[0], lw=2.2)
    ax.plot([0, knee, knee], [curve_k[knee], curve_k[knee], 0], color=INK, lw=1, ls="--")
    ax.scatter(knee, curve_k[knee], s=80, color=PALETTE[3], edgecolor="white", zorder=4)
    ax.annotate("sparse points,\nlikely noise", (len(rank) * .955, curve_k[-6]), (len(rank) * .66, curve_k[-1] * .8),
                arrowprops={"arrowstyle": "-", "color": MUTED}, color=MUTED)
    ax.set(xlabel="Samples sorted by distance", ylabel=f"{k}-NN distance", ylim=(0, None), xlim=(0, len(rank)))
    ax.grid(axis="y")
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
