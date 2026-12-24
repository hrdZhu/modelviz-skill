"""MDS 多维标度与应力诊断图

用多维标度还原距离矩阵的二维布局，并用 Shepard 图检查还原质量。

数据列（data/data.csv，示例为模拟数据）：S01, S02, S03, S04, S05, S06, S07, S08, S09, S10, S11, S12, S13, S14, sample
替换数据时保持列名，或在 draw() 开头重命名。
"""
from itertools import combinations
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from scipy.spatial.distance import cdist, pdist, squareform
from sklearn.manifold import MDS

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


def panel(ax, text):
    ax.set_title(text, loc="left", size=9.5, weight="bold", pad=7)


def demo_data():
    rng = np.random.default_rng(6)
    xyz = np.c_[rng.uniform(0, 10, (14, 2)), rng.uniform(0, 3, 14)]
    matrix = squareform(pdist(xyz)) * 100
    names = [f"S{i + 1:02d}" for i in range(14)]
    return pd.DataFrame(matrix, columns=names).round(1).assign(sample=names)


def draw(data):
    names = data["sample"].tolist()
    target = data[names].to_numpy(float)
    u = np.eye(len(names)) - 1 / len(names)
    values, vectors = np.linalg.eigh(-.5 * u @ target ** 2 @ u)
    xy = vectors[:, -2:] * np.sqrt(np.maximum(values[-2:], 0))
    for _ in range(300):  # SMACOF updates
        gap = cdist(xy, xy) + np.eye(len(names))
        ratio = -target / gap
        np.fill_diagonal(ratio, 0)
        np.fill_diagonal(ratio, -ratio.sum(1))
        xy = ratio @ xy / len(names)
    wanted, got = squareform(target, checks=False), pdist(xy)
    stress = np.sqrt(((wanted - got) ** 2).sum() / (wanted ** 2).sum())
    fig, (left, right) = canvas("Two dimensions recover the distance matrix",
                                f"Metric MDS, normalised stress = {stress:.3f}", (8.2, 4.4), ncols=2)
    for i, j in combinations(range(len(names)), 2):
        if target[i, j] < np.quantile(wanted, .22):
            left.plot(*xy[[i, j]].T, color=HAIR, lw=1.4, zorder=0)
    left.scatter(*xy.T, s=70, color=PALETTE[0], edgecolor="white")
    for name, (x, y) in zip(names, xy):
        left.annotate(name, (x, y), (6, 5), textcoords="offset points", size=8)
    panel(left, "Configuration")
    left.set(xlabel="Dimension 1", ylabel="Dimension 2", aspect="equal")
    limit = [0, max(wanted.max(), got.max()) * 1.05]
    right.plot(limit, limit, color=MUTED, lw=1, ls="--")
    right.scatter(wanted, got, s=16, color=PALETTE[1], alpha=.75)
    panel(right, "Shepard diagram")
    right.set(xlabel="Original distance", ylabel="Distance in 2-D")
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
