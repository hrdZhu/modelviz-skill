"""指派问题矩阵图

在成本矩阵上标注最优指派结果与总成本。

数据列（data/data.csv，示例为模拟数据）：Task 1, Task 2, Task 3, Task 4, Task 5, Task 6, Task 7, Task 8, worker
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from scipy.optimize import linear_sum_assignment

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


def bare(ax):
    """Hide the frame and tick marks but keep tick labels."""
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)


def demo_data():
    rng = np.random.default_rng(18)
    return pd.DataFrame(rng.integers(8, 60, (8, 8)), columns=[f"Task {i + 1}" for i in range(8)]).assign(worker=["Ana", "Bo", "Chen", "Dev", "Eli", "Fay", "Gao", "Hana"])


def draw(data):
    cost = data.set_index("worker")
    C = cost.to_numpy(float)
    row, col = linear_sum_assignment(C)
    left, greedy = set(range(C.shape[1])), 0
    for i in range(len(C)):
        j = min(left, key=lambda k: C[i, k])
        greedy += C[i, j]
        left.remove(j)
    best = C[row, col].sum()
    fig, ax = canvas(f"Optimal assignment costs {best:.0f} hours", f"Hungarian method; first-come greedy choice would cost {greedy:.0f}", (6.6, 5.6))
    faint = LinearSegmentedColormap.from_list("faint", ["#F2F6F9", "#B7CBDB"])
    ax.imshow(C, cmap=faint)
    for (i, j), v in np.ndenumerate(C):
        ax.text(j, i, f"{v:.0f}", ha="center", va="center", color=MUTED, zorder=2)
    for i, j in zip(row, col):
        ax.scatter(j, i, s=640, color=PALETTE[1], edgecolor="white", lw=2, zorder=3)
        ax.text(j, i, f"{C[i, j]:.0f}", ha="center", va="center", weight="bold", zorder=4)
        ax.plot([-.5, j], [i, i], color=PALETTE[1], lw=1, alpha=.6, zorder=2)
        ax.plot([j, j], [-.5, i], color=PALETTE[1], lw=1, alpha=.6, zorder=2)
    ax.set(xticks=range(C.shape[1]), xticklabels=cost.columns, yticks=range(len(C)), yticklabels=cost.index)
    ax.xaxis.tick_top()
    ax.tick_params(labelcolor=INK)
    bare(ax)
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
