"""多模型多指标评分矩阵图

用点阵矩阵与综合名次汇总多模型在多项误差指标上的表现。

数据列（data/data.csv，示例为模拟数据）：model, actual, predicted
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import r2_score
from sklearn.svm import SVR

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


def bare(ax):
    """Hide the frame and tick marks but keep tick labels."""
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)


def demo_data():
    rng = np.random.default_rng(30)
    rows = []
    for m, s in (("Linear", 7), ("Lasso", 6.8), ("SVR", 5.2), ("KNN", 6), ("Forest", 4.1), ("Boosting", 3.3), ("MLP", 4.6), ("Stacking", 3.1)):
        y = rng.normal(60, 15, 150)
        rows += [[m, a, p] for a, p in zip(y, y + rng.normal(rng.normal(0, .8), s, 150))]
    return pd.DataFrame(rows, columns=["model", "actual", "predicted"]).round(3)


def draw(data):
    rows = {}
    for name, d in data.groupby("model", sort=False):
        e = d["predicted"] - d["actual"]
        rows[name] = {"R²": r2_score(d["actual"], d["predicted"]), "RMSE": np.sqrt((e ** 2).mean()), "MAE": e.abs().mean(), "MAPE %": (e / d["actual"]).abs().mean() * 100, "|Bias|": abs(e.mean())}
    table = pd.DataFrame(rows).T
    rank = table.rank()
    rank["R²"] = table["R²"].rank(ascending=False)
    order = rank.mean(axis=1).sort_values().index
    table, rank, n = table.loc[order], rank.loc[order], len(order)
    fig, ax = canvas(f"{order[0]} has the best average rank", "Dot area and shade = rank within each metric (large and dark = best); numbers give the score", (7.6, 5))
    for j, metric in enumerate(table):
        q = (n - rank[metric]) / (n - 1)
        ax.scatter([j] * n, range(n), s=90 + 620 * q, c=q, cmap=SEQ, vmin=-.15, vmax=1.05, lw=0)
        for i, v in enumerate(table[metric]):
            ax.text(j + .27, i, f"{v:.2f}", va="center", size=8.5, weight="bold" if rank[metric].iloc[i] == 1 else "normal")
    mean = rank.mean(axis=1)
    for i, v in enumerate(mean):
        ax.barh(i, (n + 1 - v) / n * .9, left=table.shape[1] + .1, height=.42, color=PALETTE[1] if i == 0 else "#CBD5DE")
        ax.text(table.shape[1] + .16, i, f"{v:.1f}", va="center", size=8.5, weight="bold")
    ax.hlines(np.arange(n - 1) + .5, -.4, table.shape[1] + 1.05, color=HAIR, lw=.8)
    ax.set(xticks=[*range(table.shape[1]), table.shape[1] + .5], xticklabels=[*table.columns, "Mean rank"], yticks=range(n), yticklabels=order, ylim=(n - .5, -.5), xlim=(-.4, table.shape[1] + 1.05))
    ax.xaxis.tick_top()
    bare(ax)
    ax.tick_params(labelcolor=INK)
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
