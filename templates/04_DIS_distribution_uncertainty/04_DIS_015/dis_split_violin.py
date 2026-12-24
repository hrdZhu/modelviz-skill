"""分半小提琴图

在同一位置左右对置两组密度，直接比较每个类别内的差异。

数据列（data/data.csv，示例为模拟数据）：organ, group, value
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.patches import Patch
from scipy import stats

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


def stars(p):
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""


def demo_data():
    rng = np.random.default_rng(15)
    rows = [[c, g, rng.normal(m + d * (g == "Treated"), 4)] for c, m, d in (("Leaf", 30, 5), ("Stem", 26, 1), ("Root", 22, 8), ("Fruit", 35, 3)) for g in ("Control", "Treated") for _ in range(70)]
    return pd.DataFrame(rows, columns=["organ", "group", "value"]).round(2)


def draw(data):
    cats, groups = data["organ"].unique(), data["group"].unique()
    fig, ax = canvas("Roots respond most strongly to treatment", "Half violins by group; inner lines = quartiles; d = Cohen's effect size", (7, 4.6))
    grid = np.linspace(data["value"].min() - 3, data["value"].max() + 3, 300)
    for i, cat in enumerate(cats):
        pair = [data.query("organ == @cat and group == @g")["value"].to_numpy() for g in groups]
        for side, value, color in zip((-1, 1), pair, (MUTED, PALETTE[2])):
            d = stats.gaussian_kde(value)
            peak = d(grid).max()
            ax.fill_betweenx(grid, i, i + side * .42 * d(grid) / peak, color=color, alpha=.5, lw=0)
            for q, w in zip(np.percentile(value, [25, 50, 75]), (1, 2.6, 1)):
                ax.plot([i, i + side * .42 * d(q)[0] / peak], [q, q], color="white" if w == 1 else INK, lw=w)
        effect = (pair[1].mean() - pair[0].mean()) / np.sqrt((pair[0].var(ddof=1) + pair[1].var(ddof=1)) / 2)
        ax.text(i, grid[-1], f"d = {effect:.2f}{stars(stats.ttest_ind(*pair).pvalue)}", ha="center", weight="bold", size=8.5)
    ax.set(xticks=range(len(cats)), xticklabels=cats, ylabel="Dry mass, g", ylim=(grid[0], grid[-1] * 1.04))
    ax.legend(handles=[Patch(color=c, alpha=.6, label=g) for c, g in zip((MUTED, PALETTE[2]), groups)], loc="lower left", ncols=2)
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
