"""UpSet 集合交集图

用矩阵点线和条形展示四个以上集合的交集规模。

数据列（data/data.csv，示例为模拟数据）：RNA-seq, ChIP-seq, ATAC, Proteome, GWAS
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager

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
    rng = np.random.default_rng(10)
    base = rng.normal(size=(500, 1))
    hit = base * .7 + rng.normal(size=(500, 5)) > np.array([.5, .8, .3, 1.1, .9])
    return pd.DataFrame(hit.astype(int), columns=["RNA-seq", "ChIP-seq", "ATAC", "Proteome", "GWAS"])


def draw(data):
    size = data.sum().sort_values()
    sets = size.index
    combo = data[sets][data.sum(axis=1) > 0].value_counts().head(16)
    keys = np.array(combo.index.tolist())
    whole = keys.sum(1) == len(sets)
    fig, ax = canvas(f"{int(data.all(axis=1).sum())} genes are supported by all {len(sets)} assays", "Sizes of the 16 largest exclusive intersections; left bars give set totals", (8.4, 5), mosaic=".b;sm", width_ratios=[1, 3.6], height_ratios=[1.7, 1])
    x = np.arange(len(combo))
    color = np.where(whole, PALETTE[1], np.where(keys.sum(1) == 1, "#B9C6D1", PALETTE[0]))
    ax["b"].bar(x, combo, width=.62, color=color)
    for i, v in enumerate(combo):
        ax["b"].text(i, v + combo.max() * .015, v, ha="center", size=8.5)
    ax["b"].set(xticks=[], xlim=(-.6, len(x) - .4), ylabel="Intersection size")
    for j in range(len(sets)):
        if j % 2 == 0:
            ax["m"].axhspan(j - .5, j + .5, color="#F5F7F9", lw=0)
    for i, key in enumerate(keys):
        on = np.flatnonzero(key)
        ax["m"].scatter([i] * len(sets), range(len(sets)), s=52, color="#DDE3E8")
        ax["m"].plot([i, i], [on.min(), on.max()], color=color[i], lw=2.4)
        ax["m"].scatter([i] * len(on), on, s=62, color=color[i], zorder=3)
    ax["m"].set(xticks=[], yticks=range(len(sets)), yticklabels=sets, xlim=(-.6, len(x) - .4), ylim=(-.5, len(sets) - .5))
    bare(ax["m"])
    ax["s"].barh(range(len(sets)), size, height=.56, color=INK)
    ax["s"].invert_xaxis()
    ax["s"].set(yticks=[], ylim=(-.5, len(sets) - .5), xlabel="Set size")
    ax["s"].spines["left"].set_visible(False)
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
