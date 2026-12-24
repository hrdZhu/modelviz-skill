"""增强箱线图

用逐级对半的字母值盒展示大样本尾部分布。

数据列（data/data.csv，示例为模拟数据）：sector, return
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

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


def demo_data():
    rng = np.random.default_rng(14)
    rows = [[g, v] for g, df, m in (("Bank", 9, .4), ("Energy", 4, .1), ("Tech", 3, .8), ("Utility", 30, .3), ("Retail", 6, .2)) for v in m + rng.standard_t(df, 1500)]
    return pd.DataFrame(rows, columns=["sector", "return"]).round(3)


def draw(data):
    order = data.groupby("sector")["return"].agg(lambda v: v.quantile(.99) - v.quantile(.01)).sort_values().index
    fig, ax = canvas(f"{order[-1]} returns have the fattest tails", "Letter-value boxes: each lighter box covers half of the remaining data", (7, 4.8))
    for i, name in enumerate(order):
        value = data.loc[data["sector"] == name, "return"].to_numpy()
        depth = int(np.log2(len(value))) - 4
        for k in reversed(range(1, depth + 1)):
            tail = .5 ** (k + 1)
            low, high = np.quantile(value, [tail, 1 - tail])
            ax.add_patch(Rectangle((i - .38 * .8 ** (k - 1), low), .76 * .8 ** (k - 1), high - low, fc=SEQ(.92 - .8 * (k - 1) / depth), ec="white", lw=.8, zorder=10 - k))
        ax.plot([i - .38, i + .38], [np.median(value)] * 2, color=PALETTE[1], lw=2.4, zorder=12)
        edge = np.quantile(value, [.5 ** (depth + 1), 1 - .5 ** (depth + 1)])
        out = value[(value < edge[0]) | (value > edge[1])]
        ax.scatter(np.full(len(out), i), out, s=8, color=MUTED, alpha=.5, lw=0)
    ax.set(xticks=range(len(order)), xticklabels=order, ylabel="Daily return, %", ylim=tuple(np.quantile(data["return"], [.0005, .9995]) * 1.3))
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
