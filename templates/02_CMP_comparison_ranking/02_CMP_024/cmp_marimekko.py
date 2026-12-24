"""不等宽堆叠图

用列宽和分段高度同时展示总量份额与内部构成。

数据列（data/data.csv，示例为模拟数据）：region, sector, value
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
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
    rng = np.random.default_rng(8)
    rows = [[r, k, s * v] for r, s in zip(["East", "South", "North", "West", "Northeast"], (38, 24, 17, 13, 8))
            for k, v in zip(["Agriculture", "Industry", "Services"], rng.dirichlet((2, 5, 6)))]
    return pd.DataFrame(rows, columns=["region", "sector", "value"]).round(3)


def draw(data):
    wide = data.pivot(index="region", columns="sector", values="value")
    wide = wide.loc[wide.sum(axis=1).sort_values(ascending=False).index]
    width = wide.sum(axis=1) / wide.to_numpy().sum()
    left = width.cumsum() - width
    fig, ax = canvas("Scale and structure of regional output", "Column width = regional share of total; height = sector share", (7.2, 4.8))
    for region in wide.index:
        base = 0
        for k, sector in enumerate(wide):
            share = wide.loc[region, sector] / wide.loc[region].sum()
            ax.add_patch(Rectangle((left[region], base), width[region], share, fc=PALETTE[[2, 0, 1][k]], ec="white", lw=2.5))
            if share > .07:
                ax.text(left[region] + width[region] / 2, base + share / 2, f"{share:.0%}", ha="center", va="center",
                        color=INK if k == 2 else "white", size=8.5)
            base += share
        ax.text(left[region] + width[region] / 2, 1.02, f"{region}\n{width[region]:.0%}", ha="center", size=8.5)
    first = wide.loc[wide.index[0]] / wide.iloc[0].sum()
    for sector, y in (first.cumsum() - first / 2).items():
        ax.text(-.015, y, sector, ha="right", va="center", weight="bold")
    ax.set(xlim=(0, 1), ylim=(0, 1.12), xticks=[], yticks=[])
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
