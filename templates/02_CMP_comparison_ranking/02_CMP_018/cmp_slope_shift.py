"""斜率对比图

用两端标注的斜线展示多个对象在两个时点间的数值升降。

数据列（data/data.csv，示例为模拟数据）：item, 2015, 2025
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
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
    return pd.DataFrame({"item": ["Port", "Rail", "Road", "Air", "Pipeline", "Canal"],
                         "2015": [42.0, 31.5, 27.0, 18.2, 12.4, 8.1], "2025": [38.5, 41.8, 24.1, 29.6, 14.9, 5.2]})


def draw(data):
    first, last = data.columns[1:3]
    change = data[last] / data[first] - 1
    star = change.idxmax()
    fig, ax = canvas(f"{data['item'][star]} grew fastest, up {change[star]:.0%}", "Freight share by mode, %", (5.4, 5.6))
    for i, row in data.iterrows():
        color = PALETTE[0] if i == star else PALETTE[3] if change[i] < -.2 else "#AEB9C4"
        strong = color != "#AEB9C4"
        ax.plot([0, 1], [row[first], row[last]], color=color, lw=2.8 if strong else 1.6, marker="o", ms=7, mec="white")
        weight = "bold" if strong else "normal"
        ax.text(-.05, row[first], f"{row['item']}  {row[first]:.1f}", ha="right", va="center", weight=weight)
        ax.text(1.05, row[last], f"{row[last]:.1f}  ({change[i]:+.0%})", va="center", weight=weight)
    ax.vlines([0, 1], *ax.get_ylim(), color=HAIR, zorder=0)
    ax.set(xlim=(-.55, 1.55), xticks=[0, 1], xticklabels=[first, last], yticks=[])
    ax.xaxis.tick_top()
    ax.tick_params(axis="x", labelsize=11, labelcolor=INK)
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
