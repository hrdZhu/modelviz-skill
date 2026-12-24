"""金字塔对称条形图

用左右对称条形比较两组在各层级上的数量结构。

数据列（data/data.csv，示例为模拟数据）：age, male, female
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
    ages = [f"{a}-{a + 9}" for a in range(0, 80, 10)] + ["80+"]
    return pd.DataFrame({"age": ages, "male": [6.1, 5.8, 6.3, 7.4, 7.9, 7.2, 5.6, 3.1, 1.2], "female": [5.6, 5.4, 6.0, 7.3, 7.8, 7.3, 6.0, 3.8, 2.0]})


def draw(data):
    y, top = np.arange(len(data)), data[["male", "female"]].to_numpy().max()
    fig, axes = canvas("The population is ageing, women more so", "Share of total population by age band, %", (7, 4.8),
                       ncols=2, sharey=True)
    for ax, name, color in zip(axes, ("male", "female"), (PALETTE[0], PALETTE[3])):
        lead = data[name] >= data[["male", "female"]].max(axis=1)
        ax.barh(y, data[name], height=.74, color=color, alpha=.55)
        ax.barh(y[lead], data[name][lead], height=.74, color=color)
        for i, v in enumerate(data[name]):
            ax.text(v + .15, i, f"{v:.1f}", ha="right" if name == "male" else "left", va="center", size=8)
        ax.set(xlim=(0, top * 1.18), xticks=[], yticks=[])
        ax.set_title(f"{name.capitalize()}  {data[name].sum():.1f}%", loc="right" if name == "male" else "left", weight="bold", size=10)
        bare(ax)
    axes[0].invert_xaxis()
    for i, age in enumerate(data["age"]):
        axes[1].text(-.03, i, age, transform=axes[1].get_yaxis_transform(), ha="right", va="center", size=8.5, color=MUTED)
    axes[0].set_box_aspect(1.25)
    axes[1].set_box_aspect(1.25)
    fig.get_layout_engine().set(w_pad=.22)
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
