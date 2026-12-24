"""熵权法权重图

用信息熵、差异系数和权重展示熵权法客观赋权过程。

数据列（data/data.csv，示例为模拟数据）：PM2.5, Green ratio, GDP, Water use, Hospital beds, Patents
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


def panel(ax, text):
    ax.set_title(text, loc="left", size=9.5, weight="bold", pad=7)


def demo_data():
    rng = np.random.default_rng(5)
    return pd.DataFrame({"PM2.5": rng.lognormal(3.5, .5, 25), "Green ratio": rng.normal(38, 4, 25), "GDP": rng.lognormal(4, .9, 25),
                         "Water use": rng.gamma(4, 20, 25), "Hospital beds": rng.normal(60, 9, 25), "Patents": rng.lognormal(2, 1.2, 25)}).round(2)


def draw(data):
    unit = (data - data.min()) / (data.max() - data.min()) + 1e-4
    share = unit / unit.sum()
    entropy = -(share * np.log(share)).sum() / np.log(len(data))
    weight = ((1 - entropy) / (1 - entropy).sum()).sort_values()
    fig, axes = canvas(f"{weight.index[-1]} separates the cities most", "Entropy weighting: spread of scaled values, information entropy, resulting weight",
                       (8.6, 4.4), ncols=3, sharey=True, width_ratios=[1.6, .9, 1])
    rng, y = np.random.default_rng(0), np.arange(len(weight))
    for i, name in enumerate(weight.index):
        axes[0].scatter(unit[name], i + rng.uniform(-.2, .2, len(unit)), s=18, color=PALETTE[0], alpha=.55, lw=0)
        axes[0].plot([unit[name].median()] * 2, [i - .33, i + .33], color=INK, lw=2)
    axes[1].hlines(y, entropy[weight.index].min() - .03, 1, color=HAIR, lw=5)
    axes[1].scatter(entropy[weight.index], y, s=60, color=PALETTE[1], zorder=3)
    axes[2].barh(y, weight, height=.6, color=PALETTE[2])
    for i, v in enumerate(weight):
        axes[2].text(v + .01, i, f"{v:.1%}", va="center", weight="bold")
    axes[0].set(yticks=y, yticklabels=weight.index)
    axes[2].set_xlim(0, weight.max() * 1.3)
    for ax, title in zip(axes, ("Scaled values", "Entropy", "Weight")):
        panel(ax, title)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0, labelcolor=INK)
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
