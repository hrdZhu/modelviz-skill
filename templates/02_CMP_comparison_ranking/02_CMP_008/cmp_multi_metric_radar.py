"""多指标雷达对比图

用雷达图比较多个对象在多指标维度上的综合表现。

数据列（data/data.csv，示例为模拟数据）：metric, Plan A, Plan B, Plan C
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


def demo_data():
    metric = ["Cost", "Safety", "Capacity", "Speed", "Comfort", "Emission", "Reliability"]
    return pd.DataFrame({"metric": metric, "Plan A": [.82, .55, .64, .71, .48, .60, .75],
                         "Plan B": [.45, .88, .72, .58, .83, .79, .66], "Plan C": [.66, .62, .90, .86, .57, .38, .52]})


def draw(data):
    plans = data.columns[1:]
    angle = np.linspace(0, 2 * np.pi, len(data), endpoint=False)
    loop = np.r_[angle, angle[0]]
    fig, axes = canvas("Each plan trades different strengths",
                       "Normalised indicators, 1 = best; grey outlines repeat the other plans", (9, 4),
                       ncols=len(plans), subplot_kw={"projection": "polar"})
    for i, (ax, plan) in enumerate(zip(axes, plans)):
        ax.set_theta_zero_location("N")
        ax.set_theta_direction(-1)
        for level in (.25, .5, .75, 1):
            ax.plot(loop, [level] * len(loop), color=HAIR, lw=.9)
        ax.vlines(angle, 0, 1, color=HAIR, lw=.9)
        for other in plans.drop(plan):
            ax.plot(loop, np.r_[data[other], data[other][0]], color="#B9C3CC", lw=1)
        value = np.r_[data[plan], data[plan][0]]
        ax.fill(loop, value, color=PALETTE[i], alpha=.2)
        ax.plot(loop, value, color=PALETTE[i], lw=2.2, marker="o", ms=5, mec="white")
        ax.set(xticks=angle, xticklabels=data["metric"], yticks=[], ylim=(0, 1.02))
        ax.tick_params(axis="x", labelsize=8, pad=2)
        ax.spines["polar"].set_visible(False)
        ax.grid(False)
        ax.set_title(f"{plan} · mean {data[plan].mean():.2f}", size=10, weight="bold", pad=14)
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
