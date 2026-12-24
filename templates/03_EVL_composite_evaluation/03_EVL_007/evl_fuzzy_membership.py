"""模糊隶属函数图

用隶属函数曲线展示指标值对各评价等级的隶属程度。

数据列（data/data.csv，示例为模拟数据）：grade, left, peak_low, peak_high, right, observed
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
    return pd.DataFrame({"grade": ["Excellent", "Good", "Fair", "Poor"], "left": [0, 25, 60, 100], "peak_low": [0, 50, 85, 150],
                         "peak_high": [25, 60, 100, 200], "right": [50, 85, 150, 200], "observed": [78, 78, 78, 78]})


def draw(data):
    x, seen = np.linspace(data["left"].min(), data["right"].max(), 600), data["observed"].iloc[0]
    fig, ax = canvas(f"A reading of {seen} sits between 'Good' and 'Fair'", "Trapezoidal membership functions for the air-quality index", (7.2, 4.2))
    colors = [PALETTE[2], PALETTE[0], PALETTE[1], PALETTE[3]]
    for i, row in enumerate(data.itertuples()):
        nodes, height = [row.left, row.peak_low, row.peak_high, row.right], [0, 1, 1, 0]
        if row.left == row.peak_low:
            nodes, height = nodes[1:], height[1:]
        if row.right == row.peak_high:
            nodes, height = nodes[:-1], height[:-1]
        mu = np.interp(x, nodes, height, left=0 if len(nodes) == 4 or height[0] == 0 else 1, right=0 if height[-1] == 0 else 1)
        ax.fill_between(x, mu, color=colors[i], alpha=.13, lw=0)
        ax.plot(x, mu, color=colors[i], lw=2.2)
        ax.text((row.peak_low + row.peak_high) / 2, 1.04, row.grade, ha="center", weight="bold", color=colors[i])
        level = np.interp(seen, x, mu)
        if level > 0:
            ax.plot([seen, x[-1]], [level] * 2, color=colors[i], lw=1, ls=":")
            ax.scatter(seen, level, s=60, color=colors[i], edgecolor="white", zorder=4)
            ax.text(x[-1], level + .015, f"μ = {level:.2f}", ha="right")
    ax.axvline(seen, color=INK, lw=1, ls="--")
    ax.set(xlim=(x[0], x[-1]), ylim=(0, 1.12), xlabel="Indicator value", ylabel="Membership degree")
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
