"""环状条形图

用环状条形图在极坐标中比较多类别数值大小和排序。

数据列（data/data.csv，示例为模拟数据）：category, value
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
    names = ["Hydro", "Wind", "Solar", "Nuclear", "Biomass", "Tidal", "Geothermal", "Coal", "Gas", "Oil"]
    return pd.DataFrame({"category": names, "value": [86, 74, 69, 58, 47, 41, 36, 29, 22, 15]})


def draw(data):
    data = data.sort_values("value").reset_index(drop=True)
    top = data["value"].max()
    fig, ax = canvas("Hydro and wind lead the composite score",
                     "Bar length is proportional to the score; a full sweep of 270° equals the maximum",
                     (5.8, 5.8), subplot_kw={"projection": "polar"})
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    radius = np.arange(len(data)) + 4
    sweep = data["value"] / top * 1.5 * np.pi
    ax.barh(radius, 1.5 * np.pi, height=.62, color=HAIR, alpha=.6)
    color = np.where(data["value"].rank(ascending=False) <= 3, PALETTE[0], "#9DB9D2")
    ax.barh(radius, sweep, height=.62, color=color)
    ax.scatter(sweep, radius, s=46, color=color, edgecolor="white", zorder=3)
    for r, name, value, end in zip(radius, data["category"], data["value"], sweep):
        ax.text(-.03, r, f"{name}  ", ha="right", va="center", size=8.5)
        ax.text(end + .32 / r + .05, r, f"{value:g}", ha="center", va="center", size=8, weight="bold")
    ax.set_ylim(0, radius[-1] + .8)
    ax.axis("off")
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
