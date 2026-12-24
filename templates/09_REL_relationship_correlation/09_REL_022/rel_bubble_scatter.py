"""多维气泡散点图

用位置、面积和颜色同时表达四个变量之间的关系。

数据列（data/data.csv，示例为模拟数据）：unit, region, income, life_expectancy, population
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.lines import Line2D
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


def demo_data():
    rng = np.random.default_rng(22)
    out = []
    for g, m, n in (("Africa", 3.3, 14), ("Asia", 3.95, 14), ("Europe", 4.5, 13), ("Americas", 4.15, 11)):
        x = rng.normal(m, .28, n)
        for k, v in enumerate(x):
            out.append([f"{g[:2].upper()}{k + 1}", g, 10 ** v, 24 + 12.2 * v + rng.normal(0, 2.4), rng.lognormal(3, 1.1)])
    return pd.DataFrame(out, columns=["unit", "region", "income", "life_expectancy", "population"]).round(2)


def draw(data):
    fit = stats.linregress(np.log10(data["income"]), data["life_expectancy"])
    fig, ax = canvas(f"A tenfold rise in income goes with {fit.slope:.0f} more years of life", "Area = population (millions), colour = region; labels mark the five largest units", (7.4, 5.1))
    grid = np.geomspace(data["income"].min() * .8, data["income"].max() * 1.2, 50)
    ax.plot(grid, fit.intercept + fit.slope * np.log10(grid), color=MUTED, lw=1.2, ls="--", zorder=1)
    size = 9 * data["population"]
    for k, (g, part) in enumerate(data.groupby("region", sort=False)):
        ax.scatter(part["income"], part["life_expectancy"], s=size[part.index], color=PALETTE[k], alpha=.65, edgecolor="white", lw=1)
    for _, row in data.nlargest(5, "population").iterrows():
        ax.text(row["income"], row["life_expectancy"], row["unit"], ha="center", va="center", weight="bold", size=8.5)
    ax.set(xscale="log", xlabel="Income per person, US$ (log scale)", ylabel="Life expectancy, years")
    first = ax.legend(handles=[Line2D([], [], ls="", marker="o", ms=8, color=PALETTE[k], label=g) for k, g in enumerate(data["region"].unique())], loc="upper left")
    ax.add_artist(first)
    ax.legend(handles=[Line2D([], [], ls="", marker="o", ms=3 * np.sqrt(v), mfc="none", mec=MUTED, label=f"{v} M") for v in (10, 50, 150)], loc="lower right", labelspacing=1.8, borderpad=1.4, handletextpad=1.6)
    ax.grid()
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
