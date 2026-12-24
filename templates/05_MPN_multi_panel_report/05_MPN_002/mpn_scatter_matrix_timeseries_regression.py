"""散点矩阵与时间序列回归报告

用散点矩阵、边缘分布和时间序列回归面板展示变量关系与趋势。

数据列（data/data.csv，示例为模拟数据）：year, Temperature, Rainfall, NDVI
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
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

SEQ = LinearSegmentedColormap.from_list(
    "mineral", ["#EFF5F9", "#A9C9DE", "#5690BA", "#23609E", "#0E2F55"])

DIV = LinearSegmentedColormap.from_list(
    "polar", ["#9E3322", "#DE8D78", "#F3F2EF", "#7FABCB", "#1B4F86"])


def canvas(title, subtitle="", size=(6.6, 4.6), mosaic=None, **grid):
    """Figure with a left-aligned headline; axes come from ``mosaic`` or ``subplots`` kwargs."""
    fig = plt.figure(figsize=size, layout="constrained")
    head = 0.66 / size[1]
    fig.get_layout_engine().set(rect=(0.012, 0.012, 0.976, 0.985 - head), w_pad=0.07, h_pad=0.07)
    fig.text(0.16 / size[0], 1 - 0.14 / size[1], title, size=13, weight="bold", va="top")
    fig.text(0.16 / size[0], 1 - 0.41 / size[1], subtitle, size=8.8, color=MUTED, va="top")
    return fig, fig.subplot_mosaic(mosaic, **grid) if mosaic else fig.subplots(**grid)


def stars(p):
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""


def trend_band(ax, x, y, color, level=0.95):
    """Least-squares line with its confidence band; returns the scipy fit."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    fit, grid = stats.linregress(x, y), np.linspace(x.min(), x.max(), 80)
    centre = fit.intercept + fit.slope * grid
    resid = y - fit.intercept - fit.slope * x
    sigma = np.sqrt((resid ** 2).sum() / (len(x) - 2))
    half = stats.t.ppf((1 + level) / 2, len(x) - 2) * sigma * np.sqrt(
        1 / len(x) + (grid - x.mean()) ** 2 / ((x - x.mean()) ** 2).sum())
    ax.fill_between(grid, centre - half, centre + half, color=color, alpha=0.16, lw=0)
    ax.plot(grid, centre, color=color)
    return fit


def demo_data():
    rng = np.random.default_rng(2)
    year = np.arange(1985, 2025)
    t = (year - 1985) / 10
    temp = 11 + .32 * t + rng.normal(0, .35, 40)
    rain = 620 - 18 * t - 25 * (temp - temp.mean()) + rng.normal(0, 35, 40)
    ndvi = .42 + .025 * t + .0002 * (rain - 600) + rng.normal(0, .015, 40)
    return pd.DataFrame({"year": year, "Temperature": temp, "Rainfall": rain, "NDVI": ndvi}).round(3)


def draw(data):
    names = list(data.columns[1:])
    k = len(names)
    fig, ax = canvas("Warming, drying and greening move together", "Left: pairwise relations with marginal densities; right: trends with 95% confidence bands", (9.6, 5.6),
                     mosaic=[[f"{i}{j}" for j in range(k)] + [f"t{i}"] * 2 for i in range(k)])
    for i, a in enumerate(names):
        for j, b in enumerate(names):
            here = ax[f"{i}{j}"]
            if i == j:
                grid = np.linspace(data[a].min(), data[a].max(), 150)
                here.fill_between(grid, stats.gaussian_kde(data[a])(grid), color=PALETTE[i], alpha=.45, lw=0)
                here.set_yticks([])
                here.set_title(a, size=9, weight="bold")
            elif i > j:
                here.scatter(data[b], data[a], s=11, c=data["year"], cmap=SEQ, lw=0)
                trend_band(here, data[b], data[a], INK)
            else:
                r, p = stats.pearsonr(data[a], data[b])
                here.text(.5, .5, f"{r:+.2f}{stars(p)}", ha="center", va="center", size=10 + 6 * abs(r), color=DIV(.5 + .5 * np.sign(r)), transform=here.transAxes, weight="bold")
                here.axis("off")
            here.tick_params(labelsize=7)
        line = ax[f"t{i}"]
        line.plot(data["year"], data[a], color=PALETTE[i], lw=1, marker="o", ms=3.5, alpha=.75)
        fit = trend_band(line, data["year"], data[a], PALETTE[i])
        line.set_title(f"{a}: {fit.slope * 10:+.3g} per decade{stars(fit.pvalue)}", size=9, loc="left", weight="bold")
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
