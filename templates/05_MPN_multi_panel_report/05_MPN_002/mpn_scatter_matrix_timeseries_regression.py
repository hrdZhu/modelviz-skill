"""散点矩阵与时间序列回归报告

用散点矩阵、边缘分布和时间序列回归面板展示变量关系与趋势。

数据列（data/data.csv，示例为模拟数据）：year, Temp, Rain, NDVI, Flow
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
    n = 120
    year = np.repeat(np.arange(1985, 2025), 3)
    t = (year - 1985) / 10
    temp = 11 + .42 * t + rng.normal(0, .5, n)
    rain = 640 - 22 * t - 30 * (temp - temp.mean()) + rng.normal(0, 40, n)
    ndvi = .42 + .028 * t + .0002 * (rain - 600) + rng.normal(0, .02, n)
    flow = 80 + .12 * (rain - 600) - 2 * t + rng.normal(0, 6, n)
    return pd.DataFrame({"year": year, "Temp": temp, "Rain": rain, "NDVI": ndvi, "Flow": flow}).round(3)


def draw(data):
    names = list(data.columns[1:])
    k, tones = len(names), ["#D1495B", "#3178B0", "#2A9D74", "#E59A2F", "#7B4EA3"]
    wash = LinearSegmentedColormap.from_list("wash", ["#8FC1DE", "#F6F4EF", "#F2A48E"])
    fit = {a: stats.linregress(data["year"], data[a]) for a in names}
    rising = sum(f.slope > 0 and f.pvalue < .05 for f in fit.values())
    fig, ax = canvas(f"{rising} of {k} indicators rise, the others decline", "Left: pairwise relations, colour = year; cells: r, R² and p; right: trends with 95% confidence bands", (10.4, 7.4),
                     mosaic=[[f"{i}{j}" for j in range(k)] + [f"t{i}"] * 2 for i in range(k)])
    for i, a in enumerate(names):
        for j, b in enumerate(names):
            here = ax[f"{i}{j}"]
            here.tick_params(labelsize=7, labelbottom=i == k - 1)
            here.spines[:].set_visible(True)
            if i == j:
                here.hist(data[a], 16, color=tones[i], alpha=.45, density=True, edgecolor="white", lw=.5)
                grid = np.linspace(data[a].min(), data[a].max(), 150)
                here.plot(grid, stats.gaussian_kde(data[a])(grid), color=tones[i])
                here.set_yticks([])
            elif i > j:
                here.scatter(data[b], data[a], s=9, c=data["year"], cmap="viridis", lw=0, alpha=.8)
                trend_band(here, data[b], data[a], "#C8374A")
            else:
                r, p = stats.pearsonr(data[a], data[b])
                here.set_facecolor(wash((r + 1) / 2))
                here.text(.5, .5, f"r = {r:.2f}\nR² = {r * r:.2f}\n{stars(p) or 'n.s.'}", ha="center", va="center", transform=here.transAxes, size=9.5, linespacing=1.4)
                here.set(xticks=[], yticks=[])
            if i == k - 1:
                here.set_xlabel(b)
            if j == 0:
                here.set_ylabel(a)
        line = ax[f"t{i}"]
        line.scatter(data["year"], data[a], color=tones[i], s=11, alpha=.6, lw=0)
        mean = data.groupby("year")[a].mean()
        line.plot(mean.index, mean, color=tones[i], lw=.9)
        f = trend_band(line, data["year"], data[a], INK)
        line.text(.02, .97, f"{f.slope * 10:+.3g} per decade{stars(f.pvalue)}", transform=line.transAxes, va="top", size=8.5, weight="bold", color=tones[i])
        line.spines[:].set_visible(True)
        line.yaxis.tick_right()
        line.tick_params(labelsize=7, labelbottom=i == k - 1)
        line.margins(y=.2)
    ax[f"t{k - 1}"].set_xlabel("Year")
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
