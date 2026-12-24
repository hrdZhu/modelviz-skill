"""折线图、条形图和双Y轴的复合时间序列图

用折线、条形和双 Y 轴组合展示森林、草地等时序指标及趋势统计。

数据列（data/data.csv，示例为模拟数据）：year, forest, grassland, planting
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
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
    rng = np.random.default_rng(3)
    t = np.arange(2000, 2024)
    return pd.DataFrame({"year": t, "forest": 31 + .24 * (t - 2000) + rng.normal(0, .35, 24), "grassland": 27 - .13 * (t - 2000) + rng.normal(0, .4, 24), "planting": np.r_[np.linspace(2, 7.5, 12), np.linspace(7, 4.2, 12)] + rng.normal(0, .5, 24)}).round(2)


def draw(data):
    x = data["year"].to_numpy()
    fig, (ax, low) = canvas("Forest expands as grassland slowly retreats", "Upper: cover with linear trend and 95% band; lower: new planting (bars, left) and its running total (line, right)", (8.2, 5.6), nrows=2, sharex=True, height_ratios=[1.7, 1])
    for name, color in (("forest", PALETTE[2]), ("grassland", PALETTE[1])):
        y = data[name]
        ax.plot(x, y, color=color, lw=1.1, marker="o", ms=5, mec="white")
        fit = trend_band(ax, x, y, color)
        ax.text(x[-1] + .5, fit.intercept + fit.slope * x[-1], f"{name.capitalize()}\n{fit.slope * 10:+.1f} pp / decade{stars(fit.pvalue)}\nR² = {fit.rvalue ** 2:.2f}", va="center", weight="bold", size=8.8)
    ax.set(ylabel="Cover, % of land", xlim=(x[0] - .8, x[-1] + 5.6))
    ax.grid(axis="y")
    peak = data["planting"].idxmax()
    low.bar(x, data["planting"], width=.7, color=np.where(data.index == peak, PALETTE[0], "#B9CCDC"))
    low.annotate(f"peak {data['planting'][peak]:.1f}", (x[peak], data["planting"][peak]), (0, 3), textcoords="offset points", ha="center", size=8.5, weight="bold")
    low.set(ylabel="Planting, Mha per year", ylim=(0, data["planting"].max() * 1.25), xlabel="Year")
    twin = low.twinx()
    twin.plot(x, data["planting"].cumsum(), color=PALETTE[3], lw=2)
    twin.text(x[-1] + .4, data["planting"].sum(), f"{data['planting'].sum():.0f} Mha\nin total", va="center", weight="bold", size=8.8)
    twin.spines["right"].set(visible=True, color=PALETTE[3])
    twin.set(ylabel="Running total, Mha", ylim=(0, data["planting"].sum() * 1.15))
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
