"""秩和比 RSR 分档图

用秩和比与概率单位回归对评价对象排序分档。

数据列（data/data.csv，示例为模拟数据）：unit, cure_rate, turnover, satisfaction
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
    rng = np.random.default_rng(20)
    skill = rng.normal(0, 1, 16)
    return pd.DataFrame({"unit": [f"H{i + 1:02d}" for i in range(16)], "cure_rate": 80 + 6 * skill + rng.normal(0, 4, 16),
                         "turnover": 30 + 4 * skill + rng.normal(0, 4, 16), "satisfaction": 85 + 3 * skill + rng.normal(0, 3, 16)}).round(1)


def draw(data):
    rank = data.drop(columns="unit").rank()
    rsr = (rank.sum(axis=1) / rank.size).sort_values()
    n = len(rsr)
    share = np.r_[np.arange(1, n) / n, 1 - 1 / (4 * n)]
    probit = stats.norm.ppf(share) + 5
    fig, ax = canvas("Hospitals split into three performance tiers", "Rank-sum ratio against probit; tiers cut the fitted value at probit 4 and 6", (6.8, 4.8))
    fit = trend_band(ax, probit, rsr, INK)
    tier = np.digitize(probit, [4, 6])
    for k, (name, color) in enumerate(zip(("Lower", "Middle", "Upper"), (PALETTE[3], PALETTE[1], PALETTE[2]))):
        here = tier == k
        ax.scatter(probit[here], rsr[here], s=64, color=color, edgecolor="white", zorder=3, label=f"{name} (n = {here.sum()})")
    for x, y, i in zip(probit, rsr, rsr.index):
        ax.annotate(data["unit"][i], (x, y), (0, 8), textcoords="offset points", ha="center", size=7.5)
    for cut in (4, 6):
        ax.axvline(cut, color=MUTED, lw=1, ls="--")
    ax.text(.98, .04, f"RSR = {fit.intercept:.2f} + {fit.slope:.2f} · probit\nR² = {fit.rvalue ** 2:.3f}", transform=ax.transAxes, ha="right")
    ax.set(xlabel="Probit", ylabel="Rank-sum ratio")
    ax.legend(loc="upper left")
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
