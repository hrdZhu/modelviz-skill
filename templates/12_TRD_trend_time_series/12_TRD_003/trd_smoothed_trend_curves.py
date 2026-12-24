"""平滑趋势曲线

用平滑折线图展示多个地区或类别随年份变化的趋势曲线。

数据列（data/data.csv，示例为模拟数据）：region, year, value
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


def panel(ax, text):
    ax.set_title(text, loc="left", size=9.5, weight="bold", pad=7)


def stars(p):
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""


def smooth(x, y, grid, width):
    """Local-linear kernel regression evaluated on ``grid``."""
    x, y, curve = np.asarray(x, float), np.asarray(y, float), []
    for g in grid:
        w = np.exp(-0.5 * ((x - g) / width) ** 2) + 1e-12
        mx, my = np.average(x, weights=w), np.average(y, weights=w)
        slope = (w * (x - mx) * (y - my)).sum() / ((w * (x - mx) ** 2).sum() + 1e-9)
        curve.append(my + slope * (g - mx))
    return np.array(curve)


def curve(ax, start, end, bend, **style):
    """Quadratic arc between two points, pulled towards ``bend``."""
    t = np.linspace(0, 1, 40)[:, None]
    path = (1 - t) ** 2 * np.array(start) + 2 * t * (1 - t) * np.array(bend) + t ** 2 * np.array(end)
    ax.plot(path[:, 0], path[:, 1], **style)


def demo_data():
    rng = np.random.default_rng(2)
    t = np.arange(1995, 2025)
    rows = []
    for g, a, b, c in (("North", 40, .9, 5), ("East", 55, 1.4, 3), ("South", 62, -.6, 6), ("West", 30, .2, 4), ("Central", 48, .7, -7), ("Coast", 70, -1.1, 2)):
        s = (t - 1995) / 29
        rows += [[g, y, v] for y, v in zip(t, a + b * 20 * s + c * np.sin(5 * s) + rng.normal(0, 2.2, 30))]
    return pd.DataFrame(rows, columns=["region", "year", "value"]).round(2)


def draw(data):
    regions, rng = data["region"].unique(), np.random.default_rng(0)
    wide = data.pivot(index="year", columns="region", values="value")
    years, grid = wide.index.to_numpy(float), np.linspace(wide.index.min(), wide.index.max(), 150)
    sen = {g: stats.theilslopes(wide[g], years)[0] for g in regions}
    up = [g for g in regions if sen[g] > 0 and stats.kendalltau(years, wide[g])[1] < .05]
    fig, axes = canvas(f"{len(up)} of {len(regions)} regions show a significant upward trend", "Local-linear smooth with 95% bootstrap band; grey = other regions; slope from Theil-Sen, stars from Mann-Kendall", (9, 5.6), nrows=2, ncols=3, sharex=True, sharey=True)
    lines = {g: smooth(years, wide[g], grid, 2.4) for g in regions}
    for k, (ax, g) in enumerate(zip(axes.flat, regions)):
        for other in regions:
            ax.plot(grid, lines[other], color="#DDE3E8", lw=1.1, zorder=1)
        y = wide[g].to_numpy()
        fit = smooth(years, y, years, 2.4)
        band = np.quantile([smooth(years, fit + rng.choice(y - fit, len(y)), grid, 2.4) for _ in range(80)], [.025, .975], axis=0)
        ax.fill_between(grid, *band, color=PALETTE[k], alpha=.2, lw=0, zorder=2)
        ax.scatter(years, y, s=11, color=PALETTE[k], alpha=.55, lw=0, zorder=3)
        ax.plot(grid, lines[g], color=PALETTE[k], lw=2.5, zorder=4)
        ax.text(.97, .05, f"{sen[g] * 10:+.1f} per decade{stars(stats.kendalltau(years, y)[1])}", transform=ax.transAxes, ha="right", weight="bold")
        ax.grid(axis="y")
        panel(ax, g)
    fig.supylabel("Index value", size=9)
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
