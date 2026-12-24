"""逐一剔除稳健性图

展示逐一剔除样本后估计系数的变化以识别强影响样本。

数据列（data/data.csv，示例为模拟数据）：unit, x, y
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


def demo_data():
    rng = np.random.default_rng(21)
    x = rng.normal(5, 1.6, 26)
    y = 1 + .55 * x + rng.normal(0, .8, 26)
    x[7], y[7] = 10.2, 10.6
    return pd.DataFrame({"unit": [f"P{i + 1:02d}" for i in range(26)], "x": x, "y": y}).round(3)


def draw(data):
    x, y, n = data["x"].to_numpy(), data["y"].to_numpy(), len(data)
    full = stats.linregress(x, y)
    fits = [stats.linregress(np.delete(x, i), np.delete(y, i)) for i in range(n)]
    slope, se = np.array([f.slope for f in fits]), np.array([f.stderr for f in fits])
    half, t = stats.t.ppf(.975, n - 3) * se, stats.t.ppf(.975, n - 2) * full.stderr
    worst = np.abs(slope - full.slope).argmax()
    order = slope.argsort()
    fig, (ax, side) = canvas(f"Dropping {data['unit'][worst]} changes the slope by {slope[worst] / full.slope - 1:+.0%}", "Left: slope and 95% interval after removing each unit; band = full-sample interval; right: the fit with and without it", (9.2, 5.6), ncols=2, width_ratios=[1.2, 1])
    color = np.where(np.arange(n) == worst, PALETTE[3], PALETTE[0])
    ax.axvspan(full.slope - t, full.slope + t, color="#EDF2F6", lw=0)
    ax.axvline(full.slope, color=INK, lw=1.2)
    for r, i in enumerate(order):
        ax.plot([slope[i] - half[i], slope[i] + half[i]], [r, r], color=color[i], lw=1.4)
        ax.scatter(slope[i], r, s=30, color=color[i], zorder=3)
    ax.axvline(0, color=MUTED, lw=1, ls="--")
    ax.set(yticks=range(n), yticklabels=data["unit"][order], xlabel="Slope without the unit", ylim=(-.8, n - .2))
    ax.tick_params(axis="y", labelsize=7.5, length=0)
    side.scatter(x, y, s=34, color=color, edgecolor="white")
    grid = np.array([x.min(), x.max()])
    side.plot(grid, full.intercept + full.slope * grid, color=INK, label="all units")
    side.plot(grid, fits[worst].intercept + fits[worst].slope * grid, color=PALETTE[3], ls="--", label=f"without {data['unit'][worst]}")
    side.annotate(data["unit"][worst], (x[worst], y[worst]), (-8, -3), textcoords="offset points", ha="right", weight="bold")
    side.set(xlabel="x", ylabel="y")
    side.legend(loc="lower right")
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
