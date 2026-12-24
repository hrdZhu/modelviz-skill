"""季节子序列图

按月份拆分时间序列，展示各月均值与年际变化趋势。

数据列（data/data.csv，示例为模拟数据）：year, month, flow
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
    rng = np.random.default_rng(5)
    rows = []
    for y in range(2008, 2024):
        for m in range(1, 13):
            rows.append([y, m, 60 + 45 * np.exp(-((m - 7.2) / 1.9) ** 2) + (y - 2008) * (1.7 if m in (6, 7, 8) else -.9 if m in (4, 5) else .1) + rng.normal(0, 5)])
    return pd.DataFrame(rows, columns=["year", "month", "flow"]).round(2)


def draw(data):
    wide = data.pivot(index="year", columns="month", values="flow")
    fit = {m: stats.linregress(wide.index, wide[m]) for m in wide}
    best = max(fit, key=lambda m: fit[m].slope)
    names = [pd.Timestamp(2000, m, 1).strftime("%b") for m in wide]
    fig, ax = canvas(f"{names[best - 1]} flow rises fastest, by {fit[best].slope * 10:.0f} units per decade", f"Within each month the line runs from {wide.index[0]} to {wide.index[-1]}; bar = monthly mean, dashed = trend, bold = p < 0.05", (9, 4.8))
    s = np.linspace(-.36, .36, len(wide))
    for i, m in enumerate(wide):
        color = PALETTE[3] if fit[m].pvalue < .05 and fit[m].slope < 0 else PALETTE[0] if fit[m].pvalue < .05 else "#97A6B4"
        ax.fill_between(i + s, wide[m].mean(), wide[m], color=color, alpha=.18, lw=0)
        ax.plot(i + s, wide[m], color=color, lw=1.5)
        ax.plot([i - .4, i + .4], [wide[m].mean()] * 2, color=INK, lw=2)
        ax.plot(i + s[[0, -1]], fit[m].intercept + fit[m].slope * wide.index.to_numpy()[[0, -1]], color=color, lw=1.4, ls="--")
        ax.text(i, wide.to_numpy().max() * 1.06, f"{fit[m].slope * 10:+.0f}", ha="center", color=color, weight="bold" if fit[m].pvalue < .05 else "normal")
    ax.text(-.55, wide.to_numpy().max() * 1.06, "per decade", ha="right", size=8, color=MUTED)
    ax.set(xticks=range(12), xticklabels=names, ylabel="River flow", xlim=(-.6, 11.6))
    ax.grid(axis="y")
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
